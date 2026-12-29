from __future__ import annotations

import asyncio
import json
from collections import deque
import logging
import os
import queue
import re
import threading
import time
import unicodedata
import wave
from datetime import datetime
from urllib.parse import urlsplit
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from aizuchi.aec import EchoCanceller
from aizuchi.audio import (
    DEFAULT_VAD_THRESHOLD,
    FRAME_SEC,
    SAMPLE_RATE,
    TurnDetector,
    pcm16_to_float32,
    resample_to_16k,
    rms,
)
from aizuchi import nous
from aizuchi.maai_bc import BcGate, MaaiBcEngine, interpret_to_bc
from aizuchi.tts import AUDIO_DIR, split_sentences, get_tts

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
CLIPS_DIR = ROOT / "clips"
SESSIONS_DIR = ROOT / "data" / "sessions"
AUTH_PATH = Path(
    os.environ.get("AIZUCHI_AUTH_JSON")
    or (Path.home() / ".pi" / "agent" / "auth.json")
)
CLIP_RE = re.compile(r"^C[1-8]\.wav$")
VALID_BC_CODES = {f'C{i}' for i in range(1, 9)}
# Spoken text of clips/C1..C8.wav (keep in sync with scripts/make_bc_clips.py).
BC_TEXTS = {
    "C1": "うん。", "C2": "うん、はい。", "C3": "へえ。", "C4": "はい。",
    "C5": "うーん。", "C6": "うんうん。", "C7": "うーん、そうだね。", "C8": "あっ。",
}
AUDIO_RE = re.compile(r"^[A-Za-z0-9_.-]+\.wav$")
SYSTEM_PROMPT = (
    "音声会話。返答は1〜2文の口語。箇条書き・Markdown・絵文字・括弧の補足は禁止。"
    "聞き取れない/曖昧なら聞き返す。"
    "参照コンテキストは自然に必要な分だけ触れ、列挙・読み上げしない。"
)
LOG = logging.getLogger("aizuchi")
LOG.setLevel(logging.INFO)

app = FastAPI(title="aizuchi-voice")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/clips/{name}")
async def get_clip(name: str):
    if not CLIP_RE.match(name):
        raise HTTPException(status_code=404)
    path = CLIPS_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="audio/wav")


@app.get("/audio/{name}")
async def get_audio(name: str):
    if not AUDIO_RE.match(name):
        raise HTTPException(status_code=404)
    path = AUDIO_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="audio/wav")


# --- STT (faster-whisper, lazy load with fallback) ---
_STT_ATTEMPTS = [
    (
        os.environ.get("WHISPER_MODEL", "large-v3"),
        os.environ.get("WHISPER_DEVICE", "cuda"),
        os.environ.get("WHISPER_COMPUTE", "int8_float16"),
    ),
    ("medium", "cuda", "int8_float16"),
    ("medium", "cpu", "int8"),
]
_stt_model = None
_stt_idx = 0
_stt_lock = threading.Lock()


def _load_stt():
    global _stt_model
    from faster_whisper import WhisperModel

    name, device, compute = _STT_ATTEMPTS[_stt_idx]
    LOG.info("loading STT model=%s device=%s compute=%s", name, device, compute)
    _stt_model = WhisperModel(name, device=device, compute_type=compute)
    return _stt_model


class SttResult(str):
    no_speech_prob: float | None
    avg_logprob: float | None
    dropped_reason: str | None
    dropped_text: str | None

    def __new__(
        cls,
        text: str,
        no_speech_prob: float | None = None,
        avg_logprob: float | None = None,
        dropped_reason: str | None = None,
        dropped_text: str | None = None,
    ):
        obj = super().__new__(cls, text)
        obj.no_speech_prob = no_speech_prob
        obj.avg_logprob = avg_logprob
        obj.dropped_reason = dropped_reason
        obj.dropped_text = dropped_text
        return obj


_LONG_HALLUCINATION_PATTERNS = (
    "ご視聴ありがとうございました",
    "ご視聴いただきありがとうございました",
    "最後までご視聴",
    "最後までご覧いただき",
    "次回もお楽しみに",
)
_SHORT_HALLUCINATION_PATTERNS = ("チャンネル登録", "高評価")
_NON_WORD_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def _normalize_stt_text(text: str) -> str:
    return _NON_WORD_RE.sub("", unicodedata.normalize("NFKC", text))


def _is_hallucination_text(text: str) -> bool:
    norm = _normalize_stt_text(text)
    if not norm:
        return False
    if any(p in norm for p in _LONG_HALLUCINATION_PATTERNS):
        return True
    if len(norm) > 30:
        return False
    if "登録者" in norm or "評価者" in norm:
        return False
    rest = norm
    matched = False
    for p in _SHORT_HALLUCINATION_PATTERNS:
        if p in rest:
            matched = True
            rest = rest.replace(p, "")
    if not matched:
        return False
    for filler in ("よろしくお願いします", "お願いいたします", "お願いします", "してください", "してね", "登録", "評価"):
        rest = rest.replace(filler, "")
    return rest == ""


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        LOG.warning("Invalid %s=%r; using default %s", name, raw, default)
        return default


def _filter_segments(segments) -> SttResult:
    no_speech_th = _env_float("WHISPER_NO_SPEECH_THRESHOLD", 0.6)
    logprob_th = _env_float("WHISPER_LOGPROB_THRESHOLD", -1.0)
    ratio_th = _env_float("WHISPER_COMPRESSION_RATIO", 2.4)
    kept: list[str] = []
    kept_nsp: list[float] = []
    kept_lp: list[float] = []
    dropped_reason: str | None = None
    dropped_texts: list[str] = []
    dropped_nsp: float | None = None
    dropped_lp: float | None = None
    for seg in segments:
        text = (getattr(seg, "text", "") or "").strip()
        if not text:
            continue
        nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        lp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
        cr = float(getattr(seg, "compression_ratio", 0.0) or 0.0)
        reason = None
        if nsp > no_speech_th:
            reason = "no_speech"
        elif lp < logprob_th:
            reason = "logprob"
        elif cr > ratio_th:
            reason = "compression_ratio"
        elif _is_hallucination_text(text):
            reason = "hallucination"
        if reason is not None:
            if dropped_reason is None:
                dropped_reason = reason
                dropped_nsp = nsp
                dropped_lp = lp
            dropped_texts.append(text)
            continue
        kept.append(text)
        kept_nsp.append(nsp)
        kept_lp.append(lp)
    if kept:
        return SttResult("".join(kept), max(kept_nsp), min(kept_lp))
    if dropped_reason is not None:
        return SttResult("", dropped_nsp, dropped_lp, dropped_reason, "".join(dropped_texts))
    return SttResult("")


def transcribe(audio: np.ndarray) -> str:
    global _stt_model, _stt_idx
    with _stt_lock:
        last_exc: Exception | None = None
        while _stt_idx < len(_STT_ATTEMPTS):
            try:
                model = _stt_model or _load_stt()
                segments, _ = model.transcribe(
                    np.asarray(audio, dtype=np.float32),
                    language="ja",
                    vad_filter=False,
                    beam_size=int(os.environ.get("WHISPER_BEAM_SIZE", "1")),
                    condition_on_previous_text=False,
                    without_timestamps=True,
                )
                return _filter_segments(segments)
            except Exception as exc:
                last_exc = exc
                LOG.warning(
                    "STT failed on %s/%s: %s",
                    _STT_ATTEMPTS[_stt_idx][0],
                    _STT_ATTEMPTS[_stt_idx][1],
                    type(exc).__name__,
                )
                _stt_model = None
                _stt_idx += 1
        raise RuntimeError(f"STT unavailable: {type(last_exc).__name__ if last_exc else 'unknown'}")


# --- LLM (LiteLLM via httpx, key read at runtime) ---
DEFAULT_LLM_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
LLM_FALLBACK = "ごめん、うまく答えられなかった。"


def _llm_settings() -> tuple[str, str, str]:
    model = (
        os.environ.get("AIZUCHI_LLM_MODEL")
        or os.environ.get("AZUCHI_LLM_MODEL")
        or DEFAULT_LLM_MODEL
    )
    base_url = (
        os.environ.get("LITELLM_BASE_URL")
        or os.environ.get("AIZUCHI_LLM_BASE_URL")
        or "http://nas:4000/v1"
    )
    auth = json.loads(AUTH_PATH.read_text(encoding="utf-8"))
    key = auth["litellm"]["key"]
    return base_url.rstrip("/"), key, model


def _limit_llm_text(text: str) -> str:
    sentences = split_sentences(text)
    if len(sentences) > 3:
        return "".join(sentences[:3])
    return text


def _llm_attempt(
    base_url: str,
    key: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 512,
    timeout: float = 60.0,
) -> tuple[str, str, int]:
    """Return (content, reason, status); reason is empty when usable. Never logs the key."""
    try:
        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=timeout,
        )
    except Exception as exc:
        return "", f"request:{type(exc).__name__}", 0
    status = resp.status_code
    if status != 200:
        return "", f"http:{status}", status
    try:
        choice = resp.json()["choices"][0]
        content = str(choice.get("message", {}).get("content") or "").strip()
        finish = choice.get("finish_reason")
    except Exception as exc:
        return "", f"format:{type(exc).__name__}", status
    if not content:
        return "", f"empty_content(finish_reason={finish})", status
    if finish == "length":
        return content, "finish_reason=length", status
    return content, "", status


def _system_prompt(user_text: str) -> str:
    parts = [nous.persona_prompt(), SYSTEM_PROMPT]
    context = nous.recall(user_text)
    if context:
        parts.append(context)
    return "\n\n".join(parts)


def generate_reply(history: list[dict], user_text: str) -> str:
    base_url, key, model = _llm_settings()
    messages = [
        {"role": "system", "content": _system_prompt(user_text)},
        *history,
        {"role": "user", "content": user_text},
    ]
    last_reason = "unknown"
    for attempt in range(2):
        content, reason, status = _llm_attempt(base_url, key, model, messages)
        if not reason:
            return _limit_llm_text(content)
        last_reason = reason
        LOG.warning(
            "LLM attempt %d unusable: model=%s status=%s reason=%s",
            attempt + 1,
            model,
            status,
            reason,
        )
        if content and reason == "finish_reason=length":
            return _limit_llm_text(content)
    LOG.warning("LLM fallback: model=%s reason=%s", model, last_reason)
    return LLM_FALLBACK


# --- TTS ---
_tts = None
_tts_lock = threading.Lock()


def synthesize_speech(text: str) -> Path:
    global _tts
    tts = _tts
    if tts is None:
        with _tts_lock:
            if _tts is None:
                _tts = get_tts()
            tts = _tts
    return tts.synth(text)


def create_bc_engine():
    return MaaiBcEngine(timing_threshold=float(os.environ.get("BC_TIMING_THRESHOLD", "0.5")))


def _load_reference(url: str) -> np.ndarray | None:
    try:
        path = urlsplit(url).path
        if path.startswith("/clips/"):
            folder, name = CLIPS_DIR, path[len("/clips/") :]
        elif path.startswith("/audio/"):
            folder, name = AUDIO_DIR, path[len("/audio/") :]
        else:
            return None
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            return None
        file_path = folder / name
        if not file_path.is_file():
            return None
        with wave.open(str(file_path), "rb") as w:
            if w.getsampwidth() != 2:
                return None
            sr = w.getframerate()
            channels = w.getnchannels()
            raw = w.readframes(w.getnframes())
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        return np.asarray(resample_to_16k(data, sr, SAMPLE_RATE), dtype=np.float32)
    except Exception as exc:
        LOG.warning("playback reference load failed: %s", type(exc).__name__)
        return None


class Session:
    def __init__(self):
        self.ws: WebSocket | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.state = "idle"
        self.active = False
        self._gen = 0
        self._state_lock = threading.Lock()
        self._vad_reset = threading.Event()
        self._stop = threading.Event()
        self.mic_q: queue.Queue = queue.Queue()
        self.turn_q: queue.Queue = queue.Queue()
        self.out_q: asyncio.Queue = asyncio.Queue()
        self.history: list[dict] = []
        self.engine = None
        self.analysis_thread: threading.Thread | None = None
        self.turn_thread: threading.Thread | None = None
        self.sender_task: asyncio.Task | None = None
        self.done = threading.Event()
        self._evict_event: asyncio.Event | None = None
        self.session_id = f"voice-{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(2).hex()}"
        self._log_path = SESSIONS_DIR / f"{self.session_id}.jsonl"
        self._t0 = time.monotonic()
        self.turn_id: int | None = None
        self._log_lock = threading.Lock()
        self._log_warned = False

    def _log_event(self, msg: dict) -> None:
        rec = dict(msg)
        rec["ts"] = datetime.now().astimezone().isoformat(timespec="milliseconds")
        rec["t_ms"] = round((time.monotonic() - self._t0) * 1000.0, 1)
        rec["session_id"] = self.session_id
        rec["turn_id"] = self.turn_id
        try:
            with self._log_lock:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as exc:
            if not self._log_warned:
                self._log_warned = True
                LOG.warning("session log write failed: %s", type(exc).__name__)

    def emit(self, msg: dict) -> None:
        self._log_event(msg)
        loop = self.loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self.out_q.put_nowait, msg)
        except RuntimeError:
            pass

    def get_state(self) -> str:
        with self._state_lock:
            return self.state

    def _apply_state_locked(self, new_state: str) -> bool:
        if self.state == new_state:
            return False
        self.state = new_state
        if new_state == "listening":
            self._vad_reset.set()
        return True

    def _handle_json(self, text: str) -> None:
        try:
            obj = json.loads(text)
        except Exception:
            return
        kind = obj.get("type")
        if kind == "start":
            with self._state_lock:
                self._gen += 1
                self.active = True
                mic_q = queue.Queue()
                mic_q.put(("playback_stop", None))
                self.mic_q = mic_q
                changed = self._apply_state_locked("listening")
            if changed:
                self.emit({"type": "state", "value": "listening"})
        elif kind == "stop":
            with self._state_lock:
                self._gen += 1
                self.active = False
                self.mic_q.put(("playback_stop", None))
                changed = self._apply_state_locked("idle")
            if changed:
                self.emit({"type": "state", "value": "idle"})
        elif kind == "playback_start":
            url = str(obj.get("url") or "")
            if url:
                self.mic_q.put(("playback", url))
        elif kind == "playback_done":
            with self._state_lock:
                changed = self.state == "speaking" and self._apply_state_locked("listening")
            if changed:
                self.emit({"type": "state", "value": "listening"})

    def _analysis_loop(self) -> None:
        threshold = float(os.environ.get("VAD_THRESHOLD", DEFAULT_VAD_THRESHOLD))
        detector = TurnDetector(threshold=threshold, silence_sec=float(os.environ.get("VAD_SILENCE_SEC", "0.8")))
        gate = BcGate(
            cooldown_sec=float(os.environ.get("BC_COOLDOWN_SEC", "1.2")),
            speech_window_sec=0.3,
        )
        bargein_threshold = float(os.environ.get("BARGEIN_THRESHOLD", "0.03"))
        bargein_min_samples = float(os.environ.get("BARGEIN_MIN_SPEECH_SEC", "0.4")) * SAMPLE_RATE
        deadtime_sec = _env_float("BARGEIN_DEADTIME_SEC", 0.4)
        deadtime_until = 0.0
        aec = EchoCanceller()
        engine = self.engine
        last_bc: float | None = None
        last_voice: float | None = None
        pending_ts: deque[float] = deque(maxlen=128)
        recent: deque[tuple[float, np.ndarray]] = deque(maxlen=int(round(2.0 / FRAME_SEC)))
        barge_run: list[tuple[float, np.ndarray]] = []
        blocked = False
        while not self._stop.is_set():
            try:
                item = None
                try:
                    item = self.mic_q.get_nowait()
                except queue.Empty:
                    pass
                if item is not None:
                    if isinstance(item, tuple) and item and isinstance(item[0], str):
                        tag, payload = item
                        if tag == "playback":
                            samples = _load_reference(str(payload))
                            if samples is not None:
                                aec.start_reference(samples)
                        else:
                            aec.stop_reference()
                        blocked = blocked or aec.suppress_detection
                    else:
                        if isinstance(item, tuple):
                            frame_ts, frame = item
                        else:
                            frame_ts, frame = time.monotonic(), item
                        if self._vad_reset.is_set():
                            detector.reset()
                            self._vad_reset.clear()
                        clean = aec.process(frame)
                        with self._state_lock:
                            state = self.state
                            active = self.active
                            gen = self._gen
                        blocked = frame_ts < deadtime_until or aec.suppress_detection
                        listening = not blocked and state == "listening" and active
                        interruptible = not blocked and state in ("thinking", "speaking") and active
                        audio = clean if listening else np.zeros(len(clean), dtype=np.float32)
                        frame = clean
                        if engine is not None:
                            try:
                                engine.feed(audio)
                            except Exception:
                                LOG.debug("BC feed failed", exc_info=True)
                            pending_ts.append(frame_ts)
                        if interruptible:
                            recent.append((frame_ts, frame))
                            if rms(frame) > bargein_threshold:
                                barge_run.append((frame_ts, frame))
                                if len(barge_run) * len(frame) >= bargein_min_samples:
                                    run_start_ts = barge_run[0][0]
                                    frames_to_push = [f for ts, f in recent if ts >= run_start_ts]
                                    last_run_ts = barge_run[-1][0]
                                    barge_frames = frames_to_push
                                    triggered = False
                                    with self._state_lock:
                                        if (
                                            self.active
                                            and self._gen == gen
                                            and self.state in ("thinking", "speaking")
                                        ):
                                            self._gen += 1
                                            self._apply_state_locked("listening")
                                            self.emit({"type": "flush"})
                                            self.emit({"type": "state", "value": "listening"})
                                            gen = self._gen
                                            triggered = True
                                    recent.clear()
                                    barge_run = []
                                    if triggered:
                                        aec.stop_reference()
                                        deadtime_until = frame_ts + deadtime_sec
                                        blocked = True
                                        if self._vad_reset.is_set():
                                            detector.reset()
                                            self._vad_reset.clear()
                                        for f in barge_frames:
                                            detector.push(f)
                                        last_voice = last_run_ts
                            else:
                                barge_run = []
                        else:
                            recent.clear()
                            barge_run = []
                        if listening:
                            if rms(frame) > threshold:
                                last_voice = frame_ts
                            if detector.push(frame):
                                utt = detector.take_utterance()
                                with self._state_lock:
                                    if self.active and self._gen == gen and self.state == "listening":
                                        if utt is not None and len(utt) > 0:
                                            self.turn_id = (self.turn_id or 0) + 1
                                        self._apply_state_locked("thinking")
                                        self.emit({"type": "state", "value": "thinking"})
                                        if utt is not None and len(utt) > 0:
                                            self.turn_q.put(
                                                (
                                                    utt,
                                                    {
                                                        "t_speech_end": last_voice if last_voice is not None else frame_ts,
                                                        "t_trigger": time.monotonic(),
                                                    },
                                                    gen,
                                                )
                                            )
                infos = []
                if engine is not None:
                    try:
                        infos = engine.poll()
                    except Exception as exc:
                        LOG.warning("BC poll failed: %s", type(exc).__name__)
                        infos = []
                if blocked or aec.suppress_detection:
                    infos = []
                    pending_ts.clear()
                if item is None and not infos:
                    with self._state_lock:
                        hot = self.active and self.state == "listening"
                    time.sleep(0.0005 if hot else 0.01)
                    continue
                if infos:
                    now = time.monotonic()
                    for info in infos:
                        try:
                            anchor = now
                            for _ in range(2):
                                if pending_ts:
                                    anchor = pending_ts.popleft()
                            bc = interpret_to_bc(info)
                            should = bool(bc.pop("should_backchannel"))
                            if not should:
                                continue
                            code = str(bc.get("code", ""))
                            if code not in VALID_BC_CODES:
                                LOG.warning("BC code out of range: %s", code)
                                continue
                            if not (CLIPS_DIR / f"{code}.wav").is_file():
                                LOG.warning("BC clip missing: %s", code)
                                continue
                            if gate.should_emit(
                                state=self.get_state(),
                                now=now,
                                last_bc_time=last_bc,
                                last_voice_time=last_voice,
                                should_backchannel=should,
                            ):
                                last_bc = now
                                self.emit(
                                    {
                                        "type": "bc",
                                        "code": code,
                                        "name": bc["name"],
                                        "text": BC_TEXTS.get(code, ""),
                                        "role": bc["role"],
                                        "clip": f"/clips/{code}.wav",
                                        "p_bc": bc["p_bc"],
                                        "_t_arrival": anchor,
                                    }
                                )
                        except Exception as exc:
                            LOG.warning("BC info failed: %s", type(exc).__name__)
                            continue
            except Exception as exc:
                LOG.warning("analysis loop error: %s", type(exc).__name__)
                time.sleep(0.01)
        aec.stop_reference()

    def _turn_loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self.turn_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            if len(item) == 3:
                utt, turn_ctx, gen = item
            else:
                utt, turn_ctx = item
                gen = None
            with self._state_lock:
                if not self.active or (gen is not None and self._gen != gen):
                    continue
            try:
                t_stt0 = time.monotonic()
                user_text = transcribe(utt)
                t_stt = time.monotonic()
                with self._state_lock:
                    if not self.active or (gen is not None and self._gen != gen):
                        continue
                    if not user_text:
                        dropped_reason = getattr(user_text, "dropped_reason", None)
                        if dropped_reason:
                            self.emit(
                                {
                                    "type": "stt_dropped",
                                    "reason": dropped_reason,
                                    "text": getattr(user_text, "dropped_text", "") or "",
                                    "no_speech_prob": getattr(user_text, "no_speech_prob", None),
                                    "avg_logprob": getattr(user_text, "avg_logprob", None),
                                }
                            )
                        if self._apply_state_locked("listening"):
                            self.emit({"type": "state", "value": "listening"})
                        continue
                    user_msg = {"type": "user_text", "text": user_text}
                    nsp = getattr(user_text, "no_speech_prob", None)
                    lp = getattr(user_text, "avg_logprob", None)
                    if nsp is not None:
                        user_msg["no_speech_prob"] = nsp
                    if lp is not None:
                        user_msg["avg_logprob"] = lp
                    self.emit(user_msg)
                    history_snapshot = list(self.history)
                reply = generate_reply(history_snapshot, user_text)
                t_llm = time.monotonic()
                with self._state_lock:
                    if not self.active or (gen is not None and self._gen != gen):
                        continue
                    self.emit({"type": "assistant_text", "text": reply})
                path = Path(synthesize_speech(reply))
                t_tts = time.monotonic()
                speech_end = float(turn_ctx.get("t_speech_end", t_stt0))
                timings = {
                    "vad_silence_ms": round((t_stt0 - speech_end) * 1000.0, 1),
                    "stt_ms": round((t_stt - t_stt0) * 1000.0, 1),
                    "llm_ms": round((t_llm - t_stt) * 1000.0, 1),
                    "tts_ms": round((t_tts - t_llm) * 1000.0, 1),
                    "total_ms": round((t_tts - t_stt0) * 1000.0, 1),
                    "first_audio_ms": round((t_tts - speech_end) * 1000.0, 1),
                }
                LOG.info("turn timings %s", timings)
                with self._state_lock:
                    if not self.active or (gen is not None and self._gen != gen):
                        continue
                    self.history.extend(
                        [
                            {"role": "user", "content": user_text},
                            {"role": "assistant", "content": reply},
                        ]
                    )
                    self.history = self.history[-10:]
                    if self._apply_state_locked("speaking"):
                        self.emit({"type": "state", "value": "speaking"})
                    self.emit(
                        {
                            "type": "say",
                            "id": path.stem,
                            "text": reply,
                            "url": f"/audio/{path.name}",
                            "timings": timings,
                        }
                    )
            except Exception as exc:
                LOG.warning("turn failed: %s", type(exc).__name__)
                with self._state_lock:
                    if self.active and (gen is None or self._gen == gen):
                        self.emit({"type": "error", "message": "応答の生成に失敗した"})
                        if self.state != "idle":
                            if self._apply_state_locked("listening"):
                                self.emit({"type": "state", "value": "listening"})

    async def _sender_loop(self) -> None:
        try:
            while True:
                msg = await self.out_q.get()
                if msg is None:
                    break
                if self.ws is None:
                    break
                if "_t_arrival" in msg:
                    t_arrival = msg.pop("_t_arrival")
                    msg["latency_ms"] = round((time.monotonic() - t_arrival) * 1000.0, 2)
                try:
                    await self.ws.send_json(msg)
                except Exception:
                    break
        except asyncio.CancelledError:
            pass

    async def _close_ws(self, code: int) -> None:
        ws = self.ws
        if ws is not None:
            try:
                await ws.close(code=code)
            except Exception:
                pass

    async def evict(self) -> None:
        self._stop.set()
        loop = self.loop
        event = self._evict_event
        if loop is not None and event is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                pass
        with self._state_lock:
            self.active = False
            self._gen += 1
        if loop is not None and not loop.is_closed():
            try:
                fut = asyncio.run_coroutine_threadsafe(self._close_ws(4001), loop)
                await asyncio.wrap_future(fut)
                return
            except Exception:
                pass
        await self._close_ws(4001)

    async def run(self, ws: WebSocket) -> None:
        self.ws = ws
        self.loop = asyncio.get_running_loop()
        self._evict_event = asyncio.Event()
        if self._stop.is_set():
            self._evict_event.set()
        self.sender_task = asyncio.create_task(self._sender_loop())
        try:
            self.engine = await asyncio.to_thread(create_bc_engine)
        except Exception as exc:
            LOG.warning("BC engine unavailable: %s", type(exc).__name__)
            self.engine = None
        self.analysis_thread = threading.Thread(target=self._analysis_loop, daemon=True)
        self.turn_thread = threading.Thread(target=self._turn_loop, daemon=True)
        self.analysis_thread.start()
        self.turn_thread.start()
        evict_event = self._evict_event
        assert evict_event is not None
        evict_task = asyncio.create_task(evict_event.wait())
        try:
            while True:
                recv_task = asyncio.create_task(ws.receive())
                done, _ = await asyncio.wait(
                    {recv_task, evict_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if evict_task in done:
                    recv_task.cancel()
                    try:
                        await recv_task
                    except BaseException:
                        pass
                    break
                msg = recv_task.result()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    with self._state_lock:
                        active = self.active
                    if active:
                        frame = pcm16_to_float32(msg["bytes"])
                        if frame.size:
                            self.mic_q.put((time.monotonic(), frame))
                elif msg.get("text") is not None:
                    self._handle_json(msg["text"])
        except WebSocketDisconnect:
            pass
        finally:
            if not evict_task.done():
                evict_task.cancel()
            try:
                await evict_task
            except BaseException:
                pass
            await self.close()

    async def close(self) -> None:
        self._stop.set()
        with self._state_lock:
            self.active = False
            self._gen += 1
        self.turn_q.put(None)
        for thread in (self.analysis_thread, self.turn_thread):
            if thread is not None and thread.is_alive():
                await asyncio.to_thread(thread.join, 2.0)
        if self.engine is not None:
            try:
                await asyncio.to_thread(self.engine.close)
            except Exception:
                pass
        try:
            self.out_q.put_nowait(None)
        except Exception:
            pass
        if self.sender_task is not None:
            try:
                await asyncio.wait_for(self.sender_task, timeout=1.0)
            except Exception:
                self.sender_task.cancel()


_LOCAL_ORIGIN_HOSTS = {"localhost", "127.0.0.1", "::1"}
_current: Session | None = None
_session_lock = threading.Lock()


def _origin_allowed(origin: str | None, host: str | None = None) -> bool:
    if not origin:
        return True
    try:
        parts = urlsplit(origin)
    except Exception:
        return False
    if parts.scheme not in ("http", "https") or parts.path not in ("", "/"):
        return False
    override = os.environ.get("AIZUCHI_ALLOWED_ORIGINS", "")
    if override.strip():
        allowed = {o.strip().rstrip("/") for o in override.split(",") if o.strip()}
        return origin.strip().rstrip("/") in allowed
    if host and parts.netloc.lower() == host.strip().lower():
        return True
    return parts.scheme == "http" and parts.hostname in _LOCAL_ORIGIN_HOSTS


@app.middleware("http")
async def _nosniff(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    return response


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    global _current
    if not _origin_allowed(ws.headers.get("origin"), ws.headers.get("host")):
        await ws.close(code=1008)
        return
    await ws.accept()
    while True:
        with _session_lock:
            old = _current
            if old is None:
                session = Session()
                _current = session
                break
        await old.evict()
        await asyncio.to_thread(old.done.wait)
        with _session_lock:
            if _current is old:
                _current = None
    try:
        await session.run(ws)
    finally:
        session.done.set()
        with _session_lock:
            if _current is session:
                _current = None


@app.on_event("shutdown")
def _shutdown_tts() -> None:
    # Else the speech worker outlives uvicorn when it is stopped.
    global _tts
    tts, _tts = _tts, None
    if tts is not None:
        try:
            tts.close()
        except Exception:
            pass


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
