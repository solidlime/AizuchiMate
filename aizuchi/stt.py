from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import unicodedata
import wave
import re

import numpy as np

from aizuchi.audio import SAMPLE_RATE, float32_to_pcm16

LOG = logging.getLogger("aizuchi")

# --- STT (lazy load with fallback; backend switchable via STT_BACKEND) ---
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

SPEECH_ASR_DEFAULT_MODEL = "parakeet-tdt_ctc-0.6b-ja-dialogue:q8_0"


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


def transcribe_faster_whisper(audio: np.ndarray) -> SttResult:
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


def _write_wav_16k(path: str, audio: np.ndarray) -> None:
    pcm = float32_to_pcm16(np.asarray(audio, dtype=np.float32).reshape(-1))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)


def _parse_asr_text(stdout: str) -> str | None:
    """Return "text" of the first JSON object in speech asr --format json output."""
    dec = json.JSONDecoder()
    idx = 0
    n = len(stdout or "")
    while idx < n:
        while idx < n and stdout[idx].isspace():
            idx += 1
        if idx >= n:
            break
        try:
            obj, end = dec.raw_decode(stdout, idx)
        except ValueError:
            break
        idx = end
        if isinstance(obj, dict) and obj.get("text") is not None:
            return str(obj["text"])
    return None


def _transcribe_speechcpp(audio: np.ndarray) -> SttResult:
    model = os.environ.get("STT_MODEL") or SPEECH_ASR_DEFAULT_MODEL
    device = (os.environ.get("STT_DEVICE") or "").strip()
    timeout = _env_float("SPEECH_ASR_TIMEOUT_SEC", 30.0)
    binary = shutil.which("speech") or os.environ.get("SPEECH_CPP_BIN") or "speech"
    fd, wav_path = tempfile.mkstemp(suffix=".wav", prefix="aizuchi_stt_")
    os.close(fd)
    try:
        _write_wav_16k(wav_path, audio)
        cmd = [binary, "asr", model, "--format", "json"]
        if device:
            cmd += ["--device", device]
        cmd.append(wav_path)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"speech asr timeout after {timeout:g}s") from exc
    finally:
        try:
            os.unlink(wav_path)
        except OSError:
            pass
    text = _parse_asr_text(proc.stdout)
    if text is None:
        err = (proc.stderr or "").strip().splitlines()
        detail = err[-1] if err else "no JSON in stdout"
        raise RuntimeError(f"speech asr failed (rc={proc.returncode}): {detail}")
    text = text.strip()
    if _is_hallucination_text(text):
        return SttResult("", dropped_reason="hallucination", dropped_text=text)
    return SttResult(text)


def transcribe(audio: np.ndarray) -> SttResult:
    backend = (os.environ.get("STT_BACKEND") or "faster-whisper").strip().lower()
    if backend == "speechcpp":
        return _transcribe_speechcpp(audio)
    if backend in ("faster-whisper", "faster_whisper", "whisper"):
        return transcribe_faster_whisper(audio)
    raise ValueError(f"unknown STT_BACKEND: {backend}")
