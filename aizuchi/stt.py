from __future__ import annotations

import atexit
import base64
from collections import deque
import json
import logging
import math
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time
import unicodedata
import uuid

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

SPEECH_ASR_DEFAULT_MODEL = "haas-ja-v1.5:q8_0"
DEFAULT_STT_BACKEND = "speechcpp"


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
        _stt_model = None
        _stt_idx = 0
        raise RuntimeError(f"STT unavailable: {type(last_exc).__name__ if last_exc else 'unknown'}")


def _speech_timeout() -> float:
    value = _env_float("SPEECH_ASR_TIMEOUT_SEC", 30.0)
    return value if math.isfinite(value) and value > 0 else 30.0


def _speechcpp_cmd() -> list[str]:
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    local_bin = local / "Programs/speech.cpp/current/speech.exe"
    binary = (
        os.environ.get("SPEECH_CPP_BIN")
        or shutil.which("speech")
        or (str(local_bin) if local_bin.exists() else "speech")
    )
    model = os.environ.get("STT_MODEL") or SPEECH_ASR_DEFAULT_MODEL
    device = (os.environ.get("STT_DEVICE") or "").strip()
    cmd = [binary, "worker", model]
    if device:
        cmd += ["--device", device]
    # haas worker はスレッド数未指定だと perf core 全開で 1 回 5 CPU-s 食う (2026-12-29 実測)。
    # partial STT を 0.5s 間隔で回すと MaAI を飢えさせるため、既定 2 スレッド (軽量・速度ほぼ同じ)。
    threads = (os.environ.get("STT_THREADS") or "2").strip()
    if threads and threads != "0":
        cmd += ["--threads", threads]
    cmd.append("--no-warmup")
    return cmd


class _SttWorkerRetryable(RuntimeError):
    """Worker dead / protocol defect / timeout: reset the process and retry once."""


class _SttWorkerStartError(_SttWorkerRetryable):
    """Worker could not start (spawn failed, fatal ready, startup timeout)."""


SPEECH_STT_STARTUP_FAIL_THRESHOLD = 2
SPEECH_STT_STARTUP_COOLDOWN_SEC = 30.0
_speech_stt_fail_count = 0
_speech_stt_open_until = 0.0
_speech_stt_breaker_lock = threading.Lock()


def _record_speech_stt_start_failure() -> None:
    global _speech_stt_fail_count, _speech_stt_open_until
    threshold = max(1, int(_env_float("SPEECH_STT_STARTUP_FAIL_THRESHOLD", SPEECH_STT_STARTUP_FAIL_THRESHOLD)))
    cooldown = _env_float("SPEECH_STT_STARTUP_COOLDOWN_SEC", SPEECH_STT_STARTUP_COOLDOWN_SEC)
    with _speech_stt_breaker_lock:
        _speech_stt_fail_count += 1
        if _speech_stt_fail_count >= threshold:
            _speech_stt_open_until = time.monotonic() + cooldown
            LOG.warning(
                "speechcpp STT startup failed %d times; skipping for %.1fs",
                _speech_stt_fail_count,
                cooldown,
            )


def _record_speech_stt_success() -> None:
    global _speech_stt_fail_count, _speech_stt_open_until
    with _speech_stt_breaker_lock:
        _speech_stt_fail_count = 0
        _speech_stt_open_until = 0.0


def _speech_stt_circuit_open() -> bool:
    with _speech_stt_breaker_lock:
        return time.monotonic() < _speech_stt_open_until


def _reset_speech_stt_breaker() -> None:
    global _speech_stt_fail_count, _speech_stt_open_until
    with _speech_stt_breaker_lock:
        _speech_stt_fail_count = 0
        _speech_stt_open_until = 0.0


class _SpeechCppSttWorker:
    """Persistent speech.cpp ASR worker (protocol 4, JSONL over stdin/stdout).

    Shared deadline covers startup + up to 2 attempts; a timeout falls back without retry.
    """

    def __init__(self, cmd: list[str] | None = None):
        self.cmd = cmd or _speechcpp_cmd()
        self.proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=20)
        self._lock = threading.Lock()
        self._closed = False

    def _reader(self, proc: subprocess.Popen, lines: queue.Queue) -> None:
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                lines.put(line)
        except Exception:
            pass
        finally:
            lines.put(None)

    @staticmethod
    def _stderr_reader(proc: subprocess.Popen, log: deque[str]) -> None:
        try:
            for line in proc.stderr:  # type: ignore[union-attr]
                log.append(line.rstrip())
        except Exception:
            pass

    def _stderr_tail(self) -> str:
        tail = [l for l in list(self._stderr) if l.strip()]
        return tail[-1] if tail else "no stderr"

    @staticmethod
    def _parse(line: str):
        line = line.strip()
        if not line:
            return None
        try:
            obj = json.loads(line)
        except Exception:
            raise _SttWorkerRetryable(f"STT worker protocol error: non-JSON stdout line: {line[:120]}")
        if not isinstance(obj, dict):
            raise _SttWorkerRetryable("STT worker protocol error: stdout line is not a JSON object")
        return obj

    @staticmethod
    def _fatal_detail(obj: dict) -> str:
        err = obj.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)
        return str(err or obj)

    @staticmethod
    def _kill_proc(proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass

    def _start(self, deadline: float | None = None) -> None:
        if self._closed:
            raise RuntimeError("STT worker closed")
        if self.proc is not None and self.proc.poll() is None:
            return
        if self.proc is not None:
            self._reset_proc()
        timeout = _speech_timeout()
        if deadline is None:
            deadline = time.monotonic() + timeout
        lines: queue.Queue = queue.Queue()
        stderr_log: deque[str] = deque(maxlen=20)
        self._lines = lines
        self._stderr = stderr_log
        try:
            self.proc = subprocess.Popen(
                self.cmd,
                cwd=str(Path(__file__).resolve().parent.parent),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            self.proc = None
            raise _SttWorkerStartError(f"STT worker spawn failed: {exc}") from exc
        if self._closed:
            # close() raced with spawn: reap the process instead of leaking it.
            self._reset_proc()
            raise RuntimeError("STT worker closed")
        try:
            threading.Thread(target=self._reader, args=(self.proc, lines), daemon=True).start()
            threading.Thread(
                target=self._stderr_reader, args=(self.proc, stderr_log), daemon=True
            ).start()
            while True:
                try:
                    line = self._get_line(deadline, timeout)
                except _SttWorkerRetryable as exc:
                    raise _SttWorkerStartError(str(exc)) from exc
                if line is None:
                    raise _SttWorkerStartError(
                        f"STT worker exited during startup: {self._stderr_tail()}"
                    )
                try:
                    obj = self._parse(line)
                except _SttWorkerRetryable as exc:
                    raise _SttWorkerStartError(str(exc)) from exc
                if obj is None:
                    continue
                kind = obj.get("type")
                if kind == "ready":
                    _record_speech_stt_success()
                    return
                if kind == "fatal":
                    raise _SttWorkerStartError(f"STT worker fatal: {self._fatal_detail(obj)}")
        except Exception as exc:
            self._reset_proc()
            if self._closed:
                raise RuntimeError("STT worker closed") from exc
            raise

    def _reset_proc(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        self._kill_proc(proc)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    def _get_line(self, deadline: float, timeout: float):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _SttWorkerRetryable(f"STT worker timeout after {timeout:g}s")
        try:
            return self._lines.get(timeout=remaining)
        except queue.Empty:
            raise _SttWorkerRetryable(f"STT worker timeout after {timeout:g}s")

    @staticmethod
    def _write_request(proc: subprocess.Popen, payload: str, deadline: float, timeout: float) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _SttWorkerRetryable(f"STT worker timeout after {timeout:g}s")
        err: list[BaseException] = []

        def _writer() -> None:
            try:
                proc.stdin.write(payload)  # type: ignore[union-attr]
                proc.stdin.flush()  # type: ignore[union-attr]
            except BaseException as exc:
                err.append(exc)

        thread = threading.Thread(target=_writer, daemon=True)
        thread.start()
        thread.join(timeout=remaining)
        if thread.is_alive():
            raise _SttWorkerRetryable(f"STT worker write timeout after {timeout:g}s")
        if err:
            raise _SttWorkerRetryable(f"STT worker write failed: {err[0]}") from err[0]

    def _transcribe_once(
        self, audio: np.ndarray, deadline: float, timeout: float, allow_start: bool = True
    ) -> str:
        if allow_start:
            self._start(deadline)
        proc = self.proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise _SttWorkerRetryable("STT worker exited")
        req_id = uuid.uuid4().hex
        pcm = base64.b64encode(
            float32_to_pcm16(np.asarray(audio, dtype=np.float32).reshape(-1))
        ).decode("ascii")
        payload = (
            json.dumps({"type": "chunk", "id": req_id, "seq": 0, "pcm": pcm})
            + "\n"
            + json.dumps({"type": "transcribe", "id": req_id, "sample_rate": SAMPLE_RATE})
            + "\n"
        )
        self._write_request(proc, payload, deadline, timeout)
        while True:
            line = self._get_line(deadline, timeout)
            if line is None:
                raise _SttWorkerRetryable(f"STT worker exited: {self._stderr_tail()}")
            obj = self._parse(line)
            if obj is None:
                continue
            kind = obj.get("type")
            if kind == "fatal":
                raise _SttWorkerRetryable(f"STT worker fatal: {self._fatal_detail(obj)}")
            if obj.get("id") != req_id:
                continue
            if kind in ("progress", "chunk"):
                continue
            if kind == "end":
                if obj.get("stop") not in (None, "complete"):
                    raise RuntimeError(f"STT worker stopped: {obj.get('stop')}")
                return str(obj.get("text") or "")
            if kind == "error":
                err = obj.get("error")
                detail = err.get("message") if isinstance(err, dict) else err
                raise RuntimeError(f"STT worker error: {detail or err}")
            if kind == "cancelled":
                raise _SttWorkerRetryable("STT worker cancelled")

    def start(self) -> None:
        with self._lock:
            self._start()

    def transcribe(self, audio: np.ndarray) -> str:
        with self._lock:
            if self._closed:
                raise RuntimeError("STT worker closed")
            timeout = _speech_timeout()
            deadline = time.monotonic() + timeout
            last_exc: Exception | None = None
            for attempt in range(2):
                if time.monotonic() >= deadline:
                    break
                try:
                    text = self._transcribe_once(audio, deadline, timeout)
                except _SttWorkerRetryable as exc:
                    last_exc = exc
                    LOG.warning(
                        "speechcpp STT worker failure (attempt %d/2): %s", attempt + 1, exc
                    )
                    self._reset_proc()
                    if self._closed:
                        break
                    continue
                _record_speech_stt_success()
                return text
            if last_exc is None:
                last_exc = _SttWorkerRetryable(f"STT worker timeout after {timeout:g}s")
            if isinstance(last_exc, _SttWorkerStartError):
                _record_speech_stt_start_failure()
            raise last_exc

    def transcribe_partial(self, audio: np.ndarray, timeout_sec: float = 2.0) -> str:
        """Lightweight partial-STT path: no lock wait, no restart, no retry, no fallback."""
        if not self._lock.acquire(blocking=False):
            return ""
        try:
            if self._closed:
                return ""
            proc = self.proc
            if proc is None or proc.poll() is not None:
                return ""
            deadline = time.monotonic() + timeout_sec
            try:
                return self._transcribe_once(audio, deadline, timeout_sec, allow_start=False)
            except Exception as exc:
                LOG.debug("partial speechcpp transcribe failed: %s: %s", type(exc).__name__, exc)
                return ""
        finally:
            self._lock.release()

    def close(self) -> None:
        # Never wait on the worker lock to kill: a transcribe stuck on a silent
        # worker holds it, and close must still finish and reap the process.
        self._closed = True
        proc = self.proc
        if proc is not None:
            self._kill_proc(proc)
        if self._lock.acquire(timeout=1.0):
            try:
                self._reset_proc()
            finally:
                self._lock.release()


_speech_stt_worker: _SpeechCppSttWorker | None = None
_speech_stt_worker_lock = threading.Lock()


def _get_speechcpp_worker() -> _SpeechCppSttWorker:
    global _speech_stt_worker
    cmd = _speechcpp_cmd()
    old = None
    with _speech_stt_worker_lock:
        worker = _speech_stt_worker
        if worker is not None and worker.cmd != cmd:
            old, worker = worker, None
        if worker is None:
            worker = _SpeechCppSttWorker(cmd=cmd)
            _speech_stt_worker = worker
    if old is not None:
        old.close()
    return worker


def preload_stt() -> None:
    backend = (os.environ.get("STT_BACKEND") or DEFAULT_STT_BACKEND).strip().lower()
    if backend != "speechcpp" or _speech_stt_circuit_open():
        return
    try:
        _get_speechcpp_worker().start()
    except _SttWorkerStartError:
        _record_speech_stt_start_failure()
        raise


def close_stt() -> None:
    global _speech_stt_worker
    with _speech_stt_worker_lock:
        worker, _speech_stt_worker = _speech_stt_worker, None
    if worker is not None:
        worker.close()


atexit.register(close_stt)


def _transcribe_speechcpp(audio: np.ndarray) -> SttResult:
    if _speech_stt_circuit_open():
        raise _SttWorkerStartError("speechcpp STT circuit open")
    text = _get_speechcpp_worker().transcribe(audio).strip()
    if not text:
        return SttResult("")
    if _is_hallucination_text(text):
        return SttResult("", dropped_reason="hallucination", dropped_text=text)
    return SttResult(text)


def _partial_timeout(timeout_sec: float) -> float:
    try:
        value = float(timeout_sec)
    except (TypeError, ValueError):
        return 2.0
    return value if math.isfinite(value) and value > 0 else 2.0


def transcribe_partial(audio: np.ndarray, timeout_sec: float = 2.0) -> str:
    """Partial STT over the existing speech.cpp worker, without side effects."""
    backend = (os.environ.get("STT_BACKEND") or DEFAULT_STT_BACKEND).strip().lower()
    if backend != "speechcpp":
        return ""
    if _speech_stt_circuit_open():
        return ""
    with _speech_stt_worker_lock:
        worker = _speech_stt_worker
    if worker is None:
        return ""
    try:
        text = worker.transcribe_partial(audio, timeout_sec=_partial_timeout(timeout_sec))
    except Exception:
        return ""
    text = str(text or "").strip()
    if not text or _is_hallucination_text(text):
        return ""
    return text


def transcribe(audio: np.ndarray) -> SttResult:
    backend = (os.environ.get("STT_BACKEND") or DEFAULT_STT_BACKEND).strip().lower()
    if backend == "speechcpp":
        try:
            return _transcribe_speechcpp(audio)
        except Exception as exc:
            LOG.warning(
                "speechcpp STT failed (%s: %s); falling back to faster-whisper",
                type(exc).__name__,
                exc,
            )
            return transcribe_faster_whisper(audio)
    if backend in ("faster-whisper", "faster_whisper", "whisper"):
        return transcribe_faster_whisper(audio)
    raise ValueError(f"unknown STT_BACKEND: {backend}")
