from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
import unicodedata
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = ROOT / "vendor" / "modernbert_aizuchi"
LOG = logging.getLogger("aizuchi")
SAMPLE_RATE = 16000
_PUNCT_RE = re.compile(r"[\s、。,.?？!！…・「」『』()（）]")

TEXT_BC_CLIP = {
    "none": None,
    "flow": "C1",
    "ack": "C4",
    "work": "C11",
    "think": "C7",
    "check": "C16",
    "understand": "C9",
    "agree": "C12",
    "empathy": "C10",
    "cheer": "C13",
    "surprise": "C14",
    "correct": "C15",
    "hold": "C1",
}


MID_REPLY_CLASSES = {"work", "check", "agree", "correct", "ack", "think"}
MID_ALLOWED_CLASSES = {"flow", "understand", "empathy", "hold", "cheer", "surprise"}
ACOUSTIC_ALLOWED_CODES = {"C1", "C2", "C3", "C5", "C6", "C8"}

_warned_keys: set[str] = set()


def _warn_once(key: str, msg: str, *args) -> None:
    if key in _warned_keys:
        return
    _warned_keys.add(key)
    LOG.warning(msg, *args)


def env_float_guarded(
    name: str,
    default: float,
    *,
    min_value: float | None = None,
    exclusive_min: bool = False,
    max_value: float | None = None,
) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    value = default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        bad = True
    else:
        bad = not math.isfinite(value)
        if not bad and min_value is not None:
            bad = value <= min_value if exclusive_min else value < min_value
        if not bad and max_value is not None:
            bad = value > max_value
    if bad:
        _warn_once(f"env:{name}", "Invalid %s=%r; using default %s", name, raw, default)
        return default
    return value


def model_files_present(model_dir: str | Path | None = None) -> bool:
    d = Path(model_dir or os.environ.get("BC_TEXT_MODEL_DIR") or DEFAULT_MODEL_DIR)
    return all((d / name).is_file() for name in ("aizuchi.int8.onnx", "tokenizer.json", "labels.json"))


def normalize_text(s: str) -> str:
    return _PUNCT_RE.sub("", unicodedata.normalize("NFKC", s or ""))


class TextBcModel:
    def __init__(self, model_dir: str | Path | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(model_dir or os.environ.get("BC_TEXT_MODEL_DIR") or DEFAULT_MODEL_DIR)
        try:
            labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
            self.classes: list[str] = list(labels["classes"])
            self.max_len = int(labels.get("max_len", 64))
            self._tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
            self._tokenizer.enable_truncation(self.max_len, strategy="longest_first")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(os.environ.get("BC_TEXT_THREADS") or 2)
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(d / "aizuchi.int8.onnx"),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RuntimeError(f"text BC model load failed: {d}") from exc

    def classify(self, text: str, prev: str | None = None) -> dict:
        norm_text = normalize_text(text)
        norm_prev = normalize_text(prev) if prev else ""
        if norm_prev:
            enc = self._tokenizer.encode(norm_prev, norm_text)
        else:
            enc = self._tokenizer.encode(norm_text)
        ids = np.asarray([enc.ids], dtype=np.int64)
        mask = np.asarray([enc.attention_mask], dtype=np.int64)
        cls_out, complete_out = self._session.run(
            None, {"input_ids": ids, "attention_mask": mask}
        )
        logits = np.asarray(cls_out, dtype=np.float64).reshape(-1)
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        idx = int(np.argmax(probs))
        complete_val = float(np.asarray(complete_out, dtype=np.float64).reshape(-1)[0])
        complete = float(1.0 / (1.0 + np.exp(-complete_val)))
        return {
            "class": self.classes[idx],
            "prob": float(probs[idx]),
            "complete": complete,
            "scores": {cls: float(p) for cls, p in zip(self.classes, probs)},
        }


_model_lock = threading.Lock()
_model: TextBcModel | None = None


def get_text_bc_model() -> TextBcModel | None:
    global _model
    if os.environ.get("BC_TEXT", "1") == "0":
        return None
    if _model is not None:
        return _model
    d = Path(os.environ.get("BC_TEXT_MODEL_DIR") or DEFAULT_MODEL_DIR)
    if not model_files_present(d):
        _warn_once("missing", "text BC model unavailable (missing files in %s)", d)
        return None
    with _model_lock:
        if _model is not None:
            return _model
        try:
            _model = TextBcModel(d)
        except Exception as exc:
            _warn_once("load", "text BC model load failed: %s: %s", type(exc).__name__, exc)
            return None
    return _model


def usable_partial_text(text: str | None, min_chars: int | None = None) -> str | None:
    if not text:
        return None
    if min_chars is None:
        min_chars = int(env_float_guarded("BC_TEXT_MIN_CHARS", 4, min_value=0))
    return text if len(normalize_text(text)) >= min_chars else None


def resolve_text_bc(maai_code: str | None, result: dict | None, min_conf: float | None = None) -> dict:
    if result is None:
        return {
            "code": maai_code if maai_code in ACOUSTIC_ALLOWED_CODES else None,
            "source": "acoustic" if maai_code in ACOUSTIC_ALLOWED_CODES else "acoustic_suppress",
            "class": None,
            "prob": None,
            "complete": None,
        }
    if min_conf is None:
        min_conf = env_float_guarded("BC_TEXT_MIN_CONF", 0.30, min_value=0.0, max_value=1.0)
    else:
        try:
            min_conf = float(min_conf)
        except (TypeError, ValueError):
            min_conf = 0.30
        if not math.isfinite(min_conf) or not (0.0 <= min_conf <= 1.0):
            min_conf = 0.30
    complete_max = env_float_guarded("BC_TEXT_COMPLETE_MAX", 0.95, min_value=0.0, max_value=1.0)
    mid_complete = env_float_guarded("BC_TEXT_MID_COMPLETE", 0.50, min_value=0.0, max_value=1.0)
    cls = str(result.get("class") or "")
    prob = float(result.get("prob", 0.0))
    complete = result.get("complete")
    info = {"class": cls, "prob": prob, "complete": complete}
    if complete is not None and float(complete) >= complete_max:
        return {"code": None, "source": "text_complete", **info}
    if prob < min_conf:
        return {"code": "C1", "source": "lowconf", **info}
    if cls == "none":
        return {"code": None, "source": "text_suppress", **info}
    if cls in MID_REPLY_CLASSES and (complete is None or float(complete) < mid_complete):
        return {"code": None, "source": "text_mid_suppress", **info}
    clip = TEXT_BC_CLIP.get(cls) if cls else None
    if not clip:
        if maai_code in ACOUSTIC_ALLOWED_CODES:
            return {"code": maai_code, "source": "acoustic", **info}
        return {"code": None, "source": "acoustic_suppress", **info}
    return {"code": clip, "source": "text", **info}


class PartialAudioBuffer:
    def __init__(self, max_sec: float | None = None, sample_rate: int = SAMPLE_RATE):
        if max_sec is None:
            max_sec = env_float_guarded(
                "BC_TEXT_PARTIAL_WINDOW_SEC", 3.0, min_value=0.0, exclusive_min=True
            )
        else:
            try:
                max_sec = float(max_sec)
            except (TypeError, ValueError):
                max_sec = 3.0
            if not math.isfinite(max_sec) or max_sec <= 0:
                max_sec = 3.0
        self._max_samples = max(1, int(max_sec * sample_rate))
        self._sample_rate = sample_rate
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._size = 0
        self._revision = 0

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def push(self, frame) -> None:
        a = np.array(frame, dtype=np.float32, copy=True).ravel()
        if a.size == 0:
            return
        with self._lock:
            self._chunks.append(a)
            self._size += a.size
            overflow = self._size - self._max_samples
            while overflow > 0 and self._chunks:
                first = self._chunks[0]
                if first.size <= overflow:
                    self._chunks.popleft()
                    self._size -= first.size
                    overflow -= first.size
                else:
                    self._chunks[0] = first[overflow:]
                    self._size -= overflow
                    overflow = 0
            self._revision += 1

    def snapshot(self) -> np.ndarray:
        with self._lock:
            if not self._chunks:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(self._chunks).astype(np.float32, copy=False)

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._size = 0
            self._revision += 1


def partial_stt_loop(
    buffer: PartialAudioBuffer,
    stop_event: threading.Event,
    is_listening,
    transcribe_fn,
    on_text,
    interval: float | None = None,
    min_sec: float = 0.3,
    get_epoch=None,
) -> None:
    if interval is None:
        interval = env_float_guarded(
            "BC_TEXT_PARTIAL_INTERVAL_SEC", 0.5, min_value=0.0, exclusive_min=True
        )
    else:
        try:
            interval = float(interval)
        except (TypeError, ValueError):
            interval = 0.5
        if not math.isfinite(interval) or interval <= 0:
            interval = 0.5
    min_samples = int(min_sec * SAMPLE_RATE)
    next_t = time.monotonic() + interval
    last_rev: int | None = None
    while not stop_event.is_set():
        delay = next_t - time.monotonic()
        if delay > 0 and stop_event.wait(delay):
            break
        if stop_event.is_set():
            break
        now = time.monotonic()
        next_t += interval
        if next_t <= now:
            next_t = now + interval
        try:
            epoch = int(get_epoch()) if get_epoch is not None else 0
            if not is_listening():
                continue
            rev = buffer.revision
            if rev == last_rev:
                continue
            audio = buffer.snapshot()
            ts = time.monotonic()
            if audio.size < min_samples:
                continue
            last_rev = rev
            text = transcribe_fn(audio)
            if stop_event.is_set():
                break
            text = str(text).strip() if text else ""
            if text:
                on_text(text, ts, epoch)
        except Exception:
            LOG.debug("partial stt failed", exc_info=True)
