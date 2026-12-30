"""Persistent chibi-tts synthesis worker.

Protocol: one JSON object per line on stdin/stdout (same as scripts/tts_worker.py).
  stdin : {"id": "<str>", "text": "<str>"}
  stdout: {"ready": true}
          {"id": "<str>", "path": "<abs path>"} or {"id": "<str>", "error": "<str>"}
          {"fatal": "<str>"} when chibi_tts or its models are unavailable (then exits 1)
All logs go to stderr; stdout is reserved for protocol JSON.
"""
from __future__ import annotations

import json
import os
import re
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "audio_out"

_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr
if hasattr(_PROTO_OUT, "reconfigure"):
    _PROTO_OUT.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

CHIBI_ROOT = ROOT / "vendor" / "chibi-tts"
MODEL_DIR = Path(os.environ.get("CHIBI_TTS_MODEL_DIR") or CHIBI_ROOT / "chibi-tts-small")
YOMI_DIR = Path(os.environ.get("CHIBI_TTS_YOMI_DIR") or CHIBI_ROOT / "chibi-yomi-base")
VOICE = os.environ.get("CHIBI_TTS_VOICE") or "yamato"
SAMPLE_RATE = int(os.environ.get("CHIBI_TTS_SAMPLE_RATE") or 24000)


def _emit(obj: dict) -> None:
    _PROTO_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _load():
    # Delayed import so a missing chibi-tts install becomes a fatal protocol line, not an import crash.
    import chibi_tts  # noqa: F401
    from chibi_tts.infer import load, speak
    from chibi_tts.text import reader

    if not MODEL_DIR.is_dir():
        raise RuntimeError(f"chibi-tts model dir not found: {MODEL_DIR}")
    if not YOMI_DIR.is_dir():
        raise RuntimeError(f"chibi-yomi dir not found: {YOMI_DIR}")
    model = load(str(MODEL_DIR))
    yomi = reader(str(YOMI_DIR), "words.tsv")
    return speak, model, yomi


def _synthesize(speak, model, yomi, req_id: str, text: str) -> Path:
    import numpy as np
    import soundfile as sf

    wave, _utterances = speak(model, yomi, text, VOICE)
    data = np.asarray(wave, dtype=np.float32).reshape(-1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{req_id}.wav"
    sf.write(str(out_path), data, SAMPLE_RATE, subtype="PCM_16")
    return out_path


def main() -> int:
    try:
        speak, model, yomi = _load()
    except Exception as exc:
        _log(f"[chibi_tts_worker] fatal: {exc}\n{traceback.format_exc()}")
        _emit({"fatal": f"{type(exc).__name__}: {exc}"})
        return 1
    _emit({"ready": True})
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req_id = None
        try:
            req = json.loads(raw)
            req_id = str(req.get("id") or "")
            text = str(req.get("text") or "").strip()
            if not re.fullmatch(r"[0-9a-f]{32}", req_id):
                raise ValueError("invalid id: expected 32 lowercase hex chars")
            if not text:
                raise ValueError("id and text are required")
            out_path = _synthesize(speak, model, yomi, req_id, text)
            _emit({"id": req_id, "path": str(out_path.resolve())})
        except Exception as exc:
            _log(f"[chibi_tts_worker] error id={req_id}: {exc}\n{traceback.format_exc()}")
            if req_id:
                _emit({"id": req_id, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
