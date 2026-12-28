"""Persistent Irodori-TTS synthesis worker.

Protocol: one JSON object per line on stdin/stdout.
  stdin : {"id": "<str>", "text": "<str>", "voice_caption"?: "<str>", "style_caption"?: "<str>", "seed"?: <int>}
  stdout: {"id": "<str>", "path": "<abs path>", "sr": <int>, "duration": <float>}
          or {"id": "<str>", "error": "<str>"}
All logs go to stderr; stdout is reserved for protocol JSON.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V4 = ROOT / "vendor" / "Irodori-TTS-v4"
VENDOR = Path(os.environ.get("IRODORI_CODE_DIR") or (V4 if V4.is_dir() else ROOT / "vendor" / "Irodori-TTS"))
IS_V4 = VENDOR == V4
OUT_DIR = ROOT / "audio_out"

# Reserve real stdout for JSON protocol; library prints go to stderr.
_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr
if hasattr(_PROTO_OUT, "reconfigure"):
    _PROTO_OUT.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

DEFAULT_VOICE = os.environ.get("IRODORI_VOICE_CAPTION", "親しみやすく明るい女性の声")
DEFAULT_STYLE = os.environ.get("IRODORI_STYLE_CAPTION", "")
DEFAULT_SEED = int(os.environ.get("IRODORI_SEED", "42"))
MODEL_REPO = os.environ.get("IRODORI_MODEL", "Aratako/Irodori-TTS-v4-Small" if IS_V4 else "Aratako/Irodori-TTS-v5-Small")
CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"


def _hf_repo_cached(repo: str) -> bool:
    if Path(repo).is_dir():
        return True
    hub = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    snaps = hub / ("models--" + repo.replace("/", "--")) / "snapshots"
    return snaps.is_dir() and any(snaps.iterdir())


if _hf_repo_cached(MODEL_REPO) and _hf_repo_cached(CODEC_REPO):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
MODEL_DEVICE = os.environ.get("IRODORI_DEVICE", "cuda")
MODEL_PRECISION = os.environ.get("IRODORI_MODEL_PRECISION", "bf16" if IS_V4 else "fp16")
CODEC_DEVICE = os.environ.get("IRODORI_CODEC_DEVICE", "cuda")
CODEC_PRECISION = os.environ.get("IRODORI_CODEC_PRECISION", "bf16" if IS_V4 else "fp16")


def _emit(obj: dict) -> None:
    _PROTO_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def main() -> int:
    _log(f"[tts_worker] loading model={MODEL_REPO} device={MODEL_DEVICE}/{MODEL_PRECISION} codec={CODEC_DEVICE}/{CODEC_PRECISION}")
    from irodori_tts.inference_runtime import (
        InferenceRuntime,
        RuntimeKey,
        SamplingRequest,
        download_hf_checkpoint,
        save_wav,
    )

    checkpoint = download_hf_checkpoint(MODEL_REPO)
    _log(f"[tts_worker] checkpoint={checkpoint}")
    # v4 loads the SilentCipher watermark model in __init__; skip it (not needed for dialogue).
    import irodori_tts.inference_runtime as _ir

    class _NoWatermark:
        ready = False

    _ir.SilentCipherWatermarker = lambda *a, **kw: _NoWatermark()
    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=checkpoint,
            model_device=MODEL_DEVICE,
            model_precision=MODEL_PRECISION,
            codec_device=CODEC_DEVICE,
            codec_precision=CODEC_PRECISION,
        )
    )
    _log("[tts_worker] model ready")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req_id = None
        try:
            req = json.loads(raw)
            req_id = str(req.get("id") or "")
            text = str(req.get("text") or "").strip()
            if not req_id or not text:
                raise ValueError("id and text are required")
            voice = str(req.get("voice_caption") or DEFAULT_VOICE)
            style = req.get("style_caption")
            if style is None:
                style = DEFAULT_STYLE or None
            seed = req.get("seed")
            if seed is None:
                seed = DEFAULT_SEED
            import dataclasses

            fields = {f.name for f in dataclasses.fields(SamplingRequest)}
            kwargs = {"text": text, "seed": int(seed)}
            if "no_ref" in fields:
                kwargs["no_ref"] = True
            if "voice_caption" in fields:
                kwargs["voice_caption"] = voice
                kwargs["style_caption"] = style
            else:
                kwargs["caption"] = voice + (("、" + style) if style else "")
            sampling = SamplingRequest(**kwargs)
            result = runtime.synthesize(sampling, log_fn=lambda m: _log(f"[tts_worker] {m}"))
            out_path = OUT_DIR / f"{req_id}.wav"
            save_wav(out_path, result.audio, result.sample_rate)
            samples = int(result.audio.shape[-1])
            duration = samples / float(result.sample_rate)
            _emit({"id": req_id, "path": str(out_path.resolve()), "sr": int(result.sample_rate), "duration": round(duration, 3)})
        except Exception as exc:
            _log(f"[tts_worker] error id={req_id}: {exc}\n{traceback.format_exc()}")
            if req_id is not None:
                _emit({"id": req_id, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

