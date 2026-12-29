"""Compare STT backends (faster-whisper / speech.cpp models) on the eval set."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aizuchi import stt
from aizuchi.audio import SAMPLE_RATE, resample_to_16k

DEFAULT_REFS = ROOT / "data" / "stt_eval" / "refs.json"
LOGS_DIR = ROOT / "logs"
DEFAULT_MODELS = [
    "faster-whisper",
    "haas-ja-v1.5:q8_0",
    "parakeet-tdt_ctc-0.6b-ja-dialogue:q8_0",
    "reazonspeech-v2:q8_0",
    "qwen3-asr-0.6b:q8_0",
]


def _levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _cer(ref: str, hyp: str) -> float:
    r = stt._normalize_stt_text(ref)
    h = stt._normalize_stt_text(hyp)
    return _levenshtein(r, h) / max(1, len(r))


def _read_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"unsupported sample width {sw}: {path}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return np.asarray(resample_to_16k(data, sr, SAMPLE_RATE), dtype=np.float32)


def _parse_json_stream(text: str) -> list[dict]:
    dec = json.JSONDecoder()
    out: list[dict] = []
    idx = 0
    n = len(text or "")
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        try:
            obj, end = dec.raw_decode(text, idx)
        except ValueError:
            break
        idx = end
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _speech_bin() -> str:
    return shutil.which("speech") or os.environ.get("SPEECH_CPP_BIN") or "speech"


def _speech_models_status() -> tuple[dict[str, bool], dict[str, str]]:
    proc = subprocess.run(
        [_speech_bin(), "models", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    data = json.loads(proc.stdout or "{}")
    fetched: dict[str, bool] = {}
    default_type: dict[str, str] = {}
    for m in data.get("models", []):
        name = m.get("name")
        if not name:
            continue
        default_type[name] = str(m.get("type", "q8_0"))
        for f in m.get("files", []):
            fetched[f"{name}:{f.get('type')}"] = bool(f.get("fetched"))
    return fetched, default_type


def _run_speech_batch(model: str, wavs: list[Path], timeout: float) -> tuple[list[str], float]:
    cmd = [_speech_bin(), "asr", model, "--format", "json", *[str(w) for w in wavs]]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", timeout=timeout
    )
    dt = time.perf_counter() - t0
    objs = _parse_json_stream(proc.stdout)
    if not objs:
        err = (proc.stderr or "").strip().splitlines()
        raise RuntimeError(
            f"speech asr failed rc={proc.returncode}: {err[-1] if err else 'no JSON'}"
        )
    by_file: dict[str, str] = {}
    for o in objs:
        fname = o.get("file")
        if fname is not None:
            by_file[Path(str(fname)).name] = str(o.get("text", ""))
    texts: list[str] = []
    for i, w in enumerate(wavs):
        if w.name in by_file:
            texts.append(by_file[w.name])
        elif i < len(objs):
            texts.append(str(objs[i].get("text", "")))
        else:
            texts.append("")
    return texts, dt


def _run_faster_whisper(wavs: list[Path], audios: list[np.ndarray]):
    stt._stt_model = None
    stt._stt_idx = 0
    t0 = time.perf_counter()
    hyps = [str(stt.transcribe_faster_whisper(a)) for a in audios]
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    for a in audios:
        stt.transcribe_faster_whisper(a)
    warm_avg = (time.perf_counter() - t0) / max(1, len(audios))
    return hyps, cold, warm_avg


def _evaluate(refs: list[dict], hyps: list[str]) -> dict:
    utts = []
    total_dist = 0
    total_ref_len = 0
    exact = 0
    for ref_item, hyp in zip(refs, hyps):
        r, h = ref_item["text"], hyp
        rn, hn = stt._normalize_stt_text(r), stt._normalize_stt_text(h)
        dist = _levenshtein(rn, hn)
        total_dist += dist
        total_ref_len += len(rn)
        if rn == hn:
            exact += 1
        utts.append(
            {
                "file": ref_item["file"],
                "ref": r,
                "hyp": h,
                "cer": round(dist / max(1, len(rn)), 4),
                "dist": dist,
            }
        )
    cer_micro = total_dist / max(1, total_ref_len)
    return {
        "cer": round(cer_micro, 4),
        "exact": exact,
        "n": len(refs),
        "utterances": utts,
    }


def _render_md(results: dict) -> str:
    lines = [
        "# STT battle report",
        "",
        f"UTC: {results['utc']}",
        "",
        "| model | cer_micro | exact/N | warm_avg_s | cold_total_s |",
        "|---|---|---|---|---|",
    ]
    for name, r in results["models"].items():
        lines.append(
            f"| {name} | {r['cer']:.4f} | {r['exact']}/{r['n']} | "
            f"{r['warm_avg_s']:.3f} | {r['cold_total_s']:.3f} |"
        )
    if results["skipped"]:
        lines += ["", "## skipped", ""]
        for name, reason in results["skipped"].items():
            lines.append(f"- {name}: {reason}")
    lines += [
        "",
        "warm_avg_s: speechcpp = second batch wall / N (model load included, 2nd run); "
        "faster-whisper = second pass per-utterance average (model loaded).",
        "",
        "## worst utterances (top 5 by CER)",
    ]
    for name, r in results["models"].items():
        lines += ["", f"### {name}", ""]
        worst = sorted(r["utterances"], key=lambda u: u["cer"], reverse=True)[:5]
        worst = [u for u in worst if u["cer"] > 0]
        if not worst:
            lines.append("- (no errors)")
            continue
        for u in worst:
            lines.append(f"- cer={u['cer']:.3f} {u['file']}")
            lines.append(f"  - ref: {u['ref']}")
            lines.append(f"  - hyp: {u['hyp']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default=str(DEFAULT_REFS))
    ap.add_argument("--models", default=None)
    args = ap.parse_args()

    refs_path = Path(args.refs)
    if not refs_path.is_file():
        print(f"refs not found: {refs_path} (run scripts/make_stt_eval.py first)", file=sys.stderr)
        return 1
    refs = json.loads(refs_path.read_text(encoding="utf-8"))
    wavs = [refs_path.parent / r["file"] for r in refs]
    missing = [str(w) for w in wavs if not w.is_file()]
    if missing:
        print(f"missing wav files: {missing[:3]} ...", file=sys.stderr)
        return 1
    audios = [_read_wav_16k(w) for w in wavs]

    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else DEFAULT_MODELS
    )
    try:
        fetched, default_type = _speech_models_status()
    except Exception as exc:
        fetched, default_type = {}, {}
        print(f"warning: speech models --json failed: {exc}", file=sys.stderr)

    timeout = float(os.environ.get("SPEECH_ASR_TIMEOUT_SEC", "600"))
    results: dict = {"utc": datetime.now(timezone.utc).isoformat(), "models": {}, "skipped": {}}

    for name in models:
        if name == "faster-whisper":
            try:
                hyps, cold, warm_avg = _run_faster_whisper(wavs, audios)
            except Exception as exc:
                results["skipped"][name] = f"{type(exc).__name__}: {exc}"
                print(f"skip {name}: {type(exc).__name__}: {exc}")
                continue
            ev = _evaluate(refs, hyps)
            ev["warm_avg_s"] = round(warm_avg, 3)
            ev["cold_total_s"] = round(cold, 3)
            results["models"][name] = ev
            print(
                f"done {name}: cer={ev['cer']:.4f} exact={ev['exact']}/{ev['n']} "
                f"warm_avg_s={ev['warm_avg_s']} cold_total_s={ev['cold_total_s']}"
            )
            continue

        spec = name if ":" in name else f"{name}:{default_type.get(name, '')}"
        if spec not in fetched:
            reason = "unknown model"
            results["skipped"][name] = reason
            print(f"skip {name}: {reason}")
            continue
        if not fetched[spec]:
            reason = "not fetched"
            results["skipped"][name] = reason
            print(f"skip {spec}: {reason}")
            continue
        try:
            hyps, cold = _run_speech_batch(name, wavs, timeout)
            _, warm = _run_speech_batch(name, wavs, timeout)
        except Exception as exc:
            results["skipped"][name] = f"{type(exc).__name__}: {exc}"
            print(f"skip {name}: {type(exc).__name__}: {exc}")
            continue
        ev = _evaluate(refs, hyps)
        ev["warm_avg_s"] = round(warm / max(1, len(refs)), 3)
        ev["cold_total_s"] = round(cold, 3)
        results["models"][name] = ev
        print(
            f"done {name}: cer={ev['cer']:.4f} exact={ev['exact']}/{ev['n']} "
            f"warm_avg_s={ev['warm_avg_s']} cold_total_s={ev['cold_total_s']}"
        )

    ts = int(time.time())
    results["timestamp"] = ts
    results["refs"] = str(refs_path)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = LOGS_DIR / f"stt_battle_{ts}.json"
    out_json.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = _render_md(results)
    (LOGS_DIR / "stt_battle_report.md").write_text(md, encoding="utf-8")
    print()
    print(md)
    print(f"saved: {out_json} / {LOGS_DIR / 'stt_battle_report.md'}")
    if not results["models"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
