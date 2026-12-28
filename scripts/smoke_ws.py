"""End-to-end WebSocket smoke test for aizuchi-voice.

Usage:
    .venv/Scripts/python.exe scripts/smoke_ws.py [wav_path] [--url ws://127.0.0.1:8765/ws]

Streams a WAV as 16k mono PCM16 640-sample frames (40ms), collects events,
verifies bc/user_text/assistant_text/say and that the generated WAV is served.
Saves the result to logs/smoke_result.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
import numpy as np
import soundfile as sf
import websockets

from aizuchi.audio import FRAME_SAMPLES, SAMPLE_RATE, float32_to_pcm16, resample_to_16k

DEFAULT_WAV = r"C:/Users/Owner/.agents/skills/herdr/tmp/jpn_inoue_16k.wav"


def load_pcm16(path: Path) -> bytes:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        mono = resample_to_16k(mono, sr)
    pcm = float32_to_pcm16(mono)
    nsamples = len(pcm) // 2
    usable = (nsamples // FRAME_SAMPLES) * FRAME_SAMPLES
    return pcm[: usable * 2], usable // FRAME_SAMPLES


async def run(args) -> dict:
    wav_path = Path(args.wav)
    if not wav_path.is_file():
        raise SystemExit(f"input wav not found: {wav_path}")
    payload, nframes = load_pcm16(wav_path)
    frame_bytes = FRAME_SAMPLES * 2
    print(f"input={wav_path} frames={nframes} duration={nframes * 0.04:.2f}s", flush=True)

    events: list[dict] = []
    want = {
        "state": asyncio.Event(),
        "say": asyncio.Event(),
        "listening_again": asyncio.Event(),
        "idle": asyncio.Event(),
    }
    state_log: list[str] = []
    stop_recv = asyncio.Event()
    error_holder: list[str] = []

    async with websockets.connect(args.url, max_size=None) as ws:
        async def receiver():
            try:
                while not stop_recv.is_set():
                    raw = await ws.recv()
                    if isinstance(raw, bytes):
                        continue
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        continue
                    msg["_t"] = round(time.monotonic() - t0, 3)
                    events.append(msg)
                    if msg.get("type") == "state":
                        val = msg.get("value")
                        state_log.append(val)
                        print(f"event state={val}", flush=True)
                        if val == "listening":
                            want["state"].set()
                            if any(e.get("type") == "say" for e in events):
                                want["listening_again"].set()
                        elif val == "idle":
                            want["idle"].set()
                    elif msg.get("type") == "bc":
                        print(f"event bc code={msg.get('code')} name={msg.get('name')} p_bc={msg.get('p_bc')} latency_ms={msg.get('latency_ms')}", flush=True)
                    elif msg.get("type") == "user_text":
                        print(f"event user_text={msg.get('text')}", flush=True)
                    elif msg.get("type") == "assistant_text":
                        print(f"event assistant_text={msg.get('text')}", flush=True)
                    elif msg.get("type") == "say":
                        print(f"event say url={msg.get('url')} text={msg.get('text')}", flush=True)
                        want["say"].set()
                    elif msg.get("type") == "error":
                        print(f"event error={msg.get('message')}", flush=True)
                        error_holder.append(str(msg.get("message")))
            except websockets.exceptions.ConnectionClosed:
                pass

        t0 = time.monotonic()
        recv_task = asyncio.create_task(receiver())
        await ws.send(json.dumps({"type": "start"}))
        await asyncio.wait_for(want["state"].wait(), timeout=60)
        # 末尾に 1s の無音を足す: WAV の途中で barge-in が起きても VAD が発話を確定できるように
        silence = b"\x00" * frame_bytes
        for i in range(nframes + 25):
            chunk = payload[i * frame_bytes:(i + 1) * frame_bytes] if i < nframes else silence
            await ws.send(chunk)
            await asyncio.sleep(0.04)

        try:
            await asyncio.wait_for(want["say"].wait(), timeout=args.timeout)
        except asyncio.TimeoutError:
            pass

        says = [e for e in events if e.get("type") == "say"]
        if says:
            await ws.send(json.dumps({"type": "playback_done"}))
            try:
                await asyncio.wait_for(want["listening_again"].wait(), timeout=10)
            except asyncio.TimeoutError:
                pass
        await ws.send(json.dumps({"type": "stop"}))
        try:
            await asyncio.wait_for(want["idle"].wait(), timeout=10)
        except asyncio.TimeoutError:
            pass
        stop_recv.set()
        recv_task.cancel()
        try:
            await recv_task
        except (asyncio.CancelledError, Exception):
            pass

    checks: dict[str, object] = {}
    bcs = [e for e in events if e.get("type") == "bc"]
    user_texts = [e for e in events if e.get("type") == "user_text" and e.get("text")]
    assistant_texts = [e for e in events if e.get("type") == "assistant_text" and e.get("text")]
    says = [e for e in events if e.get("type") == "say"]
    checks["bc"] = bool(bcs)
    checks["user_text"] = bool(user_texts)
    checks["assistant_text"] = bool(assistant_texts)
    checks["say"] = bool(says)
    checks["state_listening_again"] = "listening" in state_log[state_log.index("speaking") + 1:] if "speaking" in state_log else False
    checks["state_idle"] = "idle" in state_log

    say_check = {}
    async with httpx.AsyncClient(base_url=args.http_base, timeout=20) as client:
        for s in says:
            url = s.get("url", "")
            resp = await client.get(url)
            ok = resp.status_code == 200 and len(resp.content) > 44 and resp.content[:4] == b"RIFF"
            say_check[url] = {"status": resp.status_code, "bytes": len(resp.content), "wav": ok}
        checks["say_wav_ok"] = bool(say_check) and all(v["wav"] for v in say_check.values())
        clip_check = {}
        if bcs:
            clip = bcs[0].get("clip", "")
            resp = await client.get(clip)
            clip_check[clip] = {"status": resp.status_code, "bytes": len(resp.content)}
        checks["bc_clip_ok"] = bool(clip_check) and all(v["status"] == 200 and v["bytes"] > 44 for v in clip_check.values())

    bc_lat = [float(e["latency_ms"]) for e in bcs if isinstance(e.get("latency_ms"), (int, float))]
    bc_summary = {}
    if bc_lat:
        srt = sorted(bc_lat)
        bc_summary = {
            "n": len(srt),
            "min_ms": round(srt[0], 2),
            "median_ms": round(srt[len(srt) // 2], 2),
            "max_ms": round(srt[-1], 2),
            "last_ms": round(srt[-1], 2),
        }
    turn_timings = [e.get("timings") for e in says if isinstance(e.get("timings"), dict)]
    latency = {"bc_ms": bc_summary, "turn_timings": turn_timings}
    result = {
        "wav": str(wav_path),
        "frames": nframes,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "latency": latency,
        "checks": checks,
        "say_check": say_check,
        "clip_check": clip_check,
        "state_log": state_log,
        "errors": error_holder,
        "events": events,
    }
    out_path = ROOT / "logs" / "smoke_result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("CHECKS", json.dumps(checks, ensure_ascii=False), flush=True)
    print("LATENCY", json.dumps(latency, ensure_ascii=False), flush=True)
    print(f"saved {out_path}", flush=True)
    if not all(bool(v) for v in checks.values()):
        raise SystemExit(1)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", nargs="?", default=os.environ.get("AIZUCHI_SMOKE_WAV", DEFAULT_WAV))
    ap.add_argument("--url", default=os.environ.get("AIZUCHI_WS_URL", "ws://127.0.0.1:8765/ws"))
    ap.add_argument("--http-base", default=os.environ.get("AIZUCHI_HTTP_BASE", "http://127.0.0.1:8765"))
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("SMOKE_TIMEOUT", "300")))
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

