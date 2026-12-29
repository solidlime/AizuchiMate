"""Synthesize the 4 thinking filler clips (clips/T1.wav .. T4.wav) via get_tts().

Same backend/voice as the server (default speech.cpp with the herta voice).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aizuchi.tts import AUDIO_DIR, get_tts

CLIPS = {
    "T1": "うーん…",
    "T2": "ふうん、ちょっと待ってね",
    "T3": "そうだね、考えてみるね",
    "T4": "うん、ちょっと待ってて",
}


def main() -> int:
    out_dir = ROOT / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    tts = get_tts()
    try:
        for code, text in CLIPS.items():
            path = tts.synth(text)
            dst = out_dir / f"{code}.wav"
            shutil.copyfile(path, dst)
            try:
                if Path(path).resolve().parent == AUDIO_DIR.resolve():
                    Path(path).unlink()
            except OSError:
                pass
            print(f"{code}: {text} -> {dst} ({dst.stat().st_size} bytes)", flush=True)
    finally:
        tts.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
