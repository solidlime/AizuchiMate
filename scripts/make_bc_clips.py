"""Synthesize the 16 backchannel clips (clips/C1.wav .. C16.wav) via get_tts().

Uses the same TTS backend/voice as the server (default speech.cpp with the herta voice).
Cluster meanings come from the maai v3 medium+ bc_type checkpoint metadata.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aizuchi.tts import AUDIO_DIR, get_tts

# Representative short utterances for each cluster of maai v3 bc_type (8 clusters).
CLIPS = {
    "C1": "うん。",            # 短め・静か (うん) / 控えめな継続促し
    "C2": "うん、はい。",      # 下降調・抑揚大 (うん/はい) / 明確な了解
    "C3": "へえ。",            # 長め・上昇調 (ああ/へえ) / 感心・驚き
    "C4": "はい。",            # 短め・明瞭 (はい/あ) / てきぱき応答
    "C5": "うーん。",          # 標準・平坦 (うん/うーん) / しっかり同意
    "C6": "うんうん。",        # 反復 (うんうん) / 積極的共感
    "C7": "うーん、そうだね。",  # 長め・低め (うーん) / 熟考・傾聴
    "C8": "あっ。",            # 超短尺 (あ/ん) / 瞬間的気づき
    "C9": "なるほど。",        # understand / 納得・理解
    "C10": "そっか。",         # empathy / 共感・受け止め
    "C11": "ちょっと見てみるね。",  # work / 確認・作業予告
    "C12": "たしかに。",       # agree / 同意
    "C13": "おー。",           # cheer / 感心・鼓舞
    "C14": "え、そうなんだ。",  # surprise / 驚き
    "C15": "あ、ごめんね。",    # correct / 訂正・謝罪
    "C16": "えっと。",         # check / 確認・保留
}


def main() -> int:
    out_dir = ROOT / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(sys.argv[1:])
    tts = get_tts()
    try:
        for code, text in CLIPS.items():
            if wanted and code not in wanted:
                continue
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
