"""Build an STT eval set (Japanese utterances) with the herta TTS worker."""
from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aizuchi.audio import SAMPLE_RATE, resample_to_16k
from aizuchi.tts import get_tts

DEFAULT_OUT = ROOT / "data" / "stt_eval"

REFS = [
    "うん、わかった。",
    "えっと、ちょっと待ってね。",
    "それ、面白いじゃん。",
    "今日は疲れたなあ。",
    "LiteLLMの設定を確認して。",
    "GPUの使用量はどれくらい？",
    "Tailscaleでつないでみよう。",
    "Pythonで書いてあるんだよね。",
    "クロードとジェミニ、どっちがいいかな。",
    "ヘルタって呼んでいいよ。",
    "アリスとボブに伝えておいて。",
    "来週の水曜日は空いてる？",
    "三百二十円を払った。",
    "午後三時半に会おう。",
    "あのさ、さっきの話なんだけど、もう一回説明してもらえる？",
    "えーと、確かファイルはサーバーの方にあると思う。",
    "あ、ごめん、聞いてなかった。",
    "なるほどね、了解した。",
    "それで、次はどうすればいいの？",
    "マイクの調子が悪いみたい。",
    "ログを確認しておくね。",
    "ワイヤレスイヤホンを買ったんだ。",
    "すごい便利だね、それ。",
    "うーん、ちょっと考えさせて。",
]


def _to_16k_mono(src: Path, dst: Path) -> None:
    with wave.open(str(src), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"unsupported sample width {sw}: {src}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    data = resample_to_16k(data, sr, SAMPLE_RATE)
    pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "refs.json").write_text(
        json.dumps(
            [{"file": f"u{i:02d}.wav", "text": t} for i, t in enumerate(REFS, 1)],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    tts = None
    generated = 0
    skipped = 0
    try:
        for i, text in enumerate(REFS, 1):
            dst = out / f"u{i:02d}.wav"
            if dst.exists() and not args.force:
                skipped += 1
                continue
            if tts is None:
                tts = get_tts()
            try:
                wav = tts.synth(text)
            except Exception as exc:
                print(
                    f"TTS synth failed for {dst.name}: {exc}\n"
                    "SpeechCpp TTS worker/model (irodori-tts-mf) が使えるか確認して。",
                    file=sys.stderr,
                )
                return 1
            try:
                _to_16k_mono(Path(wav), dst)
            finally:
                try:
                    Path(wav).unlink()
                except OSError:
                    pass
            generated += 1
            print(f"[{i}/{len(REFS)}] {dst.name}: {text}")
    finally:
        if tts is not None:
            tts.close()

    print(f"stt eval: {generated} generated, {skipped} skipped, {len(REFS)} total -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
