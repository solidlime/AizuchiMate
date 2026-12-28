# aizuchi-voice 完了レポート

ローカル音声会話エージェント（声のあいづち付き）— `C:/Users/Owner/projects/aizuchi-voice`

## 起動
```powershell
cd C:\Users\Owner\projects\aizuchi-voice
.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8765
```
→ ブラウザで `http://127.0.0.1:8765/` を開き「会話を始める」。Irodori-TTS ワーカーはサーバーが自動起動する。

## 構成
- ブラウザ（CDNなし単一HTML）: 16kHz mono PCM16 40ms フレームを WS 送信、echoCancellation:true、bc/応答を直列再生キューで再生、`playback_done` を返す
- `server.py`: 1接続につき 受信 / 解析（RMS VAD + MaAI bc_type）/ ターン（faster-whisper → LiteLLM → Irodori-TTS）の3並行タスク。AI再生中は mic を解析に渡さない。BC は listening + 発話中 + 1.2s クールダウンのみ。
- あいづち: 京都大学 MaAI bc_type ver3 medium+（CPU, `maai-kyoto/vap_bc_type_jp`）
- STT: faster-whisper large-v3 (GPU, int8_float16)
- LLM: LiteLLM `http://nas:4000/v1` の `opencode-go/claude-haiku-5-5`（`AIZUCHI_LLM_MODEL` で上書き可、キーは `~/.pi/agent/auth.json` を実行時参照）
- TTS: Irodori-TTS v4（別 venv の常駐ワーカー、`scripts/tts_worker.py`）。BC クリップ C1..C8 は同モデルで合成した固定 wav。

## 実測（2026-12-28, RTX 4090 / ComfyUI 同居）
| 項目 | 値 |
|---|---|
| pytest | 30 passed |
| BCレイテンシ（フレーム到着→bc送出） | 16–32 ms（**50ms以内 ✓**） |
| STT（warm） | 0.5 s前後 |
| LLM（haiku-5-5） | 1.2–2.1 s |
| TTS（warm, 1文） | 2.4 s |
| 発話終了→最初の音声（warm） | 約5.0 s（cold 初回 約38 s：モデルロード込み） |
| Irodori 起動 VRAM | 1433 → 5065 MiB（+3.6GB） |
| smoke | 全チェック true（bc/user_text/assistant_text/say/状態遷移/wav実在） |
| ブラウザ（ヘッドレスChromium＋擬似マイク） | bc あり、自然な日本語応答、speaking→listening、console error なし |

## 正直な但し書き
- 50ms はあいづち（BC）のサーバ内レイテンシの話。会話応答（発話終了→音声）はモデル構成上 ~5s（warm）で、50ms は無理。
- 実機マイク＋スピーカーでの人間操作、barge-in（AI発話中の割り込み）、4224/1008 の異常系 UI 実表示は未検証。
- 起動時にモデルロードで数十秒かかる。2回目以降の起動・合成は速い。
