# aizuchi-voice — ローカル音声会話エージェント（声のあいづち付き）— PLAN v2 (Oracle BLOCK 指摘反映)

## 目的
ブラウザ(localhost:8765)で話しかけると、AI が
1) 話している最中に「うん」「へえ」「ああ」等の**声のあいづち**を自然なタイミング・種類で返し、
2) 話し終わったら日本語で短く応答する。ハイブリッド構成（STT/TTS/あいづち=ローカル、頭脳=LiteLLM）。

## 環境（実測済み 2026-12-28）
- RTX 4090 24GB（空き≈16GB）、Python 3.12.10、uv 0.13.7。
- LiteLLM: http://nas:4000/v1、キーは `~/.pi/agent/auth.json` の `litellm.key`。既定モデル `opencode-go/gemini-4-argon`（実測OK）。
- プロジェクト: `C:/Users/Owner/projects/aizuchi-voice`（.venv 作成済み: maai, faster-whisper, soundfile, numpy, fastapi, uvicorn, websockets, httpx, pytest 導入済み）
- MaAI の Chunk 入力: `audio_samples_per_frame = round(16000/frame_rate)`（bc_type ver3 = 12.5Hz → 1280）。`MaaiInput.Chunk.put_chunk(np.float32配列)` は任意長でよく、`Maai.process` が buffer に積んで 1280 貯まるごとに推論する。

## 並行モデル（Oracle BLOCK#1 必須）
WS 接続ごとに役割を分ける:
1. **受信タスク**: WS から読むだけ。binary PCM → `mic_q` に put。JSON → 制御フラグ。
2. **解析タスク** (thread): `mic_q` を drain して
   - RMS 計算（VAD 用の短窓） → 発話区間検出 → `turn_q` へ（下記）
   - AI 再生中(`speaking`)は解析せず、MaAI には同じ長さのゼロを投入（Oracle#2）
   - `MaaiInput.Chunk` に PCM16→float32 を投入、`result_dict_queue.get_nowait()` → `interpret_bc_type()` → BC判定
3. **ターンタスク** (thread or asyncio task): 無音 0.8s 検出で発火 → ユーザーターン音声バッファを STT → LLM → TTS → send。`thinking`/`speaking` 中は BC を出さない（サーバ側で抑制, Oracle#7）。

状態: `idle → listening → thinking → speaking → listening`。`speaking` はクライアントの `{"type":"playback_done"}` で終了。

## 自己音声（Oracle#2）
- ブラウザ: `getUserMedia({audio:{echoCancellation:true, noiseSuppression:true, autoGainControl:true, channelCount:1}})`。
- サーバ: `state == speaking` の間、受信 PCM は VAD/MaAI に渡さずゼロを流す（=AI の声を聞かない）。barge-in は v1 では諦める（README に明記）。
- クライアント再生: bc と say を直列キューで再生、終わったら `playback_done` 送信。

## プロトコル（確定版, Oracle#6）
client→server:
- binary: PCM16LE / 16kHz / mono / 640 sample(40ms) フレーム
- JSON: `{"type":"start"}` / `{"type":"stop"}` / `{"type":"playback_done"}`
server→client JSON:
- `{"type":"state","value":"listening|thinking|speaking|idle"}`
- `{"type":"bc","code":"C1","name":"…","role":"…","clip":"/clips/C1.wav","p_bc":0.71}`
- `{"type":"user_text","text":"…"}`
- `{"type":"assistant_text","text":"…"}`
- `{"type":"say","id":"…","text":"…","url":"/audio/<id>.wav"}`
- `{"type":"error","message":"…"}`
（`playback_done` は say/bc の再生キューが空になったらクライアントが送る。サーバは最後の say 後だけでなく bc 中も speaking 扱いはしない: bc は listening のまま。）

## 実装順（Oracle#3 必須: スタブTTSで先に端末〜端末を通す）
1. `tests/test_*.py`（VAD境界・文分割・BCクールダウン/state抑制・WSプロトコル）
2. `aizuchi/audio.py`, `aizuchi/maai_bc.py`（Chunk仕様は実機で確認）
3. `server.py`（WS, 3タスク, VAD, faster-whisper STT, LiteLLM, TTS=`aizuchi/tts.py`）
   - TTS バックエンドは `synth(text) -> wav_path` の関数1つ。まずスタブ（無音/ビープの wav を返す）。
   - `aizuchi/llm.py` は作らず server.py に直接 httpx 1呼び出し。
4. `static/index.html`（1ファイル、CDNなし。マイク取得→16k PCM16 送信、MC(状態)表示、文字起こし、bc/say再生直列キュー）
5. ここで一度通し検証（smoke_ws.py: WAV を WS に流して bc と応答イベントを確認）
6. **Irodori-TTS**（Oracle#4）: `git clone https://github.com/Aratako/Irodori-TTS vendor/Irodori-TTS` → `uv sync --extra cu128`（別 venv）
   - `scripts/tts_worker.py`: 常駐プロセス、stdin に JSONL `{"id","text"}` → 合成して `audio_out/<id>.wav` に保存 → stdout に `{"id","path","sr"}` を1行。起動時に model 一度ロード。
   - `aizuchi/tts.py` は worker をサブプロセス起動して JSONL で話す（`vendor/Irodori-TTS/.venv/Scripts/python.exe`）。
   - `scripts/make_bc_clips.py`: C1..C8 の代表表現を同一話者設定で合成 → `clips/C1.wav`..`clips/C8.wav`
   - Irodori が環境的に動かない場合のみ: `TTS_BACKEND=stub` で退避し、理由を報告。

## あいづち判定（bc）
- `info = maai.interpret_bc_type(result, top_k=2, timing_threshold=0.5)` → `should_backchannel`
- 出す条件: should_backchannel かつ state==listening かつ 前回BCから 1.2s 経過 かつ ユーザーが直近 0.3s 以内に発話中（RMS>threshold）
- 送出: `{"type":"bc", ..., "clip":"/clips/<code>.wav"}`。クライアントはその wav を再生。

## 削る（Oracle 推奨）
hello/config メッセージ、clips.json、独立 llm.py、カバレッジ目標の形式化（テストは VAD/文分割/BCゲート/state遷移の4本で十分）、README の過剰な作り込み。

## ファイル構成
```
aizuchi-voice/
  PLAN.md  README.md  pyproject.toml(requirements.txt)
  server.py
  aizuchi/{__init__,audio,maai_bc,tts}.py
  static/index.html
  scripts/{tts_worker.py, make_bc_clips.py, smoke_ws.py}
  clips/C1..C8.wav
  tests/
  vendor/Irodori-TTS/   (clone、別venv)
  audio_out/            (生成wav, gitignore)
```

## 検証（完了条件）
- pytest 全通し（失敗0）
- `uvicorn server:app --host 127.0.0.1 --port 8765` 非同期起動 → `GET /` 200 → `scripts/smoke_ws.py` で WAV 入力から bc イベント・user_text・assistant_text・say(url の wav が実在し非空) を確認
- Irodori 実合成: 日本語テキスト → wav 生成成功（長さ>0.3s）、起動後 VRAM 使用量を記録
- ブラウザ: 可能なら Playwright 等で `http://127.0.0.1:8765` を開きコンソールエラーなし＋WS接続＋(偽マイク or 実マイク)で UI が反応
- 秘密情報ゼロ（auth.json のキーはログに出さない）

## 制約
- UI は CDN なし、日本語。
- 応答は口語・1〜3文。システムプロンプトで「短く自然に、敬語は使いすぎない」等。
- 禁止操作: git push --force / commit --no-verify など。


## v3追加: ヘルタ人格・Nous記憶・応答待ちfiller

### 実装済み (v3)
- タブ占有率バグ修正: 同時接続 1 本制限 (4224) を廃止し「最後の接続が勝つ」方式へ。新規 `/ws` 接続で既存セッションを `evict` (旧 ws を close code 4001、`_stop` / active=False) し、旧セッションの finally 完了 (`Session.done`) を待ってから新 Session を `_current` に登録する。
- ヘルタ人格 + Nous 接続 (`aizuchi/nous.py`): `GET /api/chat/{persona}/config` の `system_prompt` を TTL 600s キャッシュ、失敗時はローカル fallback。`GET /api/search/{persona}?q=...&limit=3` の `injection` のみを使用。設定は `~/.pi/agent/nous.json` (`AIZUCHI_NOUS_JSON` で上書き)、鍵はログ・コードに出さない。`generate_reply(history, user_text)` のシグネチャは維持し、system = persona + 音声スタイル + recall。
- 応答待ち filler: 事前合成クリップを廃止し、thinking 中だけ動く `_think_loop` が発話ごとに `generate_filler` (LLM) → `synthesize_filler_speech` (専用 speech.cpp ワーカー、起動失敗時は共有へフォールバック) でつなぎセリフをリアルタイム生成して `filler` イベント (`/audio/<id>.wav`) を送出。`THINK_FILLER_PROB` (既定 0.75) で抽選、`THINK_FILLER_MIN_DELAY` (1.2s+0〜0.5s ジッター) で1件目、`THINK_FILLER_SECOND_DELAY` (6.0s±20%) で2件目以降、最大 `THINK_FILLER_MAX` (2)。`thinking` を抜けたら破棄、連続同一文面は回避。think TTS ワーカーは startup 時に background prewarm。クライアントは bc/say/filler を同じ直列キューで再生。

### Nous 記憶処理計画 (書き戻し)
現ターンは **recall のみ** (読み出しのみで書き込みなし)。会話の応答パスに書き込みを載せず、遅延を出さないため、書き戻しは disconnect 後またはバックグラウンド処理で段階導入する。

- **Phase 1: 会話ログ保存**
  - セッションの user/assistant 発話をローカル JSONL (`data/voice_sessions/<session_id>.jsonl`) に追記保存する。応答生成・TTS のクリティカルパスからは外し、非同期または disconnect 後にフラッシュする。`data/` は gitignore 対象。
- **Phase 2: セッション終了後の事実抽出と記憶書き戻し**
  - disconnect 後 (またはバックグラウンド worker) にローカル LLM で会話ログから「新しく覚えた事実・好み・約束」を抽出する。
  - 抽出した候補は既存の記憶検索 (Nous search) で重複排除し、新規分だけ `POST /api/memories/herta` に `{content, importance, tags:["voice"]}` で登録する (Nous API)。失敗は黙って諦め、会話・ログを壊さない。鍵・Authorization はログに出さない。
- **Phase 3: 感情・状態連携**
  - 感情・状態の `update_context` 連携は Phase 1/2 と切り離して別途設計・導入する。Phase 2 までが安定するまで応答パスには影響させない。
