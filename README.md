# AizuchiMate

ローカル環境で動く、**声のあいづち**付きの日本語音声会話エージェント。音声だけでなく、テキスト入力でも会話できる。

ユーザーが話している途中にも「うん。」「へえ。」「そうだよね。」を自然なタイミングで差し込み、アバターが頷き・表情・口パクで応える。会話の人格と記憶は Nous サーバから取得し、調べ物や PC 作業はサブエージェント（pi CLI）に任せて、結果だけを会話に戻してくる。

> 詳細な設定・内部仕様は [docs/REFERENCE.md](docs/REFERENCE.md) を参照。

## 主な特徴

### 声のあいづち（バックチャネル）
- **MaAI 3モデル同時構成**（`MaaiMultiple`, 80ms/frame）: `bc_type v3 medium`（相槌のタイミング＋型）＋ `VAP v3 medium`（次に誰が話すか）＋ `nod normal-ver2`（頷き）
- **文脈 BC**: `modernbert-ja-70m-aizuchi`（ONNX, 70M）が部分 STT のテキストと直前の発話から相槌クラスを判定し、クラス専用クリップに差し替え（`none` 高確信・文末検出時は抑制）
- 相槌クリップは **C1〜C16** の16種（うん／へえ／そうだね 等、ヘルタ声で生成）
- **終端予測（endpoint hold）**: 文末の接続表現・VAP の `p_future`・文脈モデルの発話完了確率で「まだ話し続けるか」を判定し、ターンを確定する前に少し待つ
- 発話開始直後の早すぎる相槌、連発、話し終わり際の相槌は各種ゲートで抑制

### 会話パイプライン
- **AEC**: 再生信号を参照したエコーキャンセル（バルク遅延推定＋サブブロック NLMS）
- **VAD / barge-in**: 発話区間検出、発話中の割り込みで旧ターンを破棄して新ターンを処理
- **STT**: speech.cpp 常駐ワーカー `haas-ja-v1.5:q8_0`（日本語専用）。失敗時は faster-whisper `large-v3` にフォールバック
- **LLM**: LiteLLM（OpenAI 互換）の SSE ストリーミング。文単位で TTS を開始するので初声が速い
- **TTS**: speech.cpp 常駐ワーカー `irodori-tts-v5-mf:q8_0`（Irodori-TTS v5-Small-MF, 48kHz）＋参照音声 `herta.wav` による声クローン
- **TTS バックエンド**: `irodori-v5`（speech.cpp）/ `irodori-cpu` / `chibi-tts` / `stub` を設定パネルまたは `POST /api/tts/backend` で切替（`chibi-tts` は固定音声 yamato/mio）。`irodori`（Python 版）は環境変数 `TTS_BACKEND=irodori` 専用
- **演技タグ（音響監督）**: `irodori-acting` 常駐ワーカーが文へ `[excited]` 等の演技タグを自動付与し、irodori 系バックエンドの合成テキストにだけ渡す（表示・履歴は素の文のまま）。ON/OFF は設定パネルまたは `POST /api/settings` の `acting_tags`（既定 ON）。有効化には専用 venv `.venv-acting`（`pip install irodori-acting`）が必要で、未導入・OFF・失敗時は素の文で合成する
- **コンテキスト圧縮**: pi/ACP 方式の要約ベース圧縮（`aizuchi/compact.py`）
- **音声モデル管理**: 参照 WAV の検証と `speech voice` によるボイスファイル生成・切替（設定パネル / `GET /api/voices`・`POST /api/voices/active`・`POST /api/voices/generate`）

### 人格・記憶
- **Nous サーバ**から system prompt（persona）を取得し、ターンごとに記憶＋wiki をハイブリッド検索（RRF 統合、JST の時間範囲指定対応）して回想として注入
- 固定文ではなく、会話の流れで自然に振る舞う

### サブエージェント（`delegate_task`）
- LLM の tool call から **pi CLI（RPC モード）** のサブエージェントに作業を委譲し、結果が届いたら自動で報告ターンを回す
- **steer**（実行中の追加指示）/ **cancel** / **retry**（失敗・タイムアウト時）/ **depends_on**（前タスクの結果を次に渡す）/ **status** / **search**（会話ログ検索）
- 部分結果（partial_result）の返却、最大5並列、`data/agent_tasks.json` に永続化
- 詳細: [docs/HANDOFF_delegate_task_state.md](docs/HANDOFF_delegate_task_state.md)

### アバター・UI
- **テキストチャット**: マイク権限なしでも入力欄から送信でき、返答はログ表示＋音声再生＋アバター口パク。音声セッションと併用可能。複数ブラウザ同時接続でログ・状態・音声をリアルタイム共有し、会話ログと LLM 文脈は `data/conversation.json` に保存してサーバー再起動後も引き継ぐ
- VRM アバター（`static/avatar/`）: 頷き・口パク・感情表現、`set_avatar_emotion` tool から表情を変更
- 単一 HTML・CDN なしの UI: アバター左・チャット右、チャットとログは独立スクロール、リロードでログ復元
- エラーはトースト通知、設定パネルからアシスタント名変更（`GET/POST /api/settings`）・TTS バックエンド切替・音声モデル切替/生成が可能
- 新しいタブで開くと旧タブのセッションを追い出して切り替わる（last-tab-wins）
- アバター配信は Nous 互換ルート（`/api/chat/{persona}/avatar/manifest` / `files/{path}`）

## アーキテクチャ

```
ブラウザ（マイク 16kHz PCM16 / アバター / 単一HTML UI）
   │  WebSocket /ws
   ▼
server.py（FastAPI）
   ├─ 解析ループ: AEC → VAD →（発話中）MaAI（bc_type + VAP + nod）＋ 部分STT + 文脈BC → bc イベント
   ├─ ターンループ: STT（speech.cpp worker） → LLM（SSE ストリーミング） → 文分割 → TTS → say
   ├─ Nous: persona prompt / 記憶・wiki recall
   ├─ pi CLI サブエージェント（最大5並列） → agent_log / 完了レポート → 報告ターン
   └─ HTTP: /api/settings, /api/tts/backends, /api/tts/backend, /api/voices*, /clips/*, /audio/*, /api/chat/{persona}/avatar/*
```

| パス | 役割 |
|---|---|
| `server.py` | FastAPI サーバー（WS `/ws`、HTTP、セッション状態機械、ツール実行、ログ） |
| `aizuchi/aec.py` | 再生参照のエコーキャンセル |
| `aizuchi/audio.py` | PCM16⇔float32、RMS、VAD |
| `aizuchi/maai_bc.py` | MaAI 3モデルラッパー、BC ゲート |
| `aizuchi/text_bc.py` | 文脈 BC（modernbert-ja-70m-aizuchi ONNX）、部分 STT 用バッファ |
| `aizuchi/nous.py` | Nous persona / 記憶検索 |
| `aizuchi/stt.py` | STT バックエンド（speech.cpp worker / faster-whisper） |
| `aizuchi/tts.py` | TTS バックエンド群と文分割 |
| `aizuchi/acting.py` | 演技タグ付けクライアント（`scripts/acting_worker.py` 常駐ワーカー） |
| `aizuchi/subagent.py` | pi CLI RPC サブエージェント、プール |
| `aizuchi/task_store.py` | タスク状態の永続化・検索・依存関係 |
| `aizuchi/compact.py` | 会話履歴の圧縮（要約） |
| `aizuchi/voices.py` | 参照音声の検証・ボイスファイル生成 |
| `static/index.html` | UI 本体 |
| `static/avatar/` | アバター描画（VRM ステージ・ジェスチャー） |
| `scripts/` | クリップ生成、STT 評価、バトル、smoke 等 |
| `tests/` | pytest（581 tests） |

## 必要なもの

- **Windows 11** ＋ Python 3.12（`.venv`）
- **speech.cpp** 0.20.3+（`speech` CLI: TTS/STT ワーカー、ボイス生成）
- **LiteLLM**（OpenAI 互換エンドポイント、既定 `http://nas:4000/v1`）と API キー（`~/.pi/agent/auth.json` の `litellm.key` を実行時に読む）
- **Nous サーバ**（`~/.pi/agent/nous.json` に `url` / `persona` / `apiKey`）
- **MaAI モデル**（`vendor/maai_models/`, gitignore）:
  - `vap_bc_type_v3_medium_jp.pt`
  - `vap_v3_medium_mc_jp.pt`
  - `vap-nod_mimi_state_dict_erica_12.5hz_20000msec.pt`
- **文脈 BC モデル**（`vendor/modernbert_aizuchi/`, gitignore）: `aizuchi.int8.onnx`, `tokenizer.json`, `labels.json`（`sakasegawa/modernbert-ja-70m-aizuchi`, MIT）
- **声クローン参照 WAV**: `%LOCALAPPDATA%\speech.cpp\models\herta.wav`
- 任意: **pi CLI**（サブエージェント利用時）、GPU（TTS/STT ワーカーは既定 `--device gpu`）、**演技タグ**（`.venv-acting` に `irodori-acting`。無い場合は素の文で合成）

## セットアップ

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install fastapi uvicorn websockets httpx numpy soundfile faster-whisper maai onnxruntime tokenizers pytest
```

モデル・参照音声の配置は [docs/REFERENCE.md](docs/REFERENCE.md) の「セットアップ」を参照。

## 起動

```powershell
# 通常起動（既定 TTS_BACKEND=irodori-v5 / speechcpp, ヘルタ声）
.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8765

# バックグラウンド起動の例
$p = Start-Process -FilePath ".venv\Scripts\python.exe" `
  -ArgumentList "-u","-m","uvicorn","server:app","--host","127.0.0.1","--port","8765" `
  -WorkingDirectory (Get-Location) -PassThru `
  -RedirectStandardOutput "logs/server.out.log" -RedirectStandardError "logs/server.err.log" -NoNewWindow
$p.Id | Out-File -Encoding ascii logs/server.pid
```

ブラウザで `http://127.0.0.1:8765/` を開き「開始」を押す（マイク権限が必要）。スマホからは Tailscale 等の HTTPS 経由でアクセスできる（`tailscale serve` で 8765 を公開）。

## 設定

環境変数で調整する（全一覧は [docs/REFERENCE.md](docs/REFERENCE.md)）。主なもの:

| 変数 | 既定 | 説明 |
|---|---|---|
| `AIZUCHI_LLM_MODEL` | `opencode-go/deepseek-v4.1-flash` | LiteLLM のモデル名 |
| `AIZUCHI_LLM_BASE_URL` | `http://nas:4000/v1` | LiteLLM base URL |
| `STT_BACKEND` / `STT_MODEL` | `speechcpp` / `haas-ja-v1.5:q8_0` | STT バックエンドとモデル |
| `TTS_BACKEND` | `speechcpp`（別名 `irodori-v5`） | `irodori-v5` / `irodori-cpu` / `chibi-tts` / `irodori` / `stub` |
| `MAAI_COMBINED` | `1` | `1` で bc_type + VAP + nod の3モデル同時、`0` で bc_type 単体（CPU 節約） |
| `BC_TEXT` | `1` | `0` で文脈 BC と部分 STT を無効化 |
| `AIZUCHI_NOUS_ENABLED` | `1` | `0` で Nous 連携を無効化 |

- アシスタント表示名は UI の設定パネル、または `GET/POST /api/settings`（`data/settings.json` に保存）。同 API の `acting_tags` で演技タグの ON/OFF を切替（詳細は REFERENCE）
- TTS バックエンドは設定パネルまたは `POST /api/tts/backend`（`data/settings.json` の `tts_backend` が `TTS_BACKEND` より優先）、音声モデルは設定パネルまたは `/api/voices*`（詳細は REFERENCE）
- 会話ログは `data/sessions/voice-*.jsonl` に全イベントを保存（gitignore）
- 音声クリップは `clips/C1..C16.wav`（`scripts/make_bc_clips.py` で再生成可能）

## テスト

```powershell
.venv\Scripts\python.exe -m pytest -q   # 648 passed
```

## 開発メモ

- 評価用スクリプト: `scripts/make_stt_eval.py`（TTS 音声＋正解テキストの生成）、`scripts/stt_battle.py`（CER・レイテンシ比較）、`scripts/smoke_ws.py`（WS の end-to-end smoke）
- ログ: `data/sessions/*.jsonl`、`logs/server.out.log` / `server.err.log`
- バックエンド未配線（モジュールは実装・テスト済み、HTTP/UI 統合は進行中）:
  - モバイル UI のレスポンシブ対応（#25 で対応済み・実機確認は随時）

## クレジット

本プロジェクトは以下のオープンソース／公開モデルを利用している（各ライセンスに従う）:

- [speech.cpp](https://github.com/...): TTS/STT ワーカー
- Irodori-TTS v5（Aratako）/ `Aratako/Irodori-TTS-v5-Small-MF`
- [MaAI](https://github.com/)（maai-kyoto）/ `vap_bc_type_v3_medium_jp` ほか
- [`sakasegawa/modernbert-ja-70m-aizuchi`](https://huggingface.co/sakasegawa/modernbert-ja-70m-aizuchi)（MIT）
- [chibi-tts](https://github.com/simulacra-inc/chibi-tts)（Apache-2.0, オプション）
- pi CLI（サブエージェント, オプション）

## ライセンス

未設定（リポジトリのライセンスは未決定）。
