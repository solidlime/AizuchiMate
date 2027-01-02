# AizuchiMate（詳細リファレンス）

ローカル環境で動く日本語の音声会話エージェント。ブラウザのマイク音声を WebSocket で送り、VAD + speech.cpp ワーカー (haas-ja-v1.5:q8_0) で発話を認識し、LiteLLM 経由で短い口語応答を生成、speech.cpp ワーカー (Irodori-TTS v4.1-Small-MF, ヘルタ声クローン) で音声合成して返す。会話中は MaAI による「声のあいづち」(C1〜C16) を適宜再生し、応答待ち中は発話ごとにリアルタイム生成する「考える間つなぎ」のセリフをヘルタ声で合成して間を埋める。人格は Nous サーバ (persona: herta) の system prompt と記憶コンテキスト (recall) を使う。

## 構成

- `server.py` — FastAPI サーバー。`/` (UI)、`/ws` (WebSocket)、`/clips/C1..C16.wav`、`/audio/<id>.wav`
- `aizuchi/audio.py` — PCM16⇔float32、RMS、発話ターン検出 (VAD境界)
- `aizuchi/aec.py` — 再生信号参照のエコーキャンセル (バルク遅延推定 + サブブロック NLMS、numpy のみ)
- `aizuchi/maai_bc.py` — MaAI bc_type ver3 ラッパー、BCゲート (listening + 発話開始から `BC_MIN_SPEECH_SEC=1.0` 秒経過 + 発話中 + クールダウン; サーバ既定は `BC_COOLDOWN_SEC=0.7` / `BC_SPEECH_WINDOW_SEC=0.8`)
- `aizuchi/text_bc.py` — 文脈 BC 判定 (modernbert-ja-70m-aizuchi ONNX)。発話中 0.5s ごとの部分 STT + 直前のアシスタント発話から相槌クラスを判定しクラス専用クリップ C9..C16 等 (mapping は `TEXT_BC_CLIP`: understand=C9, empathy=C10, work=C11, agree=C12, cheer=C13, surprise=C14, correct=C15, check=C16, flow/hold=C1, ack=C4, think=C7) を差し替え (`none` 高確信・`complete >= BC_TEXT_COMPLETE_MAX` は抑制、低確信は中立 C1「うん。」、発話途中の work/check/agree/correct/ack/think は `complete < BC_TEXT_MID_COMPLETE` なら抑制、部分テキスト無し・モデル不在/例外は許可コード (C1/C2/C3/C5/C6/C8) の MaAI 音響クラスにフォールバック)
- `aizuchi/nous.py` — Nous サーバからヘルタ人格 prompt (TTL 600s キャッシュ) と記憶検索 (recall / search) を取得。search は記憶 (`results`) と wiki を全対象に `/api/search/{persona}` を `mode=hybrid` (既定、あいまい検索+キーワード検索)・`limit=100` で引き、時間範囲 (`date_from`/`date_to`、JST 解釈、memory は created_at、wiki は `/api/wiki/{persona}` の updated を UTC→JST 変換) で絞り、memory/wiki をそれぞれの順位から RRF `1/(60+rank)` で統合して上から top_k (既定 5、`AIZUCHI_RECALL_TOP_K`) 件を返す。失敗時はローカル fallback / 空文字で会話を止めない
- `aizuchi/stt.py` — STT バックエンド選択 (speechcpp 常駐ワーカー / faster-whisper、既定 speechcpp)
- `aizuchi/tts.py` — 文分割、TTS バックエンド選択 (speechcpp / irodori / stub、既定 speechcpp)
- `static/index.html` — CDN なしの単一HTML UI (16kHz mono PCM16 640sample/40ms 送信、echoCancellation:true、状態表示、直列再生キュー、playback_start/playback_done 送信、テキスト composer から `text_input` 送信)。ページ読込で WebSocket に自動接続して `sync` を送り、サーバの会話ログを表示する (複数ブラウザ同時接続で状態・ログ・音声を共有、マイク所有が移ると `capture_revoked` で録音停止)
- `scripts/tts_worker.py` — 別 venv の Irodori-TTS を JSONL (stdin/stdout) で駆動するワーカー
- `scripts/smoke_ws.py` — WAV を 40ms フレームで流して WS プロトコルとレイテンシを検証
- `scripts/make_bc_clips.py` — `get_tts()` (既定 speech.cpp + ヘルタ声) で `clips/C1..C16.wav` を生成
- `tests/fixtures/smoke_user.wav` — smoke 用の日本語発話 (Irodori-TTS で生成、48kHz→16k変換は smoke 側で実施)
- `vendor/Irodori-TTS/` — Irodori-TTS の浅い clone と専用 venv (gitignore)
- `vendor/Irodori-TTS-v4/` — 実際に使用した v4 フォールバック環境 (gitignore)
- `vendor/maai_nemotron/` — MaAI Nemotron ONNX の実体コピー (gitignore、medium+ 使用時)
- `vendor/maai_models/` — MaAI medium チェックポイントのローカル配置 (gitignore)
- `vendor/modernbert_aizuchi/` — 文脈 BC モデル (`aizuchi.int8.onnx`, `tokenizer.json`, `labels.json`、gitignore)

## セットアップ

### 本体 venv

`.venv` に導入済み (fastapi / uvicorn / websockets / httpx / numpy / soundfile / faster-whisper / maai / onnxruntime / tokenizers / pytest)。作り直す場合は Python 3.12 で:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install fastapi uvicorn websockets httpx numpy soundfile faster-whisper maai onnxruntime tokenizers pytest
```

STT は既定で speech.cpp ワーカーの `haas-ja-v1.5:q8_0` (日本語専用, 0.68GB)。サーバ起動時にワーカーを preload し、発話ごとのモデルロードを避ける。speech.cpp / ワーカーが起動できない環境では faster-whisper `large-v3` / CUDA / int8_float16 にフォールバックし、さらにロード失敗時は `medium` CUDA → `medium` CPU にフォールバックする (初回はモデル DL が走る)。

### MaAI モデル

既定は `MaaiMultiple` の 3 モデル同時構成 (bc_type v3 medium (22ms) + VAP v3 medium (22ms) + nod normal-ver2 (~20ms))。`MAAI_COMBINED=0` で従来の単一 `Maai(mode="bc_type")` になる。VAP の `p_now`/`p_future` は `signals` イベントに加えて、ターン終了保留 (endpoint hold) と BC の yield 抑制 (ヘルタが話す番なら相槌を控える) に使う。トレードオフとして CPU が約 3 倍 (combined 実測約 4.7 コア / RTF 0.75、bc 単体 OMP=2・MIMI=2 で約 1.5 コア / RTF 0.38) かかり 80ms 予算に余裕がないので、重い環境では `MAAI_COMBINED=0` に落とす。combined の 3 モデルは `device=cpu`、`frame_rate=12.5` (80ms/frame)、`context_len_sec=20`。必要な `vendor/maai_models/` のファイル:

- `vap_bc_type_v3_medium_jp.pt` (bc_type、`MAAI_LOCAL_MODEL` で上書き可)
- `vap_v3_medium_mc_jp.pt` (vap、`MAAI_VAP_MODEL` で上書き可)
- `vap-nod_mimi_state_dict_erica_12.5hz_20000msec.pt` (nod、`MAAI_NOD_MODEL` で上書き可)

3 ファイルのいずれかが無い場合は warning を出して単一 `Maai(mode="bc_type")` にフォールバックする。combined の初期化が例外で失敗した場合も warning を出して単一構成で起動を続ける。combined の 3 モデルは medium 固定なので、`MAAI_LOCAL_MODEL` / `MAAI_VAP_MODEL` で上書きする場合も medium チェックポイントを指定すること。ロードは 15 秒前後 (HF キャッシュ済み; 初回 DL 時はもう少し長い)、推論は 1 frame (80ms 音声) あたり実測 mean 67.9 / median 63.0 / max 172ms (CPU)。`MAAI_COMBINED=0` を指定すると単一構成になる (`MAAI_SIZE` / `MAAI_NEMOTRON_DIR` 等の単体設定はそのまま効く)。

単一モデル (既定) の既定は `size=medium` / `device=cpu`。PyTorch スレッドは `MAAI_TORCH_THREADS` (既定 2) で cap し (`OMP_NUM_THREADS`/`MKL_NUM_THREADS` も同値で setdefault、`torch.set_num_threads` / inter-op 1)、Mimi ONNX の intra-op は `MAAI_MIMI_THREADS` (既定 2)、Nemotron は `MAAI_NEMOTRON_THREADS` (既定 2) を使う。`vendor/maai_models/vap_bc_type_v3_medium_jp.pt` が存在すれば `local_model` として読み込む (オフライン可)。無い場合は maai が HF から自動 DL する。チェックポイントは `maai-kyoto/vap_bc_type_jp` の `vap_bc_type_v3_medium_jp.pt` を配置する。

`medium+` (Mimi + Nemotron) を使う場合は `MAAI_SIZE=medium+` を指定。Windows の symlink 問題回避のため Nemotron ONNX の実体を `vendor/maai_nemotron/` に置く。必須ファイルは `ring_nb8.onnx`, `ring_nb8.onnx.data`, `ring_state.pt`。`MAAI_NEMOTRON_DIR` で別ディレクトリを指定可能。

### 文脈 BC モデル

`vendor/modernbert_aizuchi/` に `sakasegawa/modernbert-ja-70m-aizuchi` (MIT) の `aizuchi.int8.onnx` (67MB), `tokenizer.json`, `labels.json` を置く。未取得なら:

```powershell
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('sakasegawa/modernbert-ja-70m-aizuchi', local_dir='vendor/modernbert_aizuchi', allow_patterns=['aizuchi.int8.onnx','tokenizer.json','labels.json'])"
```

3 ファイルが無い場合は warning を出して文脈 BC を無効化し、MaAI 音響クラスのまま動く (部分 STT スレッドも起動しない)。`BC_TEXT=0` でも無効化できる。`onnxruntime` と `tokenizers` は venv に導入済み (pyproject の dependencies に含む)。

### speech.cpp ワーカー (既定 TTS)

`speech` コマンド (v0.20.3, 実体は `%LOCALAPPDATA%\Programs\speech.cpp\current\speech.exe`) の worker で Irodori-TTS v5-Small-MF (`irodori-tts-v5-mf:q8_0`, Q8_0 1.65GB, 48kHz 出力) を常駐起動する。参照音声 `%LOCALAPPDATA%\speech.cpp\models\herta.wav` (27s, 44.1kHz stereo) を `--add-voice herta=...` で登録し、応答・BC クリップ共通でヘルタ声にクローンする (v5 は v4.1 と codec hash 同一なので既存 herta.wav がそのまま使える)。既定起動コマンド:

```
speech worker irodori-tts-v5-mf:q8_0 --add-voice herta=<herta.wav> --voice herta --device gpu --seed 42
```

- プロトコル: 起動時に `{"type":"ready",...}`、リクエスト `{"type":"synthesize","id":..,"text":..}`、応答 `chunk` (base64 int16le mono 48kHz) ×N → `end`。`progress` は無視、`error` / `cancelled` / `fatal` / EOF は例外 (次回 synth で再起動)。
- 常駐ワーカーは1リクエストずつ直列処理 (`SpeechCppTts._lock`)。stderr は破棄。

### speech.cpp STT ワーカー (既定 STT)

同じ `speech` コマンドの worker (protocol 4) で認識モデル `haas-ja-v1.5:q8_0` を常駐起動する。既定起動コマンド:

```
speech worker haas-ja-v1.5:q8_0 --no-warmup
```

- `STT_DEVICE` 指定時は `--device NAME` を付ける (未指定なら worker 既定 = auto/Vulkan GPU)。
- 認識リクエスト: `chunk` (base64 int16le mono 16kHz PCM) → `transcribe` (`sample_rate: 16000`) → `progress` → 終端 `end.text`。stdout の非 JSON 行はプロトコル異常として扱う。
- 1リクエストずつ直列実行 (`_SpeechCppSttWorker._lock`)。timeout (`SPEECH_ASR_TIMEOUT_SEC`, 既定 30s) は起動+最大2回試行の共有 deadline で、stdin write も deadline 内に収める (超過時は kill)。timeout 時は再試行せず faster-whisper にフォールバックする。
- 再起動リトライ (`_SttWorkerRetryable`): プロセス死亡、プロトコル異常 (非 JSON 行・id なし `fatal`)、`cancelled` → ワーカーを terminate/kill/wait で終了して1回再起動。それでも失敗なら faster-whisper にフォールバック。
- 即フォールバック: timeout、`end.stop` が `complete` 以外、`error` 応答 → 再起動せずそのまま faster-whisper へ。stderr は末尾を保持してエラー詳細に使う。
- 起動失敗 (spawn 失敗 / fatal ready / startup timeout) が `SPEECH_STT_STARTUP_FAIL_THRESHOLD` (既定 2) 回続くと `SPEECH_STT_STARTUP_COOLDOWN_SEC` (既定 30s) は speechcpp を試さず faster-whisper に直行する (成功で解除)。
- サーバ startup で `preload_stt()` を呼び、shutdown と atexit で `close()` する (`close()` はロック待ちに失敗しても terminate → kill → wait でプロセスを確実に回収する)。pytest 実行中と `AIZUCHI_STT_PRELOAD=0` では preload をスキップする。
- 実測 (u01.wav, 1.92s): 起動→ready 2.9s、warm 3回平均 0.027s/発話。

### Irodori-TTS (別 venv, fallback: `TTS_BACKEND=irodori`)

`vendor/Irodori-TTS` に clone 済み、専用 venv は `vendor/Irodori-TTS/.venv`。v5-Small はこの環境でモデル DL が完了しなかったため、キャッシュ済みの `Aratako/Irodori-TTS-v4-Small` にフォールバックしている (`vendor/Irodori-TTS-v4/` のコードを使用)。v4 は bf16、SilentCipher watermark は無効化 (未使用のためロードをスキップ)、`no_ref=True`、seed 固定。v4 実装の詳細は `scripts/tts_worker.py` を参照。`IRODORI_MODEL` でモデル repo を上書きできる。

### BC クリップ生成

```powershell
.venv\Scripts\python.exe scripts\make_bc_clips.py
```

`clips/C1.wav`〜`clips/C16.wav` が生成される (speech.cpp + ヘルタ声で生成済み、48kHz)。C9〜C16 は文脈 BC のクラス専用クリップ。

## 起動・停止

```powershell
# 通常起動 (既定 TTS_BACKEND=speechcpp, ヘルタ声)
.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8765

# バックグラウンド起動の例 (exe は .venv\Scripts\python.exe)
$p = Start-Process -FilePath ".venv\Scripts\python.exe" -ArgumentList "-m","uvicorn","server:app","--host","127.0.0.1","--port","8765" -WorkingDirectory (Get-Location) -PassThru -RedirectStandardOutput "logs/server.out.log" -RedirectStandardError "logs/server.err.log" -NoNewWindow
$p.Id | Out-File -Encoding ascii logs/server.pid

# 起動確認
Invoke-WebRequest http://127.0.0.1:8765/ | Select-Object StatusCode

# 停止 (ポート 8765 の待受プロセスと TTS worker を止める)
$pid8765 = (Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue).OwningProcess
if ($pid8765) { Stop-Process -Id $pid8765 -Force }
Get-CimInstance Win32_Process -Filter "name='python.exe'" | Where-Object { $_.CommandLine -match 'tts_worker.py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Get-Process speech -ErrorAction SilentlyContinue | Stop-Process -Force
```

`TTS_BACKEND=stub` でスタブ TTS (ビープ音) でも動く。ブラウザで `http://127.0.0.1:8765/` を開き「開始」を押す (マイク権限が必要)。

## 環境変数

| 変数 | 既定値 | 説明 |
|---|---|---|
| `AIZUCHI_LLM_MODEL` / `AZUCHI_LLM_MODEL` | `opencode-go/deepseek-v4.1-flash` | LiteLLM のモデル名 (通常 `max_tokens=512`、tool 有効時は `1024`=`AIZUCHI_LLM_TOOL_MAX_TOKENS`、空/長さ超過は1回再試行→失敗時はエラー（固定 fallback なし）) |
| `AIZUCHI_LLM_BASE_URL` / `LITELLM_BASE_URL` | `http://nas:4000/v1` | LiteLLM の base_url |
| `AIZUCHI_AUTH_JSON` | `~/.pi/agent/auth.json` | `litellm.key` を実行時に読む JSON パス |
| `AIZUCHI_CONTEXT_WINDOW` | `128000` | 履歴圧縮のトークン予算 (context window) |
| `AIZUCHI_COMPACT_RESERVE_TOKENS` | `16384` | 圧縮発火しきい値 = `AIZUCHI_CONTEXT_WINDOW - これ` |
| `AIZUCHI_COMPACT_KEEP_RECENT_TOKENS` | `20000` | 圧縮時に直近へ残すトークン数 |
| `AIZUCHI_COMPACT_TIMEOUT_SEC` | `60` | 要約 LLM 1回のタイムアウト秒。失敗時は元履歴で会話継続 |
| `WHISPER_MODEL` / `WHISPER_DEVICE` / `WHISPER_COMPUTE` | `large-v3` / `cuda` / `int8_float16` | STT 第一候補 |
| `WHISPER_BEAM_SIZE` | `1` | faster-whisper beam size (速度優先) |
| `WHISPER_NO_SPEECH_THRESHOLD` | `0.6` | これを超える `no_speech_prob` の segment を却下 |
| `WHISPER_LOGPROB_THRESHOLD` | `-1.0` | これ未満の `avg_logprob` の segment を却下 |
| `WHISPER_COMPRESSION_RATIO` | `2.4` | これを超える `compression_ratio` の segment を却下 |
| `VAD_THRESHOLD` | `aizuchi/audio.py` の既定値 | VAD 閾値 |
| `VAD_SILENCE_SEC` | `0.8` | 発話終了とみなす無音時間 |
| `ENDPOINT_HOLD_ENABLED` | `1` | `0` でターン終了保留 (endpoint hold) を無効化 |
| `ENDPOINT_HOLD_MAX_SEC` | `2.5` | 発話途中と判定したとき無音 `VAD_SILENCE_SEC` 超過後さらに待つ最大時間 (0 で無効) |
| `ENDPOINT_HOLD_COMPLETE_MAX` | `0.5` | 文脈 BC の `complete` がこれ未満なら発話途中として保留 (0..1) |
| `ENDPOINT_HOLD_VAP_MAX_AGE_SEC` | `1.0` | VAP による保留判定に使う最新 VAP の鮮度 (秒) |
| `ENDPOINT_HOLD_VAP_PFUTURE` | `0.35` | ユーザーが次も話す確率 `p_future[0]` がこれ以上なら保留 (0..1) |
| `ENDPOINT_HOLD_VAP_PNOW` | `0.5` | ユーザーが現在発話中の確率 `p_now[0]` がこれ以上なら保留 (0..1) |
| `BARGEIN_THRESHOLD` | `0.03` | barge-in 判定の RMS 閾値 |
| `BARGEIN_MIN_SPEECH_SEC` | `0.4` | barge-in とみなす連続音声の長さ |
| `BARGEIN_DEADTIME_SEC` | `0.4` | barge-in で flush した後、残留エコーが抜けるまで VAD/TurnDetector/BC/barge-in を止める時間 |
| `BC_COOLDOWN_SEC` | `0.7` | BC の最小間隔 |
| `BC_SPEECH_WINDOW_SEC` | `0.8` | 直近この秒数以内にユーザー発話 (RMS>threshold) がある時だけ BC を出す (句間ポーズを拾う窓) |
| `BC_MIN_SPEECH_SEC` | `1.0` | 発話開始 (VAD 音声開始) からこの秒数未満では BC を出さない (0 で無効) |
| `BC_SAME_CODE_COOLDOWN_SEC` | `2.0` | 直前と同じ BC コードの連発を抑制する間隔 (0 で無効) |
| `BC_TIMING_THRESHOLD` | `0.25` | `interpret_bc_type` の `timing_threshold` |
| `BC_VAP_MAX_AGE_SEC` | `1.0` | BC の VAP ゲートに使う最新 VAP の鮮度 (秒) |
| `BC_VAP_YIELD_SUPPRESS` | `0.5` | システムが次に話す確率 `p_future[1]` がこれ以上なら BC を抑制 (クールダウン非消費、0..1) |
| `BC_VAP_SPEAKING_MIN` | `0.2` | ユーザー発話中 (`p_now[0]`) の下限。未満かつ継続予測も低ければ終端扱いで抑制 (0..1) |
| `BC_TEXT` | `1` | `0` で文脈 BC (modernbert-ja-70m-aizuchi) と部分 STT スレッドを無効化 |
| `BC_TEXT_MODEL_DIR` | `vendor/modernbert_aizuchi` | 文脈 BC モデルディレクトリ (`aizuchi.int8.onnx` / `tokenizer.json` / `labels.json`) |
| `BC_TEXT_MIN_CONF` | `0.30` | 文脈 BC 判定の最低確信度 (未満は中立 C1「うん。」/ `bc_source=lowconf`) |
| `BC_TEXT_MIN_CHARS` | `4` | 部分テキストの正規化後文字数がこれ未満なら文脈モデルを呼ばず音響相当として扱う |
| `BC_TEXT_COMPLETE_MAX` | `0.95` | 文脈 BC の `complete` がこれ以上なら `text_complete` で抑制 (min_conf フォールバックより優先、音響フォールバックもしない) |
| `BC_TEXT_MID_COMPLETE` | `0.50` | 発話途中クラス (work/check/agree/correct/ack/think) を許可する `complete` 下限。未満は `text_mid_suppress` (0〜1 に clamp) |
| `PARTIAL_TEXT_EMIT_SEC` | `0.4` | 部分テキスト表示 (`partial_text` WS イベント) の更新間隔。空文字は即時クリア |
| `BC_TEXT_PARTIAL_INTERVAL_SEC` | `0.5` | 発話中の部分 STT 実行間隔 (秒) |
| `BC_TEXT_PARTIAL_WINDOW_SEC` | `3.0` | 部分 STT に渡す直近音声バッファの最大長 (秒) |
| `BC_TEXT_MAX_AGE_SEC` | `2.5` | 部分 STT 結果を有効とみなす鮮度 (秒、snapshot 時刻基準) |
| `BC_TEXT_PARTIAL_TIMEOUT_SEC` | `2.0` | 部分 STT 1回のタイムアウト。超えたらその回はスキップ (再起動・フォールバックなし) |
| `BC_TEXT_THREADS` | `2` | 文脈 BC ONNX の intra-op スレッド数 (inter=1 固定) |
| `MAAI_COMBINED` | `1` | `1` (既定) で bc_type+vap+nod の 3 モデル同時 (`MaaiMultiple`)、`0` で単一 bc_type |
| `MAAI_SIZE` | `medium` | MaAI サイズ (`medium+` も可、単一モデル時) |
| `MAAI_DEVICE` | `cpu` | MaAI デバイス |
| `MAAI_LOCAL_MODEL` | (medium は `vendor/maai_models/vap_bc_type_v3_medium_jp.pt` があれば自動) | ローカルチェックポイント (bc_type) |
| `MAAI_VAP_MODEL` | `vendor/maai_models/vap_v3_medium_mc_jp.pt` | VAP ローカルチェックポイント (combined 時) |
| `MAAI_NOD_MODEL` | `vendor/maai_models/vap-nod_mimi_state_dict_erica_12.5hz_20000msec.pt` | nod ローカルチェックポイント (combined 時) |
| `VAP_NOD_EVENT_INTERVAL_SEC` | `0.4` | `signals` (vap/nod) イベントの最小送信間隔 (秒) |
| `MAAI_NEMOTRON_DIR` | `vendor/maai_nemotron` | MaAI ONNX 実体ディレクトリ |
| `MAAI_MIMI_THREADS` | `2` | MaAI Mimi ONNX の intra-op スレッド数 (v3 サブ・共有エンコーダ共通。ONNX 既定の全コア × 複数セッションで飽和するため既定で上限を設ける) |
| `MAAI_MIMI_INTER_THREADS` | `1` | MaAI Mimi ONNX の inter-op スレッド数 |
| `MAAI_NEMOTRON_THREADS` | `2` | MaAI Nemotron ONNX の intra-op スレッド数 |
| `MAAI_ALLOW_SPINNING` / `MAAI_NEMOTRON_PRECISION` | 未設定 (maai 既定) | CPU 推論チューニング用 (任意) |
| `MAAI_TORCH_THREADS` | `2` | PyTorch の CPU スレッド数 cap (`OMP_NUM_THREADS`/`MKL_NUM_THREADS` を setdefault、`torch.set_num_threads`、inter-op 1) |
| `TTS_BACKEND` | `speechcpp`（別名 `irodori-v5`） | `irodori-v5` / `irodori-cpu` / `chibi-tts` / `irodori` / `stub`。`data/settings.json` の `tts_backend` が有効（既知 id かつ利用可能）ならこちらが優先 |
| `SPEECH_CPP_BIN` | `shutil.which("speech")` → `%LOCALAPPDATA%\Programs\speech.cpp\current\speech.exe` | speech.exe |
| `SPEECH_CPP_MODEL` | `irodori-tts-v5-mf:q8_0` | speech.cpp モデル名 (`irodori-tts-mf` = v4.1 F16 も可) |
| `SPEECH_CPP_DEVICE` | `gpu` | 実行デバイス |
| `SPEECH_CPP_SEED` | `42` | seed |
| `SPEECH_CPP_VOICE_NAME` | `herta` | ボイス名 |
| `SPEECH_CPP_VOICE_WAV` | `%LOCALAPPDATA%\speech.cpp\models\herta.wav` | クローン参照音声 |
| `IRODORI_PYTHON` | `vendor/Irodori-TTS/.venv/Scripts/python.exe` | ワーカー Python |
| `IRODORI_CODE_DIR` | `vendor/Irodori-TTS-v4` (無ければ `vendor/Irodori-TTS`) | ワーカーが import するコード |
| `IRODORI_MODEL` | `Aratako/Irodori-TTS-v4-Small` (v4 時) | モデル repo |
| `IRODORI_VOICE_CAPTION` / `IRODORI_STYLE_CAPTION` / `IRODORI_SEED` | 明るい女性の声 / 空 / `42` | 話者・スタイル・seed |
| `IRODORI_DEVICE` / `IRODORI_MODEL_PRECISION` / `IRODORI_CODEC_DEVICE` / `IRODORI_CODEC_PRECISION` | `cuda` / `bf16` / `cuda` / `bf16` (v4) | Irodori 実行設定 |
| `TTS_TIMEOUT_SEC` | `600` | TTS 1回の待ち時間上限 |
| `AIZUCHI_NOUS_JSON` | `~/.pi/agent/nous.json` | Nous 設定 JSON (`nous.url` / `nous.persona` / `nous.apiKey`)。鍵はログ・コードに出さない |
| `AIZUCHI_NOUS_ENABLED` | `1` | `0` で Nous を無効化 (fallback prompt / recall 空) |
| `AIZUCHI_NOUS_URL` | nous.json の `url` | Nous URL 上書き |
| `AIZUCHI_NOUS_PERSONA` | nous.json の `persona` | Nous persona 上書き |
| `AIZUCHI_NOUS_TIMEOUT` | config 2.0s / search 2.5s | Nous HTTP タイムアウト秒の上書き |
| `AIZUCHI_RECALL_TOP_K` | `5` | 記憶検索 (記憶+wiki RRF 統合後) の採用件数。1..20 に clamp、不正値は警告して 5 |
| `STT_BACKEND` | `speechcpp` | STT バックエンド (`speechcpp` 常駐ワーカー / `faster-whisper`)。speechcpp 失敗時は faster-whisper にフォールバック |
| `STT_MODEL` | `haas-ja-v1.5:q8_0` | `speechcpp` ワーカーのモデル (0.68GB 日本語専用) |
| `STT_DEVICE` | 未設定 | `speechcpp` ワーカーで `--device NAME` を渡す (未設定なら worker 既定) |
| `STT_THREADS` | `2` | `speechcpp` の `--threads`。未指定だと perf core 全開で 1 回 5 CPU-s 食い MaAI を飢えさせるため既定 2 (`0` で無指定) |
| `SPEECH_ASR_TIMEOUT_SEC` | `30` | speechcpp STT の起動+試行全体のタイムアウト秒 |
| `SPEECH_STT_STARTUP_FAIL_THRESHOLD` | `2` | 起動失敗が続いたら speechcpp を一時スキップする回数 |
| `SPEECH_STT_STARTUP_COOLDOWN_SEC` | `30` | speechcpp 起動失敗後に faster-whisper 直行する秒数 |
| `AIZUCHI_STT_PRELOAD` | `1` | `0` でサーバ startup 時の STT ワーカー preload を無効化 |
| `AIZUCHI_MAAI_PRELOAD` | `1` | `0` でサーバ startup 時の共有 MaAI BC エンジン preload を無効化 |
| `AIZUCHI_TTS_PRELOAD` | `1` | `0` でサーバ startup 時の TTS ワーカー preload を無効化 |
| `AIZUCHI_ACTING_PRELOAD` | `1` | `0` でサーバ startup 時の演技タグワーカー warmup を無効化 |
| `AVATAR_DIR` | `vendor/avatar` | アバター配信ルート (`/api/chat/{persona}/avatar/manifest`, `/api/chat/{persona}/avatar/files/{path}`) が読むルートディレクトリ |

サーバ startup 時は STT に加え、共有 MaAI BC エンジンと TTS ワーカーがバックグラウンドで先読みされる (uvicorn は即座に listen し、初回セッションのロード待ちを避ける)。BC エンジンはプロセス全体で 1 個をセッション間で `reset()` して使い回す。

API キーは `auth.json` から実行時に読み、コード・ログ・README には書かない。

## STT 切り替え / 比較

`STT_BACKEND=speechcpp` (既定) は speech.cpp の常駐 worker (protocol 4) で `haas-ja-v1.5:q8_0` を扱う。起動時に ready まで待ち、以降は chunk → transcribe → end の JSONL 往復で発話を認識する (モデルロードは初回のみ)。

- `STT_BACKEND`: `speechcpp` (既定) / `faster-whisper`
- `STT_MODEL`: speechcpp ワーカーのモデル名 (既定 `haas-ja-v1.5:q8_0`)
- `STT_DEVICE`: 指定時のみ `speech worker --device NAME` を渡す (未指定なら worker 既定)
- `SPEECH_ASR_TIMEOUT_SEC`: 起動+試行全体の共有タイムアウト (既定 30 秒; 0 以下/NaN は既定に丸め)

フォールバック: プロセス死亡・プロトコル異常・`cancelled` は terminate/kill/wait → 1回再起動リトライ → それでも失敗なら faster-whisper。timeout は再試行せず即 faster-whisper。`end.stop != complete`・`error` 応答も再起動せず即 faster-whisper。起動失敗 (spawn 失敗 / fatal ready / startup timeout) が続く場合は circuit breaker で一定秒 speechcpp をスキップする。`scripts/stt_battle.py` の比較計測は従来どおり CLI バッチ方式のまま。

評価セット生成とバトル:

```powershell
.venv\Scripts\python.exe scripts\make_stt_eval.py          # data/stt_eval/u01..u24.wav + refs.json (herta 声 TTS, --force で再生成)
.venv\Scripts\python.exe scripts\stt_battle.py           # CER + レイテンシ比較 -> logs/stt_battle_<unixtime>.json / logs/stt_battle_report.md
.venv\Scripts\python.exe scripts\stt_battle.py --models haas-ja-v1.5:q8_0,qwen3-asr-0.6b:q8_0
```

未 fetch の speech.cpp モデルはスキップされる (`speech pull` は自動実行しない)。


## 状態遷移と制御

`idle → listening → thinking → speaking → listening` (停止で `idle`)。

- 受信 (`_recv_loop` / WS)・解析 (`_analysis_loop` = VAD + MaAI)・ターン生成 (`_turn_loop` = STT→LLM→TTS) は並行に動く。
- `thinking`/`speaking` 中はマイク音声を VAD/MaAI に渡さない (同じ長さのゼロを投入。BC 抑制も兼ねる)。応答再生後、クライアントの `playback_done` で `listening` に戻る。
- 割り込み会話 (barge-in): `speaking` 中のみ mic フレームを ring buffer に保持する (`thinking` 中は TTS が鳴っていないため割り込まない)。RMS > `BARGEIN_THRESHOLD` の連続音声が `BARGEIN_MIN_SPEECH_SEC` 以上に達したら、`_gen` を進めて旧ターンを無効化し、`flush` → `state:listening` を emit する。拾った発話フレームは ring buffer から VAD に push し直し、そのまま新しい user turn として処理する。クライアントは `flush` 受信で再生中の音声とキューを破棄し (`playback_done` は送らない)、ログに「（割り込み）」を出す。
- エコーキャンセル: クライアントは再生開始時に `playback_start` (`url`, `kind`) を送り、サーバは WAV (`/clips/<name>` / `/audio/<name>`) を 16kHz mono float32 で参照として `EchoCanceller` に渡す。解析ループはマイクフレームを常に `EchoCanceller.process` に通した後の音声を VAD / TurnDetector / BC engine / barge-in 判定に使う。参照が無い・終了後はバイパス。barge-in 発火で `stop_reference()` して `BARGEIN_DEADTIME_SEC` のデッドタイムに入り、その間のフレームは VAD/TurnDetector/BC/barge-in に入れない (BC engine にはゼロを feed)。
- LLM 応答は LiteLLM の SSE (`stream: true`) を文単位で処理し、最初の文が届いた時点で `assistant_text` → `state:speaking` → TTS → `say` を出す。文分割は既存 `split_sentences` と同じ `。！？!?\n` を区切りとし、yield した文の連結は `_limit_llm_text` と等価 (文間の空白・改行は落とす)、最大 3 文でストリームを閉じる。中断チェックは文境界のみ (次の SSE delta 待ちの間は barge-in 後も次ターンを取り出せず read timeout 60s まで待ちうる)。`reasoning_content` は発話に使わない。ストリームで content が 1 文字も得られず 2 回失敗したら `LLMGenerationError` を送出し、WS `{"type":"error","message":"応答の生成に失敗した"}` を emit する（非ストリーム経路へのフォールバックはしない）。`assistant_text` は文単位で複数回 emit され、2 文目以降は `append: true` が付く (クライアントは直前の AI 行に連結)。
- サーバ→クライアント JSON イベント: `state`, `bc`, `signals`, `user_text`, `partial_text`, `assistant_text`, `say`, `flush`, `error`。`partial_text` は部分 STT の途中結果 (空文字はクリア、WS に送る同じ内容を会話ログ JSONL にも保存する)。通常の発話終了では空を送らず `user_text` 受信で途中行を確定バブルに昇格し、STT dropped・無音/雑音のターン終了・barge-in・stop/flush・state リセット・close では空文字でクリアする。`signals` は combined モード時のみ、`listening` かつ active の間 `VAP_NOD_EVENT_INTERVAL_SEC` 間隔で最新フレームの vap (`p_now`/`p_future`/`vad` 各2話者) と nod (`p_bc`/`p_nod_short`/`p_nod_long`/`p_nod_long_p`) を載せる。最新 vap は emit 間隔と無関係にセッションへ保存され、endpoint hold と BC の VAP ゲートに使う。
- BC は `listening` かつ直近 `BC_SPEECH_WINDOW_SEC` (既定 0.8s) 以内にユーザー発話 (RMS>threshold) があり、前回 BC から `BC_COOLDOWN_SEC` (既定 0.7s) 以上経過している時のみ `bc` イベントを送る。VAP が新鮮 (`BC_VAP_MAX_AGE_SEC` 以内) なとき、`p_future[1]` (ヘルタが次に話す確率) が `BC_VAP_YIELD_SUPPRESS` 以上ならターンを譲ろうとしているので抑制し (クールダウン非消費)、`p_now[0]` が `BC_VAP_SPEAKING_MIN` 未満かつ `p_future[0]` も低ければ終端扱いで抑制する。VAP がある場合は `bc` イベントに `vap_p_now_user` / `vap_p_future_user` / `vap_p_future_assistant` を付ける (VAP なしならキーなし)。イベントは `code`, `name`, `role`, `clip` (事前生成 WAV のパス), `p_bc`, `latency_ms`, `bc_source` (`text`/`acoustic`/`lowconf`; 抑制判定は `acoustic_suppress`/`text_mid_suppress`/`text_complete`/`text_suppress`), `speech_elapsed_sec`, `acoustic_code`/`acoustic_name`/`acoustic_role`/`acoustic_p_bc` を含み、文脈モデルが判定に使われた場合は `partial_text` も付く。発話開始から `BC_MIN_SPEECH_SEC` (既定 1.0s) 未満は発火せず、直前と同一コードは `BC_SAME_CODE_COOLDOWN_SEC` (既定 2.0s) 連発を抑制する。BC 候補が抑制されたときは `bc_skip` イベント (`reason`: `text_complete`/`text_mid_suppress`/`text_suppress`/`acoustic_suppress`/`vap_yield`/`vap_speaking_min`/`cooldown`/`min_speech`/`speech_window`/`same_code`/`clip_missing`/`state_changed` 等、付随する `code`/`class`/`prob`/`complete`/`partial_text`/`p_*`) を会話ログ JSONL に記録する (WS には送らない)。文脈モデルが判定に使われた場合は `text_class`, `text_prob`, `text_complete` も付く。text 差し替え時は `name`/`role`/`p_bc` も差し替え後のクリップに揃え (`name`=`role`=text クラス名、`p_bc`=その確率)、非 text (acoustic / lowconf) では `name`/`role`/`p_bc` は従来通り MaAI 音響のもの。元の MaAI 音響値は常に `acoustic_code`/`acoustic_name`/`acoustic_role`/`acoustic_p_bc` に付く。サーバは音声を合成せずパスだけを送る。
- Nous 連携: system メッセージ = `persona_prompt()` (プロセス内で TTL 600s キャッシュ、期限切れで再取得。失敗時はローカル fallback を TTL 内キャッシュし次回再取得) + 音声スタイル指示 + delegate 指示。ユーザーターンごとに `recall(user_text)` を 1 回呼び、結果があれば LLM に渡す最後の user メッセージ末尾に【回想（Nous）】ブロックとしてタスク状況ブロックと同じ場所に添付する (system には入れず、`history` にも保存しない)。失敗・タイムアウトは握りつぶして通常応答を続ける。`recall` は記憶と wiki を統合した上位 `AIZUCHI_RECALL_TOP_K` (既定 5) 件を `- [memory YYYY-MM-DD] ...` / `- [wiki YYYY-MM-DD] ...` 形式 (記憶は本文先頭240字、wiki は title/slug/excerpt 先頭200字、総長 ~1500字) で整形する。既定はハイブリッド検索 (`mode=hybrid`)、時間範囲は `date_from`/`date_to` で指定 (date_range は Nous 側バグのため送らず、クライアント側で created_at/updated を JST 比較。wiki は一覧 `GET /api/wiki/{persona}` の updated を UTC→JST 変換、updated 欠落や一覧取得失敗時は wiki を落とす)。旧サーバ/fake が `results` を返さず `injection` のみ返す場合はそのまま互換利用する。
- 解析スレッドはキュー待ちで寝ずに非ブロッキング poll (hot 時 5ms / 待機時 10ms) で MaAI 結果を拾う (Windows のブロッキング timeout による ~15ms 遅延を回避)。`engine` 無し/待機中も必ず sleep し、例外は info 単位・ループ単位でログして継続する。
- 会話履歴の自動圧縮: ユーザーターン・レポートターンの応答生成前に `aizuchi.compact.maybe_compact` を1回だけ呼び、推定トークン数が `AIZUCHI_CONTEXT_WINDOW - AIZUCHI_COMPACT_RESERVE_TOKENS` を超えていれば古い履歴を要約 (`AIZUCHI_COMPACT_TIMEOUT_SEC` 以内、LiteLLM、DSML フィルタ適用) に置換する。要約は履歴先頭の user メッセージ (`【これまでの会話の要約】
` 接頭辞)、直近 `AIZUCHI_COMPACT_KEEP_RECENT_TOKENS` 分はそのまま残す。差し替えは `_state_lock` 下で `_gen` を確認し、失敗時は元履歴のまま通常会話を続ける (ログのみ)。履歴は件数上限で切り捨てない。LLM には `compact_context` ツール (`instructions` 任意、最大500字) を提供し、呼ばれたら応答・履歴追記後にその時点の履歴を `force=True` で要約し直す（自動圧縮は今回の発話を追記する前のスナップショット、手動圧縮は今回の user/assistant 発話も `self.history` 追記後に要約対象に含む）。手動圧縮の `force=True` は履歴が既定 keep 以下なら keep 予算を自動的に半分程度へ縮めて古い範囲を要約対象にし、要約する古い範囲が無い場合はエラーにせず `context_compacted` (`compacted:false`) を情報イベントとして出す（要約 LLM 失敗だけ `error`）。1応答に複数の `compact_context` が含まれても実行は先頭1件のみ。圧縮成功時は要約本文を音声で読み上げず、WS に `{"type":"context_compacted","auto":bool,"compacted":bool,"tokens_before":int,"tokens_after":int,"removed_messages":int,"summary_length":int}` を emit し、JSONL に `{"type":"compact","auto":bool,"tokens_before":...,"tokens_after":...,"removed_messages":...,"instructions":str|null,"error":null|str}` を記録する (要約本文・生の会話本文はログに出さない)。
- テキストチャット: クライアントは `{"type":"text_input","text":"..."}` (文字列・trim 後空/4000字超は無視) で送信する。ページ読込で WS に自動接続 (`sync` で会話ログ同期) され、テキスト単独 (マイク権限なし) でも使える。複数ブラウザが同じ Session に同時接続でき、どのブラウザからでも `text_input` を送れ、ログ・状態・音声イベントは全クライアントへ配信される。サーバは `_gen` を進め state を `thinking` にした上で既存ターン経路 (STT をスキップし text をそのまま user_text に) を流す (turn_id 採番あり、LLM/TTS/say/history は発話経路と共通)。`speaking` 中の `text_input` は通常 `flush`、`listening` 中の `text_input` は `{"type":"flush","silent":true}` (ログに「（割り込み）」を出さず再生だけ止める) を送る。`playback_done` は `say` に載る `gen` を返し、`gen` 不一致または `state != "speaking"` は無視 (`gen` なしは後方互換で受理)。音声入力は `start` で `capturing=True`/`stop` で `False` になり、サーバは `capturing` 中のみ mic フレームを受理する (テキスト単独モードでは音声経路を動かさない)。既存の barge-in / 委譲レポート / 圧縮の挙動は不変。会話履歴 (`history`) と表示ログ (`log`, 最大 300 件) は `data/conversation.json` にアトミック保存され、Session 開始時に読み込んで再開する (`_conv_store()` は pytest 実行中 `None` を返し既存テストを隔離する)。表示ログは単調増加の `seq` を持ち、`user_text`/`assistant_text`/`bc`/`error` に `seq` (assistant の追記チャンクは `offset`) を付けて配信する。`sync` のスナップショットとライブイベントはクライアント側で `seq`/`offset` により重複排除・追記欠落検出する。BC のインライン表示チップ (`parts`) はクライアント側の表示状態でありスナップショットからは再構成しない (BC 自体は独立した `bc` ログ行として保存・復元される)。クライアントの `flush` による「（割り込み）」行はライブ表示のみの UI 表示で、`conversation.json` / 会話ログには保存しない。
- `start`/`stop` は世代カウンタ `_gen` を進め、旧世代のターンは STT/LLM/TTS の各チェックポイントと `speaking` 遷移・`say` emit・history 更新を同じロック下で拒否される。一方サブエージェントのタスク (進捗 `agent_log` / 完了レポート) はターン世代ではなく WS セッションの生存に紐づき、barge-in・stop/start では破棄しない (WS 切断・evict・`close()` でのみ破棄)。`stop` 中や非 `listening` 時に届いたレポート、および生成中でまだ emit を始めていないレポートは `report_q` に戻して待ち、`emit` 開始後の barge-in は途中終了して再キューしない。
- ターン終了保留 (endpoint hold): 無音が `VAD_SILENCE_SEC` に達した時点で部分テキストの文末が接続表現 (けど/ので/から/くて/… 等) か、鮮度 `ENDPOINT_HOLD_VAP_MAX_AGE_SEC` 以内の VAP で `p_future[0]` が `ENDPOINT_HOLD_VAP_PFUTURE` 以上 (または `p_now[0]` が `ENDPOINT_HOLD_VAP_PNOW` 以上) か、文脈 BC の `complete` が `ENDPOINT_HOLD_COMPLETE_MAX` 未満なら、ターンを確定せず最大 `ENDPOINT_HOLD_MAX_SEC` まで無音を蓄積する (保留中に発話が再開すれば同一発話として継続、保留上限で確定)。判定の優先順は suffix → vap → complete。判定は保留候補ごとに1回だけ行い、`endpoint_hold` イベント (`reason`: `suffix`/`vap`/`complete`、`complete`/`p_future`/`p_now`、部分テキストは含めない) をログに残す。保留中も BC ゲートの音声アンカーは保留フレームで更新する (`t_speech_end` は最後の発話フレームのまま)。保留で確定したターンの timings には `hold_ms` (保留開始〜確定) を追加し、`vad_silence_ms` は保留待ちを含む。モデル未ロード時は `complete` 判定をスキップし、保留判定内でモデルをロードしない。
- 文脈 BC: 部分テキストは `normalize_text` 後の文字数が `BC_TEXT_MIN_CHARS` (既定 4) 未満なら使わない (`うーん` 等の短い相槌で文脈モデルを走らせない)。`listening` 中、直近 0.8s 以内に音声がある間だけ AEC 済みフレームを `PartialAudioBuffer` に貯め、別スレッドが `BC_TEXT_PARTIAL_INTERVAL_SEC` ごとにバッファ revision が進んだ時だけ `transcribe_partial` (speechcpp ワーカーの非ブロッキング軽量経路、リトライ・再起動・faster-whisper フォールバックなし、最大 `BC_TEXT_PARTIAL_TIMEOUT_SEC`) で部分文字起こしする。BC emit 直前に `TextBcModel.classify(partial_text, prev=直前のassistant発話)` → `resolve_text_bc` でクラスをクラス専用クリップ (C9..C16 等) に差し替え、差し替え後のクリップ実在も確認する。`complete >= BC_TEXT_COMPLETE_MAX` は `text_complete` として先に抑制し (低確信でも音響フォールバックしない)、`none` 高確信と併せて emit せずクールダウンも消費しない。部分テキストは発話ごとの世代 `_partial_epoch` で管理し、発話確定・barge-in・非 listening・start/stop 遷移でも世代を進めてクリアする (transcribe 中に clear された古い結果は破棄、鮮度は snapshot 時刻基準)。モデルは `Session.run()` でバックグラウンド先読みし、解析ループをブロックしない。発話確定・barge-in・非 listening・鮮度切れ・モデル不在/例外・部分テキストの不在は音響フォールバック。低確信 (`prob < BC_TEXT_MIN_CONF`) は音響クラスへ戻さず中立 C1「うん。」(`bc_source=lowconf`) にする。部分テキスト無し・モデル不在/例外・未知クラス等の音響フォールバックは C1/C2/C3/C5/C6/C8 のみ許可し、それ以外のコードは `acoustic_suppress` で emit しない (クールダウンも消費しない)。発話途中クラス (work/check/agree/correct/ack/think) は `complete >= BC_TEXT_MID_COMPLETE` でない限り `text_mid_suppress` で抑制し、既にテキスト差し替え済みでも部分テキストが短くなれば未差し替え扱いに戻す。`partial_text` は `PARTIAL_TEXT_EMIT_SEC` 間隔で WS に流し、画面ではユーザー行を点線の途中表示にし、BC チップで発火したあいづちを表示する。部分 STT スレッドは `BC_TEXT=0`・モデル不在・speechcpp 以外・pytest 中 (`PYTEST_CURRENT_TEST`) は起動せず、バッファ push も行わない。env 値が不正 (非数値/NaN/inf/範囲外) のときは既定値に丸める。
- BC は `C1..C16` の範囲外やクリップ未存在なら emit しない。`/ws` は Origin が `http://127.0.0.1:8765` / `http://localhost:8765` (ポート込み) 以外なら拒否 (Origin 無しは許可、HTTP は `X-Content-Type-Options: nosniff`)。同時接続した複数クライアントは同じ Session を共有し、`emit` は全クライアントへブロードキャストする。`{"type":"sync"}` には要求元クライアントだけに `{"type":"conversation","log":[...],"state":"..."}` スナップショットを返す。音声入力 (`start`) は最後に `start` を送ったクライアントがマイク所有者 (`_mic_owner`) になり、以前の所有者へは `{"type":"capture_revoked"}` を単独送信する (ログ・永続化なし)。非所有者の `stop` は無視し、所有者が切断すると `detach` が録音を止めて残りクライアントへ `state:idle` を配信する。最後のクライアントが切断すると会話を保存してから Session を閉じ、新規接続は `done` 待ちで旧セッションの後片付け (close / engine.close) の完了を待つ。
- TTS の `_tts_lock` はインスタンス生成のみを保護し、合成の直列化は各バックエンド (`SpeechCppTts` / `IrodoriTts`) の `_lock` が行う。WS の `close()` はスレッド join を `asyncio.to_thread` で行い event loop を止めない。

## 会話ログ

`data/sessions/<session_id>.jsonl` に全 WS イベントを1行1 JSON で追記する (gitignore 済み)。中身は `user_text` (`no_speech_prob` / `avg_logprob` 付き) / `stt_dropped` (`reason` / `text` / `no_speech_prob` / `avg_logprob`) / `assistant_text` (文単位で複数回、2 文目以降は `append: true`) / `say (timings)` / `bc` / `state` / `flush` / `error` / `compact` (`auto`, `tokens_before`, `tokens_after`, `removed_messages`, `instructions`, `error`)。`context_compacted` は WS のみ (`emit(..., log=False)`) で JSONL には `compact` を残す。`stt_dropped` は Whisper の `no_speech_prob` / `avg_logprob` / `compression_ratio` 閾値超過や既知の幻聴フレーズ (ご視聴ありがとうございました、チャンネル登録等) を却下したときに出る (`reason` は `no_speech` / `logprob` / `compression_ratio` / `hallucination`)。

- 共通フィールド: `ts`, `t_ms`, `session_id`, `turn_id`, `type`。ts は ISO 8601 ローカル時刻、t_ms は接続からの単調増加 ms、session_id は接続ごとに一意な `voice-YYYYmmdd-HHMMSS-xxxx`。各イベントの元フィールド (`text`, `url`, `p_bc`, `latency_ms`, `_t_arrival` 等) もそのまま残す。
- `turn_id` はユーザー発話ターンの開始 (listening で発話を検出し `thinking` に遷移する時点、または `text_input` 受信で `thinking` に遷移する時点) でインクリメント。初回ターン前の `bc` / `state` は `null`、ターン中の `bc` はその時点の `turn_id`。
- 書き込みは best-effort (失敗しても会話は継続し、warning は1回だけ出す)。

## レイテンシ計測 (目標と実測)

**目標 (a): フレーム到着〜bc イベント送信 (サーバ内) < 50ms。目標 (b): 発話終了〜最初の音声は各区間の実測値を報告 (全体 50ms には収まらない)。** 以下は `scripts/smoke_ws.py` の `latency_ms` / `turn_timings` 実測値 (`logs/smoke_result*.json`)。

### (a) あいづち BC サーバ内レイテンシ

- 既定 `MAAI_SIZE=medium` (Mimi のみ、CPU): **warm 15〜31ms / cold 31〜32ms** (n=2)。目標 <50ms を満たす。MaAI 推論は 15〜32ms、解析スレッド先読み + 即時送信。
- 参考 `MAAI_SIZE=medium+` (Mimi + Nemotron、CPU): 2 イベントで 47〜78ms (median 62〜63ms)。ONNX スレッド調整 (`MAAI_ALLOW_SPINNING=1` 等) でも ~53〜56ms が下限で、安定して 50ms 未満には入らなかったため既定を medium にした。
- トレードオフ: medium は medium+ より BC 予測がやや変わる (smoke では C2, p_bc 0.717/0.732 で発火、発火タイミングもやや後ろ)。精度優先なら `MAAI_SIZE=medium+` を選べる。

### (b) 発話終了〜最初の音声 (ターン全体)

| 区間 | warm 2回目 (`logs/smoke_result.json`) | 初回 (worker cold, speech.cpp) |
|---|---:|---:|
| VAD 無音待ち | 797 ms | 828 ms |
| STT (旧 Whisper large-v3 時) | 578 ms | 11766 ms (初回ロード) |
| STT (既定 speech.cpp worker haas-ja-v1.5:q8_0) | 26 ms (u01 実測) | 起動→ready 2.5 s (startup preload 済みなら warm) |
| LLM (`opencode-go/deepseek-v4.1-flash-fast`, 当時) | 844 ms | 1300 ms |
| TTS (speech.cpp Irodori-TTS v4.1-Small-MF) | 94 ms | 1672 ms (ワーカー起動+モデルロード) |
| 発話終了→say イベント (`total_ms`) | 1703 ms | 14735 ms |
| 発話終了→最初の音声 (`first_audio_ms`) | 2500 ms | 15563 ms |

上表の total_ms / first_audio_ms は Whisper large-v3 時代の smoke 実測 (既定 STT を speech.cpp worker に変更後の合計は未再計測)。旧 Irodori Python v4 の実測 (warm TTS 2437 ms / 初回 25203 ms) は `logs/smoke_result_cold_rework.json` に保存。

- 短縮済み: speech.cpp ワーカー常駐で TTS warm 94ms (旧 Irodori Python 2437ms)、Whisper `beam_size=1` / `condition_on_previous_text=False`, 応答プロンプト 1〜2 文, BC は medium で 15〜31ms。
- 既定 LLM は `opencode-go/deepseek-v4.1-flash` (2026-12-30 変更; 課金節約のため従来の `flash-fast` から切替)。以前は `opencode-go/claude-haiku-5-5` (推論トークンで `gemini-4-argon` が `finish_reason=length` / 空 content になった問題の回避策)。通常 `max_tokens=512`、tool 有効時は `max_tokens=1024` (`AIZUCHI_LLM_TOOL_MAX_TOKENS` で上書き可)。空/長さ超過時は 1 回だけ再試行し、それでも空なら `LLMGenerationError` を送出する (ログには status と理由のみ、キーは出さない。固定 fallback 文は返さない)。
- 応答は SSE ストリーミングで文単位に TTS→`say` される (初文到着で発話開始、最大 3 文、`reasoning_content` は無視)。ストリームが空/失敗なら 2 回試行後に `LLMGenerationError` を送出し、WS error を emit する（非ストリーム経路へのフォールバックはしない）。
- content に漏れた DeepSeek の DSML ツールコール表現（`<｜DSML｜ ...>`、全角/半角バー両対応）や旧 `<｜tool▁...｜>` 特殊トークンは、ストリーム（delta 境界を跨いでも状態保持）・follow-up・非ストリーム共通で文分割前に除去する。DSML 内の `invoke`/`parameter` は tool call（id `dsml_N`、`string="false"` は JSON 値化）として best-effort 復元して既存のツール処理に乗せ、パース不能なブロックは件数と名前だけ警告して捨てる。マークアップのみで復元も実テキストも無い応答は空応答扱い（再試行→`LLMGenerationError`）。
- TTS は speech.cpp 常駐で warm 約 0.1 秒、初回はワーカー起動+モデルロード込みで約 1.7 秒。**ターン全体を 50ms に収めることは現実的でない**ため、上記の区間実測を報告する。

## VRAM (speech.cpp ワーカー)

`nvidia-smi --query-gpu=memory.used --format=csv,noheader` 実測:

- サーバー起動前: **1474 MiB**
- サーバー + Whisper large-v3 + speech.cpp ワーカー (ヘルタ声) 稼働中: **5781 MiB** (旧構成の smoke / browser check 後。既定 STT の speech.cpp haas-ja-v1.5:q8_0 は 0.68GB で Whisper large-v3 より軽い)
- サーバー・ワーカー停止後: **1520 MiB**

旧 Irodori Python ワーカー常駐 (モデルロード後 5065 MiB / 合成後 5193 MiB、起動前 1433 MiB) から置き換え。BC クリップ `clips/C1.wav`〜`C8.wav` は speech.cpp + ヘルタ声で再生成済み (48kHz、C1 1.04s / C2 1.16s / C3 1.28s / C4 0.88s / C5 1.56s / C6 1.56s / C7 1.08s / C8 0.96s)。

旧 Irodori Python fallback (`TTS_BACKEND=irodori`) の確認手順:

```powershell
'{"id":"test","text":"こんにちは、いっしょに話そうね。"}' | vendor\Irodori-TTS\.venv\Scripts\python.exe scripts\tts_worker.py
```

## 設定 API と UI 通知

- `GET /api/settings` は `{"assistant_name": "...", "acting_tags": true, "acting_available": true}`（未保存の名前は既定「ヘルタ」、`acting_tags` 既定 true、`acting_available` は `.venv-acting/Scripts/python.exe` と `scripts/acting_worker.py` の存在）を返す。`POST /api/settings` は部分更新で、`assistant_name`（str・1〜30文字・制御文字禁止・trim）と `acting_tags`（bool 必須）のどちらか/両方を受け付け、`data/settings.json` へアトミック保存して GET と同じフル payload を返す（空/不正・どちらも無しは 400）。
- UI は設定パネル（歯車）でアシスタント名を編集でき、assistant 行ラベル・ログ復元ラベル・タブ title に反映する。エラーと接続/マイク障害はトースト（右上固定・5秒自動消滅・複数可・role=status/aria-live・音声なし）で表示し、成功トーストは中立色、エラーは赤の別スタイル。LLM/ストリーム失敗時は assistant_text/say を出さず WS `{"type":"error","message":"応答の生成に失敗した"}` を emit し、JSONL に `kind:"error"` を記録する。

## 演技タグ（音響監督 / irodori-acting）

- 対象バックエンドは irodori 系（`irodori-v5` / `irodori-cpu` / `irodori`）のみ。`chibi-tts` / `stub` や `acting_tags` OFF では素の文で合成する。
- 合成前にだけ演技タグを付与し、WS の `assistant_text` / `say.text`・履歴・ログには素の文を出す。ターン内の各文は直前の文を `context` に使い、最初の文はユーザー発話を `context` にする（report 発話は context 空）。
- 失敗（python 不在・プロセス死亡・タイムアウト・error 応答・例外）時は None 扱いで素の文にフォールバックし、ワーカーは次回再起動する。例外は外へ出さない。
- ワーカー: `scripts/acting_worker.py` を専用 venv `.venv-acting` の Python で常駐起動。stdout は JSONL プロトコル専用、ログは stderr。
  - stdin: `{"id": "<str>", "text": "<str>", "context": "<str|null>"}`（1行1リクエスト、context が空/None なら `predict(text)` のみ）
  - stdout: 起動完了で `{"ready": true}`、応答は `{"id": ..., "tagged": "<str>"}` または `{"id": ..., "error": "<str>"}`。predict の例外は error 応答にして継続、stdin EOF で終了。
- サーバ startup 時は演技タグワーカーをバックグラウンドで warmup する（モデルロードのみ、tag は送らない）。pytest 実行中、`acting_available()` が False、`acting_tags` OFF、irodori 系以外のバックエンド選択中、`AIZUCHI_ACTING_PRELOAD=0` ではスキップする。
- 環境変数: `ACTING_TAGGER_PYTHON`（既定 `ROOT/.venv-acting/Scripts/python.exe`）、`ACTING_TIMEOUT_SEC`（既定 15 秒、1リクエスト応答待ちの上限）、`ACTING_READY_TIMEOUT_SEC`（既定 60 秒、起動・モデルロードの ready 待ち上限）。`ACTING_RETRY_COOLDOWN_SEC`（既定 30 秒、失敗後の再試行を抑止するクールダウン）。

```powershell
'{"id":"1","text":"本当に？","context":""}' | .venv-acting\Scripts\python.exe scripts\acting_worker.py
```

## TTS / 音声モデル切替 API

設定パネル（⚙）を開くと `GET /api/tts/backends` と `GET /api/voices` を読み込む。`tts_backend` は `data/settings.json` に保存され、未設定・利用不可のときは環境変数 `TTS_BACKEND`（既定 `irodori-v5`）にフォールバックする。

- `GET /api/tts/backends` → `{"active": id, "backends": [{id, label, available, reason, detail}, ...]}`
- `POST /api/tts/backend` `{"backend": id}` → 既知 id / 利用可能チェック後、active voice（`voices.get_active_voice()`）で新バックエンドを生成し `warmup()` 成功後に `_tts` を差し替え、`settings.json` に保存。未知/利用不可 400、warmup 失敗 502（旧バックエンド維持）、成功時は GET と同じ形。次回 synth から即時有効。
  - speech.cpp 系（`irodori-v5` / `irodori-cpu`）は active voice を `--add-voice` で渡す。unavailable/ファイル欠損時は既定 herta にフォールバックし警告ログ。
  - `chibi-tts` は固定音声（`yamato` / `mio`）なので voice を渡さず、UI に「固定音声」の注意を表示する。`irodori`（Python fallback）と `stub` も voice 非対応で、`POST /api/voices/active` は永続化のみ＋`note` を返す。
- `GET /api/voices` → `{"active": id, "voices": [...], "generate_available": bool, "generate_reason": str, "voice_supported": bool, "note": str}`（生成可否は `voice_gen_available()`。chibi 時は `note` に固定音声の注意）
- `POST /api/voices/active` `{"voice_id": id}` → `set_active_voice(id)` して永続化。voice 対応バックエンドなら新 voice で TTS を作り warmup 成功後に差し替え（失敗時は active voice を戻して 502）。chibi 時は永続化のみ（次回 voice 対応バックエンド選択時に反映）。未知 id/欠損 400。
- `POST /api/voices/generate?name=<id>&label=<label>&replace=0|1` → リクエストボディに参照 WAV の生バイト（`Content-Type: audio/wav`、multipart 不使用）。100MB 超 413、空 400、既存 id 衝突 409、WAV 検証失敗 400、生成失敗 502。成功 201 `{"voice": ..., "voices": [...], "active": id}`。`name` は `^[a-z0-9][a-z0-9_-]{0,31}$`（`herta` 予約）、`label` は strip 後 1〜40 字・制御文字禁止（空なら name）。

```powershell
# バックエンド切替
curl.exe -X POST http://127.0.0.1:8765/api/tts/backend -H "Content-Type: application/json" -d '{"backend":"irodori-cpu"}'

# ブラウザからの音声生成（設定パネルのフォーム equivalent）
curl.exe -X POST "http://127.0.0.1:8765/api/voices/generate?name=nilou&label=Nilou&replace=0" -H "Content-Type: audio/wav" --data-binary "@ref.wav"
```

## テスト

```powershell
.venv\Scripts\python.exe -m pytest -q
```

648 passed。内訳:

- `tests/test_vad.py` — VAD境界 (無音→発話→無音、ゼロ入力は無視)
- `tests/test_aec.py` — 遅延エコー除去 (ERLE 10dB 以上)・二重発話の保持・参照なし/停止後バイパス
- `tests/test_stt_filter.py` — Whisper segment フィルタ (no_speech/logprob/compression_ratio/幻聴フレーズ/通常採用/閾値 env 上書き)
- `tests/test_sentence_split.py` — 文分割 (句点・感嘆・疑問・記号なし)
- `tests/test_bc_gate.py` — BCゲート (既定クールダウン0.7s・発話窓0.8s、speaking中抑制)
- `tests/test_maai_combined.py` — MaaiMultiple 3モデル構成 (config内容、poll/poll_signals の順不同・numpy→float変換、既定は combined、MAAI_COMBINED=0 で単体 bc_type、モデル欠損・初期化失敗フォールバック、Mimi/Nemotron/PyTorch スレッド既定 2)
- `tests/test_ws_protocol.py` — WSプロトコル状態遷移 (fake engine/TTS/LLM)、text_input 系 (start なしテキストターン・空/不正入力の無視・speaking 中 text_input の flush/世代切替・非 capturing 時の mic フレーム無視・stale gen の playback_done 無視)、複数クライアント接続共有・ブロードキャスト・マイク所有権の引き継ぎ (`capture_revoked`/所有者切断で idle)・`sync` スナップショットと `data/conversation.json` 永続化・再起動相当の再読込・pytest 中の永続化無効、`seq`/`offset` によるライブ重複排除と `bc`/`error` 記録、複数クライアントの `playback_done` 待ち合わせ (detach で解放)・`start` 引き継ぎ時の `flush`
- `tests/test_task_store.py` — delegate_task タスク状態ストア (create/mark_done/ack/pending_brief/永続化/起動時 stale 掃除・cancelled 除外・attempts/depends_on/partial 後方互換・依存検証・trim の依存先保持・status/search)
- `tests/test_server_agent.py` — サブエージェント委譲サーバ統合 (cancel 各状態/on_done cancelled 二重呼び出し/report_q 破棄/ack・list・ブリーフ注入/agent 無効化/起動時 stale 掃除/system prefix 安定と recall の last user 注入)、steer/retry/partial/depends_on、status/search の WS 結果返却、settings API 検証/永続化、LLM 失敗時 error イベント、report 側失敗
- `tests/test_server_bc.py` — サーバ BC 経路 (発火・クールダウン (既定 0.7s)・speaking 中のゼロ投入/BC抑制・stop→start 世代切替・解析例外後継続・Origin 拒否・新接続で旧セッション 4001 追い出し・旧後片付け後の新セッション開始・範囲外 BC skip・barge-in 発火/新ターン処理・短い物音では不発火・thinking 中は barge-in せず旧応答を返す・filler 非 emit と JSONL 会話ログ・barge-in 後デッドタイム・playback_start の参照ロードと AEC 経由処理・stt_dropped/user_text 追加フィールド・文脈 BC の差し替え/抑制/低確信・鮮度切れ・例外フォールバック・部分テキストクリア・差し替え先クリップ欠損 skip・モデル不在/未知クラス・suppress 後のクールダウン維持・prev 選択・epoch 競合の stale 書き込み破棄)
- `tests/test_text_bc.py` — 文脈 BC (テキスト正規化、`TEXT_BC_CLIP` 全クラス網羅、`resolve_text_bc` 4分岐と env ガード、`PartialAudioBuffer` 切り捨てと不正 window、`partial_stt_loop` の listen 判定/例外耐性/停止/epoch・不正 interval、モデル不在・無効化、実モデル smoke と truncation 検証)
- `tests/test_nous.py` — Nous config キャッシュ・失敗時 fallback と空 recall・nous.json 無し/無効化・generate_reply の persona+injection 注入・Nous 失敗時も通常応答・検索 URL パラメータ (mode/limit=100/date_range なし)・時間範囲境界 (JST 解釈/UTC)・wiki の UTC→JST 変換と範囲外除外・include_wiki・RRF 統合と top_k・AIZUCHI_RECALL_TOP_K・旧 injection フォールバック・整形/切り詰め/総長上限・500/timeout/不正 JSON とキー非ログ
- `tests/test_llm.py` — LLM 既定モデル/max_tokens・環境変数上書き・空/長さ超過の1回再試行と `LLMGenerationError` (キー非ログ、Nous は hermetic)
- `tests/test_llm_stream.py` — SSE ストリームの content 抽出 (reasoning 無視)・区切り文字単独 delta/先頭句読点・文間空白除去・文単位 yield・3文上限・HTTP/形式/空エラー時の再試行と失敗時エラー・generate_reply monkeypatch 時の素通し・delegate tool 呼び出し/フォローアップ
- `tests/test_tts.py` — worker reader のキュー分離、死亡→再起動、`SpeechCppTts` (ready→chunk×2→end→48kHz WAV、連続2回 synth、error 応答で例外、死亡→再起動で2回目成功)、`IrodoriCpuTts`/`ChibiTts` 起動・ready 処理・Windows テンプレート・list 可用性
- `tests/test_voices.py` — 参照音声検証 (モノラル/ステレオ downmix と temp 掃除)・音声生成 (成功/失敗/タイムアウト/重複/replace)・active voice/index
- `tests/test_server_audio_settings.py` — TTS バックエンド/voices 切替 API・in-flight synth 中の切替回帰・上限付きストリームアップロード・irodori 非 voice 対応・malformed voices index・設定保存失敗ロールバック
- `tests/test_compact.py` — 履歴圧縮 (閾値/keep_recent/要約再圧縮/先頭 assistant/失敗時不変)
- `tests/test_stt_speechcpp.py` — speech.cpp STT 常駐ワーカー (chunk→transcribe→end 往復・再利用、幻聴、error/stop/cancelled/fatal/stale/空text、write/read timeout と deadline 共有、close/起動競合のプロセス回収、同時アクセス直列化、cmd 変更時の旧 worker 破棄、circuit breaker、faster-whisper フォールバックと `_stt_idx` リセット、preload/shutdown フック、`transcribe_partial` の非起動/busy/タイムアウト無副作用/無効時)

## Smoke 検証

サーバー起動後:

```powershell
.venv\Scripts\python.exe scripts\smoke_ws.py tests/fixtures/smoke_user.wav --url ws://127.0.0.1:8765/ws
```

40ms フレームで音声を送り、`state` 遷移・`bc`/`user_text`/`assistant_text`/`say` イベント・WAV の HTTP 取得・BC クリップ実在を確認して `logs/smoke_result.json` を出力する。最新の warm 実行 (speech.cpp + ヘルタ声) は全チェック true (bc, user_text, assistant_text, say, state_listening_again, state_idle, say_wav_ok, bc_clip_ok)。BC レイテンシは warm 15〜31ms、TTS warm 94ms、応答 WAV は 48kHz / 3.88s、応答は `opencode-go/deepseek-v4.1-flash-fast` (llm 844ms) で fallback なし。tailnet 経由 `wss://7950x.tail1e4bd.ts.net:8443/ws` (Tailscale serve) でも同様に全チェック true。cold 実行は `logs/smoke_result_cold_rework.json` に保存。指定音声 `jpn_inoue_16k.wav` は環境に存在しなかったため、Irodori で生成した `tests/fixtures/smoke_user.wav` を入力に使った。

Irodori ワーカー単体確認:

```powershell
'{"id":"test","text":"こんにちは、いっしょに話そうね。"}' | vendor\Irodori-TTS\.venv\Scripts\python.exe scripts\tts_worker.py
```

## 割り込み会話 (barge-in)

`speaking` (発話再生中) にユーザーが話し始めると、AI の応答を打ち切って新しい発話を拾う。`thinking` 中は割り込まない。

- サーバは `speaking` 中 mic フレームを ring buffer (~2s) に溜め、RMS > `BARGEIN_THRESHOLD` (既定 0.03) の連続音声が `BARGEIN_MIN_SPEECH_SEC` (既定 0.4s) 以上続いたら barge-in と判定する。
- `_gen` を進めて旧ターンを無効化し、`flush` → `state:listening` を emit。ring buffer の該当フレームを VAD に push し直し、そのまま新しい user turn として処理する。
- クライアントは `flush` 受信で再生中の Audio を停止、キューを破棄し、ログに「（割り込み）」を出す (`playback_done` は送らない)。
- エコー除去はブラウザの AEC + `suppressLocalAudioPlayback: true` に加え、サーバ側で再生信号参照の `EchoCanceller` (遅延推定 + NLMS) を行う。barge-in 直後は `BARGEIN_DEADTIME_SEC` (既定 0.4s) のデッドタイムで残留エコーを無視する。
- 限界: AEC は単一参照・1024 タップの軽量 NLMS (numpy のみ) で、実機マイク・スピーカーでの検証は未実施。

## サブエージェント委譲（pi CLI）

会話用 LLM は会話だけを担当し、調べ物・最新情報の検索・PC 操作などはバックグラウンドの pi CLI サブエージェントに `delegate_task` ツールで委譲する。`delegate_task` の `action` は `submit`（既定）/ `cancel` / `ack` / `list` / `steer` / `status` / `search`（`steer` は実行中タスクへの追加指示、`status` は状況確認、`search` はログ検索）。`submit` の `timeout_sec` は必須（応答タイムアウト秒。目安: 短い調査 60〜180、複数ソース/PC作業 300〜600、上限 1800）で、任意の `depends_on` / `retries`（0..3）を受け付ける。submit で `timeout_sec` が不正・欠落、または `depends_on` が不明・循環の場合は委譲を採用せずエラーを通知する。`cancel` / `ack` / `steer` / `status` は `task_id`（`ack` は `"*"` で全件、`status` は省略で全件）、`search` は `query` 必須。会話用 LLM は submit のとき「任せて。」のような短い受付発話を添えてツールを呼び、結果が届いたらシステム通知で自動ターンを起こして1〜3文で報告する。action 別の一言（受付・結果報告・失敗の説明）はすべて会話用 LLM が生成し、固定文の保険は使わない。status/search の結果は follow-up の tool メッセージと WS `agent_log` の両方に返り、ユーザーへの発話に反映される。follow-up が空のときは最後にもう一度だけ LLM に一言を促し、それでも得られなければ無言で終える（生ダンプは読み上げない）。
- アバター感情配線: agent 有効時（`use_tools`）は `set_avatar_emotion` ツールも LLM に渡す (`emotion` 必須、許可値は `default, happy, amused, focused, angry, sleepy, sad, shy, surprised, smug, sweat, cry, smile_closed, disgust, tongue`)。LLM が `set_avatar_emotion` を呼ぶとストリーム完了後に WS `{"type":"emotion","emotion":<値>}` を送り、JSONL 会話ログにも `emotion` イベントを記録する。不正な引数・許可外の値は warning を出してスキップする。通常表情に戻すときは `default` を指定する。

- サブエージェントは常駐プロセスを持たない。既定は 5 並列（`AIZUCHI_AGENT_CONCURRENCY`、1〜5 に clamp）で、`submit` されると実行中タスク数が上限未満ならその場で新しい pi CLI プロセス（`--mode rpc`、JSONL）を起動し、上限に達しているタスクは FIFO で待つ。タスク完了時にそのプロセスを終了して枠を解放し、待機中のタスクがあれば新しいプロセスを生成して次へ進める。タスクごとに新しい pi プロセス・新しいセッション（`new_session`）を使い、レポートは完了順に 1 件ずつ発話する。起動時 prewarm は行わない。
- ツールは全開放（MCP を含む）。破壊的・不可逆な操作はしないようシステムプロンプトで指示する。
- 子プロセスの設定はホームの `~/.pi/agent` から隔離した `data/pi-agent` を使う。起動時に `models.json` / `mcp.json` をコピーし、`auth.json` は litellm エントリだけをコピーする。セッションは `data/agent_sessions`、タスクごとに `new_session` で新規化する。この隔離は設定読み込みの範囲に限られ、全ツール開放のため bash 経由で `~/.pi/agent/auth.json` を技術的には読める（信頼済みローカル環境前提）。
- 進捗（worker のテキスト断片、ツール開始/終了）は WS の `agent_log`、依頼開始/完了は `agent_task`（`queued`→`started`→`done`、`done` に `ok`/`error`）として UI の「エージェント（pi）」パネルに表示される。レポートはユーザー発話を優先し、`listening` かつ入力待ちが無いときに自発発話する。barge-in・stop/start では破棄せず、WS 切断・evict・`close()` でのみ破棄する。
- worker が最終テキストを返さない空応答は失敗扱い（ツール実行のみで終わるタスクも失敗になる）。
- タスク状態は `data/agent_tasks.json`（gitignore 済み、`AIZUCHI_AGENT_TASK_STORE` でパス上書き可、pytest では既定で in-memory）に永続化する。`submit` 時に `task-N` の依頼IDを採番し、`on_done` で `done` / `timeout` / `failed` / `cancelled` に更新する。`mark_done` は既存 status が `cancelled` なら上書きせず、`error=="cancelled"` なら `cancelled` + `reported=True` にする。起動時 hook (`mark_stale_on_startup`) で前回プロセスから残った `pending` を `cancelled`（error=`interrupted`, `reported=True`）に落とし、前プロセスで完了済みだが未報告のタスクも `reported=True` にする。新セッション開始時 (`Session.__init__`) には別 `session_id` の未報告の非 pending タスクを ack する防御的掃除も行う（`session_id` が空のタスクは対象外）。`pending_brief()` は `cancelled` を除外する。
- タスク状況ブロック（【サブエージェント依頼の状況】）はシステムプロンプトではなく、LLM に渡す最後の user メッセージ末尾にだけ付与する（システムプロンプトのキャッシュ prefix を安定させるため。`generate_reply` / `generate_reply_stream` 共通）。保存用の `history` には含めない。`cancelled` タスクは載らない。`AIZUCHI_AGENT_ENABLED=0` のときは delegate_task ツールを付けず、ブリーフも注入しない。
- レポートの `report_text` には `依頼ID: task-N` を含める。発話に成功したらその依頼を自動で `ack`（`reported=True`）して状況ブロックから消す。`_discard_reports` で破棄されたレポートは破棄時に best-effort で ack する。レポート発話はユーザー発話中・ターン処理中・非 listening では `report_q` へ戻して待ち (`_user_voice_ts` の `REPORT_SILENCE_SEC` 既定 0.8s 以内、`_user_holding`、`turn_q` 非空、state != listening)、first-chunk 前・compaction 直後にも再確認する。LLM 失敗・空ストリーム・演技タグのみの場合は 1 回だけ再試行し、2 回目も失敗なら `error` を emit して ack する。途中まで発話後に `_gen` が変わった場合は ack のみ (履歴追記なし)。close/stop 中は ack のみ。セッション close 後に完了したタスクも `on_done` が `reported=True` にしてから return するため、未報告のまま次セッションへ漏れない。
- `cancel` の契約: ハンドラはまず store から依頼IDを引き、`pool.cancel(tid)` を呼ぶ。`True` なら store の `cancelled` 反映と `agent_task cancelled` イベント発行は `on_done` 側に任せ (pending/active どちらも `error="cancelled"` で1回呼ばれる)、ハンドラ自身は store を書き換えずイベントも出さない。`False` のときは、status が `done` かつ未報告なら `mark_status(tid, "cancelled")` + `ack` で `cancelled`/`reported=True` に確定してから `report_q` からその保留レポートを除去し「キャンセルした（報告は破棄）」を返す。`cancelled` なら「既に中止済み」、それ以外は「実行中ではない/見つからない」を返す。`on_done` は `error=="cancelled"` または store が `cancelled` のとき `mark_done(..., error="cancelled")` にして `queue_report` せず、`agent_task cancelled` を1回だけ emit する (二重 `on_done` でも壊れない)。`mark_done` 後にも store の最新レコードを確認し `cancelled` なら `queue_report` しない (並行 cancel との競合対策)。`_handle_report` は依頼IDのレコードが `cancelled` または `reported=True` なら報告しないガードを持つ。`error=="cancelled"` の完了は自動レポート（`report_q`）を出さない。

### 必要環境

- Node.js（`node` が PATH にあること）
- pi-web 同梱の pi CLI（`~/.pi/pi-web/current.txt` から `dist/bundle/cli.js` を解決。無ければ `pi` コマンド）

### 環境変数

| 変数 | 既定値 | 説明 |
|------|--------|------|
| `AIZUCHI_AGENT_ENABLED` | `1` | `0` で委譲を無効化（ツール定義を付けず delegate しない） |
| `AIZUCHI_AGENT_NODE` | `node` | 子プロセスの node 実行ファイル |
| `AIZUCHI_AGENT_CLI` | 自動解決 | pi CLI のパス。指定時はこれを優先 |
| `AIZUCHI_AGENT_PROVIDER` | `litellm` | サブエージェントの provider |
| `AIZUCHI_AGENT_MODEL` | `General` | サブエージェントのモデル |
| `AIZUCHI_AGENT_THINKING` | `off` | thinking level |
| `AIZUCHI_AGENT_CWD` | `C:\Users\Owner` | 子プロセスの作業ディレクトリ |
| `AIZUCHI_AGENT_TIMEOUT_SEC` | `180` | `PiSubagent` を直接使う時の既定タイムアウト秒（プール経由は `delegate_task` の `timeout_sec` を必ず使用。超過で abort） |
| `AIZUCHI_AGENT_TIMEOUT_MIN_SEC` | `10` | `delegate_task` の `timeout_sec` 下限 (clamp)。不正値・min>max は 10/1800 既定にフォールバック |
| `AIZUCHI_AGENT_TIMEOUT_MAX_SEC` | `1800` | `delegate_task` の `timeout_sec` 上限 (clamp) |
| `AIZUCHI_AGENT_CONCURRENCY` | `5` | 並列サブエージェントの最大ワーカー数（1〜5 に clamp） |
| `AIZUCHI_LLM_TOOL_MAX_TOKENS` | `1024` | tool 有効時（delegate_task）の `max_tokens`。通常時は 512 固定 |
| `AIZUCHI_AGENT_CMD` | なし | 子プロセスをカスタムコマンドに差し替え（テスト用。標準引数の前に付く） |
| `AIZUCHI_AGENT_TASK_STORE` | `data/agent_tasks.json` | delegate_task のタスク状態 JSON のパス。pytest 実行時は未指定なら in-memory |

### UI パネル

初回の `agent_task` 受信で「エージェント（pi）」パネルが開く。依頼内容、worker のテキスト（`agent_log` の `text`）、ツール開始/終了行をターミナル風に表示し、完了で `✔ 完了` / `✖ 失敗` と結果先頭を出す。ヘッダのボタンで折りたためる。既存の会話ログはそのまま。会話ログではユーザー発話の途中結果を点線の「あなた」行として表示し、BC 発火時はあいづちの台詞をチップ表示する (確定で通常のユーザー行に置き換え)。

## ファイル添付

- `POST /api/attachments?name=<filename>` — `Content-Type: application/octet-stream` 必須で本文がファイル実体。`name` は UTF-8 クエリ。1ファイル 25MiB 以下 (`Content-Length` 必須、超過は 413)、保存合計 1GiB 超は 507。成功で `{id,name,kind,size,url}` (`kind` は `text`/`image`/`pdf`/`other`)。`text` は拡張子 allowlist の通常テキスト、画像は PNG/JPEG/GIF/WebP、PDF は `%PDF-` をマジック照合する。
- `GET /attachments/{id}/{name}` — 保存済み添付の配信。`id` は 16 桁 hex、`name` は保存メタの名前と完全一致必須。テキストは `text/plain; charset=utf-8` + `Content-Disposition: attachment; filename*=UTF-8''…` + `Content-Security-Policy: default-src 'none'; sandbox`、画像/PDF は inline。実体は `data/attachments/<id>/` に保存。
- WS `text_input` — `{"type":"text_input","text":"…","attachments":["<id>",…]}` で最大5件 (重複除去・各16桁hex)。`text` と `attachments` が両方空なら無視、添付IDが1つでも不正/欠損ならターン投入せず要求元へ `{"type":"error","message":"添付ファイルが見つからないよ"}`。生 text は会話ログ・recall に、LLM には `【添付ファイル】` ブロック (テキストは先頭 64KB を UTF-8 デコードし 4000 字/件・合計 12000 字、画像/PDF はヘルタが直接見られない旨と実パス) を付けた内容を渡す。`assistant_text` は添付を受け付けない (新規エントリのみ)。
- サブエージェント成果物 — ルートは `data/attachments/outbox/<task_id>/`。各 attempt 開始時に再帰削除して再作成し、タスク文字列先頭に `【成果物の置き場所】` を注入。完了 (`ok=true`) 時に server の `on_done` が1回だけ取り込む (非再帰・通常ファイルのみ・symlink拒否・名前/種別検証・25MiB 超 skip・最大5件)。outbox は完了後に削除する。

## 既知の制限・妥協点

- UI はヘッドレス Chromium の擬似マイクで 2 回連続検証済み (`logs/browser_check.py`: BC 1 回以上、fallback でない日本語応答、speaking→listening、console error なし。ScriptProcessor の deprecation warning のみ)。実機マイク・スピーカーでの確認は未実施。
- Barge-in はサーバ側は RMS ベースの簡易判定。サーバ側 AEC (再生信号参照の NLMS) とデッドタイムを追加したが、実機マイク・スピーカーでの検証は未実施。
- 既定 TTS は speech.cpp (Irodori-TTS v5-Small-MF q8_0, ヘルタ声クローン)。v5-mf q8_0 は v4.1-mf f16 より軽く速い (1.65GB vs 1.92GB、合成 0.26s vs 0.39s)。旧 Irodori Python (v4-Small, bf16, watermark なし) は `TTS_BACKEND=irodori` fallback として残存。
- 既定 STT ワーカーはサーバ startup で preload するため、初回発話から warm 値 (u01 実測 26ms) で処理できる。startup preload には起動+ロードで約 2.5 秒かかり、pytest 実行中や `AIZUCHI_STT_PRELOAD=0` では初回発話時に cold load が乗る。faster-whisper にフォールバックした場合、初回ターンは Whisper のモデルロードで十数秒かかる。
- MaAI medium は medium+ より BC 判定がやや変わる (レイテンシ優先の既定)。
- `jpn_inoue_16k.wav` 不在のため smoke 入力は生成音声で代替。
