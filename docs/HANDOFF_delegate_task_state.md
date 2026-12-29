# 引き継ぎ書: delegate_task のタスク状態管理（一覧・中止・報告済み管理）

- 対象リポジトリ: `C:/Users/Owner/projects/aizuchi-voice`
- 前提 HEAD: `78ebe90`（アバター: Nous互換リグ配信ルート…）
- 作成日: 2026-12-30
- ステータス: **提案（未実装）**。本書は調査結果と実装計画のみで、コード変更・コミットは行っていない。
- 行番号は上記 HEAD 時点の目安。編集後は関数名で grep し直すこと。

---

## 0. 前提: 現行 delegate_task 実装の正確な把握

### 0.1 ツール定義とプロンプト（`server.py`）

| 箇所 | 行 | 内容 |
|------|----|------|
| `DELEGATE_TOOL` | 165–184 | OpenAI 互換 function tool。`name="delegate_task"`、`parameters.properties = {task: string, timeout_sec: integer}`、`required = ["task", "timeout_sec"]`。description に「呼ぶ前に『ちょっと調べてくるね。』を content で言う」「結果は後で自動的に届く」とある |
| `DELEGATE_PROMPT` | 186–191 | システムプロンプトに足す固定文。timeout_sec 必須・目安値（60〜180 / 300〜600 / 上限 1800）・「結果が届いたら1〜3文で報告」 |
| `SYSTEM_PROMPT` | 76–81 | 音声会話の基本方針（1〜2文・口語） |
| `_system_prompt(user_text)` | 272–277 | `[nous.persona_prompt(), SYSTEM_PROMPT, DELEGATE_PROMPT]` + `nous.recall(user_text)` を `"\n\n".join`。**引数は user_text のみで Session 参照を持たない** |
| `_agent_enabled()` | 197–198 | `AIZUCHI_AGENT_ENABLED != "0"` |
| `_get_subagent()` | 201–206 | モジュールグローバルな `PiSubagentPool` を遅延生成（**WS セッションをまたいで共有**） |
| `_warn_invalid_delegate_args(reason, raw_args)` | 403–409 | 不正引数の警告ログ（キー・全文は出さない） |
| `_agent_timeout_bounds()` | 412–436 | `AIZUCHI_AGENT_TIMEOUT_MIN_SEC` / `MAX_SEC`（既定 10 / 1800）。不正値・min>max は既定へフォールバック |
| `_llm_tool_max_tokens()` | 389–400 | tool 有効時の `max_tokens`（既定 1024） |

`_system_prompt` は `generate_reply`（非ストリーム fallback, 280–）と `generate_reply_stream`（449）の両方から呼ばれる。

### 0.2 tool call の収集（`server.py: generate_reply_stream`, 439–）

- `use_tools = delegations is not None and _agent_enabled()`（444）。False なら tools を付けず `max_tokens=512`。
- `_llm_attempt_stream(..., tools=tools, tool_calls=collected)` で tool_calls を `collected` に集める。
- ストリーム終了後（501–548）に `collected` を走査:
  - `fn["name"] != "delegate_task"` → `LOG.warning("unknown tool_call ignored")` で捨てる。
  - `arguments` を JSON parse。失敗・非 dict は警告して捨てる。
  - `task` が非空 str でなければ警告して捨てる。
  - `timeout_sec` は int/float・bool でない・有限・>0 を検証。不正なら捨てる。その後 `_agent_timeout_bounds()` で clamp。
  - 採用時は `delegations.append({"name": "delegate_task", "task": task.strip(), "timeout_sec": timeout_sec})`。
- tool_call があった場合、**テキストの追加 yield は打ち切り**、`appended == 0 and not yielded` なら `LLM_FALLBACK` を yield して return。
- **重要**: ここは単発パス。tool 実行結果を LLM に返す第2ラウンド（`role: "tool"` メッセージ）は存在しない。＝ **submit の戻り値（task_id）や list の結果を、そのターンのモデルに直接返す経路がない**。

### 0.3 submit とレポート（`server.py: Session._turn_loop` / `_handle_report`）

- `Session._turn_loop` 冒頭で `delegations: list[dict] = []`（1662）を作り、`generate_reply_stream(history_snapshot, user_text, delegations)` に渡す（1664–1666）。
- 発話後、`if delegations:`（1768）で 1 件ずつ submit（1768–1916）:
  - `holder = {"id", "queued", "started", "started_emitted", "ready", "pending_events", "pending_done"}`。
  - `queue_report(res, ...)` → `self.report_q.put({"id", "goal", "ok", "result", "error", "task", "timeout_sec"})`（1791–1802）。
  - `emit_started` / `on_started` / `on_event` / `on_done` のクロージャを組み、`_get_subagent().submit(task, timeout_sec=..., on_event=..., on_done=..., on_started=...)`（1878–1884）→ `task_id` を `holder["id"]` に格納。
  - WS へ `{"type": "agent_task", "id", "status": "queued"|"started"|"done", "goal", "timeout_sec"}` を emit（`done` は `_handle_report` 側）。進捗は `agent_log`（`log=False`）。
  - 注: `task_id` は WS イベントにしか出ておらず、**LLM の文脈には一切入らない**。
- `Session._handle_report(rep)`（1467–1589）:
  - `listening` かつ `turn_q` 空でなければ `report_q` に戻す（1469–1473）。
  - `report_text = "（システム通知：サブエージェントの調査が終わった）\n依頼: {goal}\n結果:\n{result_text}\n\n{tail}"` を組み、`generate_reply_stream(history_snapshot, report_text)` で発話（1511）。
  - 発話後 `history` に `{"role":"user","content":"（システム通知：サブエージェントの結果が届いた）"}` と assistant 発話を push（1574–1586）。**依頼内容・結果本文・task_id は history に残らない**。
- `_turn_loop`（1595–）：`listening` かつ `turn_q` 空のときだけ `report_q.get_nowait()` → `_handle_report`。
- `history` は両経路とも `self.history[-10:]` に切り詰め（1586, 1767）。＝ 実質 5 往復しか残らない。
- `Session.close()` → `_discard_reports()`（1460–1465, 2068）で `report_q` を破棄。

### 0.4 pi CLI 側（`aizuchi/subagent.py`）

- `PiSubagentPool`（707–）:
  - `submit(task, *, timeout_sec, on_event, on_done, on_started)`（761–）→ `tid = f"task-{self._counter}"`（**インスタンス内カウンタ。プロセス再起動で 1 に戻る**）。
  - `self._pending: deque`（FIFO 待ち）と `self._active: list[dict]`。`max_workers` は `AIZUCHI_AGENT_CONCURRENCY`（既定 5、1〜5 に clamp）。
  - `_dispatch(entry, item)`（834–）→ `worker.submit(..., task_id=item["id"], timeout_sec=item["timeout_sec"])`。`_worker_done`（882–）で worker を close し `_start_next_pending()`。
  - **`cancel(task_id)` / 状態照会の API は現状ゼロ。`_pending` から抜く手段も、実行中を止める手段もない。**
- `PiSubagent`（175–）:
  - `submit(task, *, on_event, on_done, task_id=None, timeout_sec=None)`（613–）→ 内部 `queue.Queue` に積み、単一ワーカースレッド `_worker_loop` が `_run_task` を順次実行。
  - `_run_task`（487–595）: `deadline = time.monotonic() + task_timeout`。`new_session` → `prompt` の RPC。settle 待ちループで `settled` / `_proc_dead` / `_closing` / deadline を監視。タイムアウト時は `{"type":"abort"}` を書き、1.5s の grace 後にプロセスを kill。
  - 失敗理由文字列: `"timeout"`, `"closed"`, `"process exited"`, `"aborted"`, `"empty response"`, `"prompt failed: ..."`, `"prompt {disposition}"`。
  - `_finish(task, ok, result, error)`（597–）が `on_done({"ok","result","error","task","id"})` を呼ぶ。
  - キャンセル用の `threading.Event` は無い（`task["settled"]` と `task["aborted"]` のみ）。

### 0.5 永続化まわりの既存慣行

- `data/` は **.gitignore 済み**（実行時データ置き場）。サブディレクトリ: `data/sessions/`（会話 JSONL）、`data/agent_sessions/`（pi CLI セッション JSONL）、`data/pi-agent/`（隔離設定）。
- `Session._log_event`（`server.py` 905–920）が `data/sessions/{session_id}.jsonl` に 1 行 1 JSON で追記（`ts` / `t_ms` / `session_id` / `turn_id` を付与）。`SESSIONS_DIR = ROOT/"data"/"sessions"`（53）。
- **プロジェクトコード（`server.py` / `aizuchi/`）に SQLite の使用は無い**（`sqlite3` の import は `vendor/Irodori-TTS/.../autotune.py` のチューニング用キャッシュのみ）。
- アトミック書き込みヘルパ: `aizuchi/subagent.py: _atomic_write(path, data)`（`os.replace` + リトライ、内容同一なら no-op）。
- 記憶検索（`nous.recall`）は **外部 HTTP サービス**（`http://nas:26262/api/search/{persona}`）で、ローカルに記憶ストアは持たない。→ タスク状態は「Nous に投げる」のではなくローカル JSON が自然。
- `data/agent_tasks.json` のような単一 JSON が既存慣行に最も合う（SQLite を新規導入する理由は薄い）。

---

## 1. 現状の問題

1. **エージェント（ヘルタ人格）が、自分が投げた delegate_task の一覧・状態を把握する手段が無い。**
   - ツール定義に `list` 相当のアクションが無く、システムプロンプトにも現在の保留タスク一覧が入らない。
   - submit の戻り値 `task_id` は WS イベント（`agent_task.id`）にしか出ず、LLM の文脈に入らない。
2. **会話履歴に残っている分しか辿れない。**
   - レポート発話後に入る history は `"（システム通知：サブエージェントの結果が届いた）"` という**内容を持たない固定文**（1574–1578）。依頼内容も結果も task_id も残らない。
   - `history = history[-10:]`（1586, 1767）で 5 往復しか残らないため、数ターン前の依頼は完全に消える。
3. **状態機械が存在しない。** 実行中/待ち/完了/タイムアウト/中止の区別は `report_q` の有無と WS イベントにしか無く、再起動・WS 切断（`_discard_reports`）で消える。
4. 帰結として **「あの依頼は止めたんだっけ」「もう終わった？」等の誤認が発生する**。実際には止める手段（cancel）も無い。ユーザーが「もういいよ」と言っても、実行中の pi プロセスを止める API が `PiSubagentPool` に無い。

---

## 2. 提案する理想設計

### 2.1 タスクレコード（永続化）

`data/agent_tasks.json`（新規、`data/` は gitignore 済み）に単一 JSON で保持。想定スキーマ:

```json
{
  "version": 1,
  "next_seq": 12,
  "tasks": [
    {
      "id": "task-0007",
      "session_id": "voice-20261230-041500-ab12",
      "goal": "東京の明日の天気",          // 依頼内容の要約（先頭 120 文字程度）
      "task": "東京の明日の天気を…",        // 原文（上限 500 文字程度でクリップ）
      "timeout_sec": 120.0,
      "status": "pending",                 // pending | done | timeout | cancelled | failed
      "result_summary": "晴れ、最高12度",   // 結果の要約（先頭 200 文字程度）
      "error": "",
      "reported": false,                   // 報告済み(ack)フラグ
      "created_at": "2026-12-30T04:15:00+09:00",
      "updated_at": "2026-12-30T04:16:20+09:00",
      "finished_at": null
    }
  ]
}
```

- `status` の対応: 保留中=`pending`（queued/started 両方を含む）、完了=`done`、タイムアウト=`timeout`、中止=`cancelled`。ワーカー由来のその他失敗は `failed`（error 文字列付き）。
- `id` は **プロセス再起動で衝突しない形式**にする（現行 `task-N` は pool インスタンスのカウンタで再起動時に 1 に戻る）。案: `t-{session_id 短縮}-{seq}` か `uuid4().hex[:8]`、または保存済み `next_seq` を起動時に復元して `task-{seq}` を継続。**既存 WS イベント・テストが `task-1` 形式を期待しているので、`next_seq` 復元で `task-N` を維持するのが最も互換的**。
- 書き込みは `_atomic_write` 相当（`aizuchi/subagent.py: _atomic_write` を共通化して再利用するか、同等処理を持つ新モジュールへ）。読み書きは 1 個の `threading.Lock` で直列化。
- 保持上限: 例 `MAX_TASKS = 50`。古い `reported=True` のものから落とす。

### 2.2 毎ターンのシステムプロンプト注入

- `_system_prompt(user_text)`（272–）の `parts` に「保留中 + 直近の完了分のうち未報告のもの」だけを短いブロックとして追加:

```
【サブエージェント依頼の状況】
- task-7 保留中(120s) 依頼: 東京の明日の天気
- task-5 完了(未報告) 依頼: 円相場 → 結果: 1ドル=155円台
（報告が済んだものは delegate_task の action="ack" で消す。中止は action="cancel"）
```

- レコード数上限（例 5 件）、1 行 80 文字程度にクリップ。
- `reported=True` になった時点で一覧から消える。
- `AIZUCHI_AGENT_ENABLED=0` のときは注入しない（ツール自体が付かないので）。
- **実装上 `_system_prompt` は Session を受け取らない**ため、注入元はモジュールレベルのストア（例 `aizuchi/task_store.py` の `pending_brief()`）にする。Session を渡すリファクタは影響範囲が広いので避ける。
- 副次効果: 起票直後の `task_id` も次ターン以降ここに出るので、モデルは `cancel`/`ack` に使える ID を得られる（0.2 の「戻り値が返らない」制約の回避策）。

### 2.3 `delegate_task` に `action` 引数を追加

```
properties:
  action:       string enum ["submit","cancel","ack","list"], default "submit"
  task:         string   (submit 時必須)
  timeout_sec:  integer  (submit 時必須)
  task_id:      string   (cancel / ack 時必須。list では任意)
required: ["action"]  … ではなく、後述の後方互換方針を参照
```

- `submit`（既定・現行互換）: 現行どおり `delegations` に積む。起票（レコード作成, `status="pending"`）は **submit 実行時**（`_turn_loop` の submit ループ）で行い、`pool.submit` が返した id をレコード id に使う（id を事前採番して pool に渡す方式でもよい。現状 pool 側は `submit(task_id=...)` を受けるので `PiSubagent` は任意 id 可、`PiSubagentPool.submit` は id 引数を受けていないので**ここは拡張が必要**）。
- `cancel`（`task_id` 指定）: レコードを `cancelled` に更新し、pool に新設する `cancel(task_id)` を呼ぶ。その後の `on_done` は「中止」として扱い、**自動レポートを出さない**（`reported=True` 相当にして報告キューに載せない）。
- `ack`（`task_id` 指定、または `task_id="*"` で一括）: レコードの `reported=True` に更新し、プロンプト注入から消す。発話は不要（「わかった、消しておくね」程度はモデル判断）。
- `list`: 現在の一覧を返す。**ただし 0.2 のとおりツール結果をモデルに返す経路が無い**ため、実質の意味は「注入ブロックの内容を再確認／全件 ack してリセット」程度になる（下記 4. の未決事項参照）。

---

## 3. 実装ポイント

### 3.1 触るべきファイル・関数（具体）

| ファイル | 箇所 | 変更内容 |
|----------|------|----------|
| `aizuchi/task_store.py`（**新規**） | — | `TaskStore`（JSON 永続化）。API 案: `create(goal, task, timeout_sec, session_id) -> id`、`mark_done(id, ok, result, error)`、`mark_status(id, status, error="")`、`ack(id|"*")`、`cancel_mark(id)`、`pending_brief(limit=5) -> str`、`list_all() -> list[dict]`、`mark_stale_on_startup() -> int`（前回プロセスで `pending` のまま残ったものを `cancelled`/`interrupted` に落とす）。保存先 `ROOT/"data"/"agent_tasks.json"`。`_atomic_write` をここへ移して `subagent.py` から import するか複製 |
| `server.py` | `DELEGATE_TOOL` 165–184 | `action` / `task_id` プロパティ追加。`required` の扱いは 4. の未決事項を参照 |
| `server.py` | `DELEGATE_PROMPT` 186–191 | `action` の使い方（cancel/ack/list）と「状況ブロックの読み方」を 2〜3 文追記 |
| `server.py` | `_system_prompt` 272–277 | `parts` に `task_store.pending_brief()` を追加（空なら付けない） |
| `server.py` | `generate_reply_stream` 501–548 | `action` 分岐のパース。`submit` は現行検証を維持、`cancel`/`ack` は `task_id`（非空 str）検証、`list` は引数不要。`delegations.append({...})` の dict に `"action"` を**既定時は付けない**か付けるかはテスト影響（3.3）を見て決める |
| `server.py` | `Session._turn_loop` 1768–1916 | `delegation["action"]` で分岐。`submit` は現行フロー + `task_store.create(...)`。`cancel`/`ack`/`list` は pool を触らずストアのみ更新（`cancel` は `pool.cancel(id)` も呼ぶ）。`queue_report` の `on_done` で `task_store.mark_done(...)` を呼ぶ。`agent_task` WS イベントに `status:"cancelled"` を追加するならここ |
| `server.py` | `_handle_report` 1467–1589 | 発話成功時（`spoken` が空でない）に `task_store.ack(rep["id"])` を自動で呼ぶかは要決（4.）。少なくとも `report_text` に `task_id` を含めると、モデルが ack しやすい |
| `server.py` | `Session._discard_reports` 1460–1465 / `Session.close` 2068 | 破棄したレポートに紐づくレコードを `pending` のまま放置しない（`cancelled` か `failed` に落とす）。あるいは起動時 `mark_stale_on_startup` で救済 |
| `aizuchi/subagent.py` | `PiSubagentPool`（707–） | `cancel(task_id) -> bool` を新設。(a) `_pending` の deque から該当 item を抜いて `on_done({... "error":"cancelled"})` を 1 回だけ呼ぶ、(b) `_active` にいる場合は entry の worker へ伝播。`submit` に任意 `task_id` 引数を追加して事前採番 id を渡せるようにする（または `create()` の戻り値を pool の採番に合わせる） |
| `aizuchi/subagent.py` | `PiSubagent`（175–） / `_run_task`（487–595） | item に `"cancel": threading.Event()` を追加。settle 待ちループで `task["cancel"].is_set()` を監視し、立っていたら `{"type":"abort"}` を書いて grace 待ち → `error="cancelled"` で `_finish`。`_run_task` の `finally` でイベントを必ずクリア。`cancel(task_id)` メソッドは `_current` と `_tasks` の両方を見る必要がある（`queue.Queue` の中身は走査できないので、**待機中タスクのキャンセルは Pool 側 `_pending` で完結させる**のが現実的） |
| `aizuchi/subagent.py` | `_finish` 597– / `_worker_done` 882– | エラー文字列 `"cancelled"` を新設（既存 `"aborted"` は pi 側の自己中断なので区別） |
| `static/index.html` | 778 付近の `agent_task` ハンドラ | `status:"cancelled"` を表示できるようにする（任意・UI のみ） |
| `README.md` | 「サブエージェント委譲（pi CLI）」352– / 環境変数表 367– / テスト一覧 303– | `action` 仕様、状態ファイル `data/agent_tasks.json`、新規テストの追記 |
| `docs/`（本ファイル） | — | 実装後に「実装済み」へ更新 |

### 3.2 既存テストへの影響（`tests/`）

- `tests/test_server_agent.py::test_delegate_tool_schema_requires_timeout_sec`（896）
  - `fn["parameters"]["required"] == ["task", "timeout_sec"]` を**厳密比較**している。`required` を変えるなら同時に更新必須。`action` を optional（`default: "submit"`）にして `required` を据え置くのが最も安全。
  - `"timeout_sec" in server.DELEGATE_PROMPT` も検査しているので文言は残すこと。
- `tests/test_server_agent.py::test_stream_collects_delegation_and_suppresses_trailing_content`（175）
  - `delegations == [{"name": "delegate_task", "task": "東京の天気", "timeout_sec": 120.0}]` の**完全一致**。`delegations` の dict に `"action"` を常時足すと落ちる。→ **`action=="submit"` のときは現行 3 キーのまま**にする（または `action` は submit 以外のときだけ入れる）と無改修で通る。
- `tests/test_server_agent.py::test_delegate_timeout_clamped_to_env_bounds` / `test_delegate_timeout_default_bounds`（949, 958）も `delegations == [...]` の完全一致。
- `tests/test_server_agent.py::FakeManager.submit`（105–127）は `submit(self, task, *, timeout_sec, on_event, on_done, on_started=None)`。**サーバ側で `submit` に新しい kwarg を渡すと全 WS テストが TypeError で落ちる**。→ サーバ側は既存シグネチャのまま呼び、`task_id` は戻り値を使う。プール側で採番を変えない設計が安全。
- `tests/test_server_agent.py::test_ws_auto_report_after_done`（267）は `agent_task` の `done` メッセージを**完全一致**で検査（`seen[0] == {...}`）。`done` に `task_id` 以外のキーを足すなら更新必要。
- `tests/test_subagent.py::FakeWorker`（402–）は `submit(task, *, on_event, on_done, task_id, timeout_sec)` のみ実装。`PiSubagentPool` が worker に新しい kwarg を渡すと落ちる。`cancel` を Fake に足すなら `hasattr` ガード推奨。
- `tests/test_subagent.py::test_pool_ids_unique_and_done_id_overridden`（490）は `task-N` 形式の一意性を前提。`next_seq` 復元方式なら影響なし。
- 追加注入でシステムプロンプト文字列が変わるが、`test_system_prompt_mentions_delegate_task` は部分文字列判定なので通る。`_system_prompt` がストアを読むようになるため、**テストは `AIZUCHI_AGENT_TASK_STORE` 等で一時ファイルに差し替えるか、ストアが空なら注入しない実装**にして既存テストを汚さない（`data/agent_tasks.json` に実データがあるとテスト出力が変わる）。
- `tests/test_server_bc.py` / `test_ws_protocol.py` は delegate を使わないが、`_system_prompt` 経由でストアを読むので同様に注意（`PYTEST_CURRENT_TEST` 判定は既存慣行がある: `_partial_thread_enabled` 905– 付近）。

### 3.3 追加すべきテスト観点

`tests/test_task_store.py`（新規）:
1. create → 保存ファイルが JSON で存在し `status="pending"`, `reported=False`, `created_at` が入る。
2. `mark_done(ok=True)` → `status="done"`, `result_summary` が 200 文字クリップ。
3. `mark_done(ok=False, error="timeout")` → `status="timeout"`、`error="cancelled"` → `cancelled`、その他 → `failed`。
4. `ack(id)` → `reported=True` になり `pending_brief()` から消える。`ack("*")` で一括。
5. `pending_brief()` は pending + 未報告 done のみ、上限件数、空なら空文字列。
6. 並行 create/ack（複数スレッド）で JSON が壊れない（`_atomic_write` 経路）。
7. 再起動シミュレーション: ファイル再読込で `next_seq` が継続し id が衝突しない。`mark_stale_on_startup()` で残存 pending が `cancelled` になる。
8. 破損 JSON からの復旧（空ストアにフォールバック、例外を飲む）。

`tests/test_subagent.py` 追加:
9. `PiSubagentPool.cancel(pending_task_id)` → その item の `on_done` が `error="cancelled"` で 1 回だけ呼ばれ、`_active` が進む（次の pending が dispatch される）。
10. `cancel` 実行中のタスク → worker に `abort` が書かれ、`on_done` が `cancelled` で返る。2 重 cancel・未知 id は `False` で副作用なし。
11. `cancel` 後に `_worker_done` が来ても `on_done` が二重発火しない（`notified` フラグの既存テスト 598 と同型）。

`tests/test_server_agent.py` 追加:
12. `{"action":"submit", ...}` と `action` 省略が同一の delegation を生む（後方互換）。
13. `{"action":"cancel","task_id":"task-1"}` が delegation として採用され、`_turn_loop` で `pool.cancel("task-1")` が呼ばれ、レコードが `cancelled` になる。`task_id` 欠落・未知 id は警告のみでクラッシュしない。
14. `{"action":"ack","task_id":"task-1"}` でレコードが `reported=True`、次ターンの `_system_prompt` にその行が出なくなる。
15. `{"action":"list"}` で pool に submit されない。
16. 不正 `action` 文字列 → 警告してスキップ（`LLM_FALLBACK` 経路の既存挙動を維持）。
17. submit 完了 → `agent_task done` → `_handle_report` 発話 → レコードが `done` かつ（自動 ack する設計なら）`reported=True`。
18. `cancel` されたタスクの `on_done` が来ても自動レポートが発話されない。
19. 注入ブロックが長すぎない（件数・文字数上限）。
20. `AIZUCHI_AGENT_ENABLED=0` で注入もストア更新もされない。

### 3.4 後方互換の注意点

- **`action` は optional で `default: "submit"`**。`required` は `["task", "timeout_sec"]` のまま維持（テスト・既存プロンプト整合）。`cancel`/`ack` は `task`/`timeout_sec` を要求しないので、**検証は action ごとに分岐**させる（現行の「task 必須・timeout_sec 必須」を submit のみに適用）。
- **`delegations` の dict 形は submit 時に現行 3 キーのまま**（完全一致テスト 2 件を守る）。
- **`PiSubagentPool.submit` のシグネチャを変えない**（`FakeManager` 互換）。`task_id` 事前採番が必要なら `cancel` 側の API 追加に留める。
- `agent_task` WS の `done` メッセージにキーを足さない（完全一致テスト）。`cancelled` は新規 status として追加（クライアントは既存の else 分岐で落ちないことを確認）。
- ストアは**グローバル共有**（pool と同じ）。複数 WS セッションが同時に動くので `session_id` を記録し、注入時は全件（他セッション分も含む）でよいか要決（4.）。
- ストア読み書きで例外が出ても**会話ターンを止めない**（`try/except` で握ってログのみ。`_log_event` の `_log_warned` 方式に倣う）。
- `data/agent_tasks.json` は `data/` 配下なので git 管理外。初回起動でファイルが無くても空ストアで動くこと。
- テスト実行時に実 `data/agent_tasks.json` を汚さないため、パスは環境変数（例 `AIZUCHI_AGENT_TASK_STORE`）で差し替え可能にするか、`PYTEST_CURRENT_TEST` 時に tmp へ逃がす。

---

## 4. 未決事項・要確認事項

1. **`list` の返り値をモデルに返す経路が無い（最重要）。**
   `generate_reply_stream` は単発パスで、tool 実行後に `role:"tool"` を付けて再推論するループが無い（0.2）。したがって `action:"list"` を呼んでも、その結果をそのターンの発話に反映できない。選択肢:
   - (A) 推奨: `list` は「注入ブロックの確認用」と割り切り、実質は全件 ack のリセット操作にする。状態は毎ターンのシステムプロンプト注入で常に見えているので機能上の不足は小さい。
   - (B) tool 結果ラウンドトリップを追加（`generate_reply_stream` に 2 パス目を実装）。実装は大きいが `list` が自然に使える。音声会話なので 2 回目の LLM 呼び出しでレイテンシが増える点に注意。
   - どちらにするか要決定。
2. **ack を自動でやるか、モデルの明示呼び出しに任せるか。**
   `_handle_report` が発話に成功した時点で `reported=True` にしてしまうと、「未報告」の意味が「まだ声に出していない」だけになり、注入から自然に消える（モデルの負担ゼロ）。逆に明示 ack 方式は「報告したかどうか」をモデルが判断する余地を残すが、ack 忘れで一覧が膨らむ。**自動 ack + 明示 ack も許容**が無難か要決定。
3. **`cancel` の到達範囲。**
   `_pending`（FIFO 待ち）は Pool 側で確実に抜ける。実行中の `PiSubagent` は `abort` RPC を書いても pi CLI が即座に止まる保証は未検証（現行タイムアウト処理と同じ経路）。「中止したのに裏で PC 操作が続く」リスクをどう扱うか（例: `abort` 後 1.5s で kill する現行ロジックを流用するか、kill まで行くか）を要決定。
4. **id 形式と採番の永続化。**
   現行 `task-N` はプロセス再起動でリセット。永続ストアと併用すると id 衝突が起きる。`next_seq` を JSON に保存して継続する（`task-N` 形式維持・テスト互換）か、`uuid` ベースに変える（テスト 2 件修正）か要決定。
5. **複数 WS セッション間のスコープ。**
   pool はグローバル共有なので、注入ブロックに他セッションのタスクを出すか、`session_id` で絞るか要決定（絞る場合、`_system_prompt` に session_id を渡す必要があり、`generate_reply` / `generate_reply_stream` の署名追加＝テスト影響あり）。
6. **保持件数・TTL。**
   `MAX_TASKS`（50 案）と、完了後何時間で消すか。`data/agent_tasks.json` の肥大化は軽微だが上限は決めておくべき。
7. **`timeout` と `cancelled` の区別をユーザーにどう伝えるか。**
   レコード status は分けられるが、`_handle_report` の失敗文言は現行 `失敗（{error}）` のままで、`error="cancelled"` のときは「止めたよ」と言う方が自然。プロンプト文言の調整要否を確認。
8. **`action:"list"` を WS/UI に出すか。**
   エージェントパネルに現在のタスク一覧を常設表示する案（`static/index.html` 778 付近）。今回はスコープ外としてよいか要確認。
9. **既存の `report_q` 破棄（`_discard_reports`）との整合。**
   WS 切断で report が捨てられた場合、レコードは `done` だが `reported=False` のまま残る。次回起動時の注入で「未報告の完了」として出るのが望ましいか、破棄時に `reported=True` に落とすか要決定（前者だと「前に調べた結果」を後から報告できて便利だが、古い結果を蒸し返す可能性もある）。

---

## 5. 別件調査メモ: アバター感情連携の現状（未実装・調査のみ）

> 本書の主題（delegate_task の状態管理）とは独立した調査結果。コード変更は行っていない。

### 5.1 現状の把握

| 箇所 | 状態 |
|------|------|
| `server.py` 114–140 | アバター配信ルート `/api/chat/{persona}/avatar/manifest`（124）と `/api/chat/{persona}/avatar/files/{path}`（132）。commit `78ebe90` で実装済み。`AVATAR_DIR`（既定 `vendor/avatar`）配下を配信 |
| `static/index.html` 776–777 | WS メッセージ `{"type": "emotion", "emotion": "..."}` を受けて `avatarStage.setState({ emotion: msg.emotion })` を呼ぶ**受け口**が既にある |
| `static/avatar/avatar-stage.js` | `setState`（566–）が `emotion` を反映、`emotionExpression`（194）で `EMOTION_IDS[key] \|\| "default"` にマップして表情パーツを切り替え。`motion.js: motionForEmotion`（243）もあり |
| `server.py`（WS 送信側） | `type:"emotion"` を emit する箇所が**存在しない**（grep 0 件）。会話 LLM の tool call も `delegate_task` のみ |

- まとめると、**アバター側（Nous 互換アバター: manifest / files 配信＋WS `emotion` 受信＋表情マップ）には感情イベントを受け取る口が用意されているが、送る側（サーバ／会話 LLM 側）が未実装**。
- 現状は会話 LLM の発話に感情タグが付くのみで、サーバからアバターへ感情を流す経路、アバターを直接操作する経路は無い。
- `PLAN.md` 107–108 の Phase 3「感情・状態連携」は Phase 1/2 と切り離して別途設計・導入する方針のまま未着手。

### 5.2 提案: `set_avatar_emotion` tool call による経路

- 会話 LLM に tool call（例: `set_avatar_emotion`、引数 `{"emotion": "..."}`）を追加し、サーバからアバター側へ感情を流す経路を作るのが素直な実装ルート。
- 相乗りできる既存経路:
  - 収集: `generate_reply_stream` の `tool_calls` 収集（0.2 の `_llm_attempt_stream(..., tool_calls=collected)`）。`delegate_task` と同様に単発パスで受け、`action` 系のような「結果をモデルに返す」ラウンドトリップは不要（副作用のみ）。
  - 送信: `Session.emit`（`server.py` 921–）で WS に `{"type": "emotion", "emotion": ...}` を送る。クライアントの受け口（`index.html` 776–777）は既存なので UI 側の追加実装は基本不要。
  - 注意: 現行の tool 分岐は `fn["name"] != "delegate_task"` を `unknown tool_call ignored` で捨てる（0.2）ため、名前分岐の追加が必要。`use_tools = ... _agent_enabled()`（444）のゲート下に入るかは下記 5.3 の未決事項。
  - `delegations` の完全一致テスト（3.2）を守るため、感情 tool は `delegations` に混ぜず別リストに集めるのが安全。

### 5.3 未決事項（アバター感情連携）

1. **tool call の引数仕様。** `emotion` の文字列 enum（`avatar-stage.js` の `EMOTION_IDS` キーと一致させる。未知値は `default` 扱い）、引数の必須/任意、`default` へ戻す操作をモデルに許すか、感情の持続時間（次発話まで / 固定秒 / 明示リセットまで）、複数感情の同時指定の可否。`delegate_task` と同様に `action` 的な将来拡張（`emotion` / `reset`）を入れるかも要決。
2. **送信先エンドポイント。** 最有力は既存 WS メッセージ `type:"emotion"`（`index.html` 776–777 が受信済み）。Nous 互換アバター側に HTTP の感情 POST 口があるかは未確認で、現行 `server.py` のアバター関連ルートは manifest / files の GET のみ。HTTP 経由にする場合は新規ルート追加が必要。
3. **失敗時のフォールバック方針。** 未知の感情名・非文字列 → 警告ログを出してスキップ（`default` に落とすかは要決）。WS 未接続・emit 失敗時はログのみで会話ターンを止めない（`_log_event` の握り潰し方式に倣う）。`AIZUCHI_AGENT_ENABLED=0` のとき tool 自体を付けるか（現行 `use_tools` ゲートは delegate 用なので、感情 tool は別ゲートにするか要決）。tool call があったターンで既存の「テキスト追加 yield 打ち切り」挙動（0.2）と衝突しないようにする。
4. **複数 WS セッション・複数クライアントへの配信。** 感情は `Session` 単位の WS に emit するのが自然だが、同一 persona の他タブへも流すか要決。
5. **発話テキストの感情タグとの関係。** 現状の「発話に付く感情タグ」と tool call 由来の感情が食い違った場合の優先順位（tool call 優先か、タグ優先か）を決める必要がある。
