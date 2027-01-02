# HANDOFF: delegate_task サブエージェント拡張（最終仕様）

対象: `server.py`, `aizuchi/subagent.py`, `aizuchi/task_store.py`, `static/index.html`, `tests/test_server_agent.py`, `tests/test_subagent.py`, `tests/test_task_store.py`

## 1. delegate_task action

- `submit`（既定）: `task` + `timeout_sec`。任意で `depends_on`（先行 task id）、`retries`（0..3、未指定は env `AIZUCHI_AGENT_RETRIES` 既定 1）。
- `cancel`: `task_id` を中止。実行中は pool.cancel（pi へ abort）、完了未報告は report 破棄＋store を cancelled/ack。
- `ack`: `task_id`（`*` で全件）を報告済みに。報告発話成功時は自動 ack。
- `list`: 引数不要、ログのみ（互換）。
- `steer`: `task_id` + `task`（追加指示文）。実行中タスクの pi RPC セッションへ `{"type":"steer","message":...}` を送信。次ターン境界で反映。未実行/不在は False。WS `agent_log` に `kind:"steer"` を流し UI にも表示。効かない場合は cancel→再 submit を LLM が選べる（DELEGATE_PROMPT に明記）。
- `status`: `task_id` 任意（省略で全件）。pool.status() と task_store を統合したスナップショットを構造化テキストで返す（id, status, attempts, elapsed_s, depends_on, last_event, result/partial 先頭200字）。
- `search`: `query` 必須。task_store の task/result/error/partial と `data/agent_sessions/**` の JSONL を大文字小文字無視の部分一致検索し、id/日時/kind/前後80字スニペット最大10件を返す。
- 不正引数は既存流儀の warning を出してスキップ。`status`/`search` の結果文字列は follow-up の tool メッセージに渡して LLM の応答に反映し、WS にも `agent_log` として emit する。`depends_on` 不正は受付前に検証し、委譲せず WS エラーイベントと follow-up で通知する（受付発話を出さない）。

## 2. リトライ・部分結果

- pool.submit / delegate_task submit の `retries` は 0..3（未指定は env 既定 1）。
- `ok=False`（timeout 含む）で残試行があれば、同じ task を新しい pi セッションで再実行。各試行に `timeout_sec` を適用。cancel は再試行しない。
- 試行ごとに WS `agent_log` `kind:"retry"`（`attempt`, `max_attempts`）を流し、task_store の `attempts` を更新。最終結果に `attempts` を含める。
- 実行中の text 出力をバッファし、失敗/タイムアウト終了時は `partial_result`（最大4000字）として結果・task_store・報告プロンプトに含める（例:「タイムアウトしましたが途中経過: …」）。正常完了時は従来どおり result。

## 3. 依存関係

- `depends_on` は task_store 上で存在確認・循環チェックし、不正なら submit 拒否（エラー文字列をログ）。
- 依存先が未完了なら queued のまま待機。依存先が成功完了したら「依存先の結果（先頭2000字）」を本文先頭に付けて投入:
  `# 依存タスク <id> の結果\n...\n\n# タスク\n...`
- 依存先が失敗/タイムアウト/キャンセルなら依存側は実行せず失敗（error に理由、部分結果があれば添える）。
- 既に store 上で done の依存先は保存済み result を使って即投入。並列 max 5 と両立。

## 4. task_store スキーマ

`data/agent_tasks.json`（version 1, next_seq, tasks[]）。既存 JSON は `attempts=0`, `depends_on=""`, `partial_result=""` で後方互換。
task fields: id, session_id, goal, task, timeout_sec, status(pending/done/timeout/cancelled/failed), result_summary, result, partial_result, attempts, depends_on, last_event, error, reported, created_at, updated_at, finished_at。
`pending_brief()` は status/attempts を含む簡潔な行を返す。

## 5. Settings API と UI

- `GET /api/settings` -> `{"assistant_name": "..."}`（未保存は既定 `"ヘルタ"`）。
- `POST /api/settings` JSON `{"assistant_name": "..."}`: 1〜30文字、制御文字禁止、trim、空/不正は 400。`data/settings.json` にアトミック保存。
- UI は設定パネル（歯車）でアシスタント名を編集・保存。assistant 行ラベルとログ復元ラベルに反映（既定 "ヘルタ"、固定 "AI: " は廃止）。タブ title も更新。プロンプトやエージェントペインのラベルには入れない。
- LLM 失敗/ストリーム失敗時は assistant_text も say も出さず WS `{"type":"error","message":"応答の生成に失敗した"}` のみ emit する（`kind:"error"` は JSONL 会話ログにのみ記録）。フォールバック発話経路 `LLM_FALLBACK` は廃止。
- UI は error をトースト通知（右上固定・5秒自動消滅・複数可・role=status/aria-live・音声なし）で表示。接続エラー/マイク取得エラーもトースト併用（ログ行は残す）。
- 例外: ツールのみ実行でテキスト無し→follow-up も空のときは、最後にもう一度だけ LLM に一言を促す（固定文の保険は使わない）。それでも空なら無言で終える。結果の生テキストは読み上げない。
- レポート発話はユーザー発話中・他ターン処理中・非 listening のあいだ `report_q` に戻して待つ（`_user_voice_ts` から `REPORT_SILENCE_SEC`(既定 0.8s) 未満、`_user_holding`、`turn_q` 非空、または state が listening 以外）。LLM 失敗・空ストリーム・演技タグのみで発話できなかった場合は 1 回だけ再試行し、2 回目も失敗なら `error` を emit して ack する（未報告を残さない）。途中まで発話した後に barge-in 等で `_gen` が変わった場合は ack のみ行う（履歴には追記しない）。close/stop 中は ack のみ。dead session の未報告 finished タスクただし dead session の未報告 finished タスク（セッション close 後に完了したもの、前プロセスの残骸、別セッションの非 pending のもの）は `on_done`/`_discard_reports`・起動時 `mark_stale_on_startup`・新セッション開始時の `ack_other_sessions` で ack され、次セッションには漏れない（旧セッションの pending は `ack_other_sessions` の対象外で、完了時に旧 `on_done` が ack し結果は発話されない）。

## 6. UI タスクペイン

- attempts（試行回数）と depends_on を小さく表示。
- `agent_log` の `kind:"retry"` / `kind:"steer"` 行を表示。
- タイムアウト/失敗カードに `partial_result`（途中経過）を注記。

## 7. テスト

- `tests/test_subagent.py`: steer RPC 内容、retry 成功/上限/cancel 非再試行/env 既定、partial_result、pool status、依存待機/注入/失敗/既 done/循環・不明拒否。
- `tests/test_task_store.py`: 新フィールド後方互換、依存検証、partial 保存、snapshot/status、検索。
- `tests/test_server_agent.py`: 旧 LLM_FALLBACK テスト更新、WS 経由の steer/retry/partial/depends/unknown拒否、status/search、settings API/検証/永続化、LLM失敗時に assistant_text/say 無し＋error イベント、report 側失敗。
- 実行: `.venv/Scripts/python.exe -m pytest -q`
