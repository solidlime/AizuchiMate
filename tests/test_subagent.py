import json
import os
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from aizuchi import subagent as subagent_mod
from aizuchi.subagent import PiSubagent


FAKE_RPC = r'''
import json, os, sys, threading, time

def send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

cap = os.environ.get("FAKE_RPC_CAPTURE")
if cap:
    with open(cap, "w", encoding="utf-8") as f:
        json.dump({
            "argv": sys.argv,
            "agent_dir": os.environ.get("PI_CODING_AGENT_DIR"),
            "offline": os.environ.get("PI_OFFLINE"),
            "session_dir": os.environ.get("PI_CODING_AGENT_SESSION_DIR"),
        }, f)

marker = os.environ.get("FAKE_RPC_MARKER")
active = {"id": None, "message": None, "timer": None}
lock = threading.Lock()

def finish(message, task_id):
    send({"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "調査中"}})
    send({"type": "tool_execution_start", "toolCallId": "t1", "toolName": "web_search", "args": {"q": message}})
    send({"type": "tool_execution_end", "toolCallId": "t1", "toolName": "web_search",
          "result": {"content": [{"type": "text", "text": "検索結果"}]}, "isError": False, "durationMs": 12})
    send({"type": "message_end", "message": {"role": "assistant",
          "content": [{"type": "text", "text": "結果:" + message}]}})
    send({"type": "agent_settled", "aborted": False})
    with lock:
        active["id"] = None

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    cmd = json.loads(raw)
    typ = cmd.get("type")
    cid = cmd.get("id")
    if os.environ.get("FAKE_RPC_LOG"):
        with open(os.environ["FAKE_RPC_LOG"], "a", encoding="utf-8") as f:
            f.write(str(typ) + "\n")
    if os.environ.get("FAKE_RPC_CMDLOG"):
        with open(os.environ["FAKE_RPC_CMDLOG"], "a", encoding="utf-8") as f:
            f.write(json.dumps(cmd, ensure_ascii=False) + "\n")
    if typ == "get_state":
        send({"type": "response", "id": cid, "command": "get_state", "success": True, "data": {"sessionId": "fake"}})
    elif typ == "new_session":
        if os.environ.get("FAKE_RPC_SLOWNEW"):
            time.sleep(0.8)
        send({"type": "response", "id": cid, "command": "new_session", "success": True, "data": {"cancelled": False}})
    elif typ == "get_last_assistant_text":
        msg = active["message"] or ""
        if "slowlast" in msg:
            if marker:
                with open(marker, "a", encoding="utf-8") as f:
                    f.write("last_text_start\n")
            time.sleep(0.8)
        data = {} if "empty" in msg else {"text": "結果:" + msg}
        send({"type": "response", "id": cid, "command": "get_last_assistant_text", "success": True,
              "data": data})
    elif typ == "abort":
        if marker:
            with open(marker, "a", encoding="utf-8") as f:
                f.write("aborted\n")
        send({"type": "response", "id": cid, "command": "abort", "success": True})
        with lock:
            msg = active["message"]
        if msg and "noabortsettle" in msg:
            continue
        send({"type": "agent_settled", "aborted": True})
        with lock:
            active["id"] = None
    elif typ == "prompt":
        msg = cmd.get("message", "")
        with lock:
            active["id"] = cid
            active["message"] = msg
        if "promptfail" in msg:
            send({"type": "response", "id": cid, "command": "prompt", "success": False,
                  "error": "Model not found: invalid/model"})
            continue
        if "cancelfail" in msg:
            send({"type": "response", "id": cid, "command": "prompt", "success": True,
                  "data": {"disposition": "cancelled"}})
            continue
        if "slowlast" in msg:
            send({"type": "response", "id": cid, "command": "prompt", "success": True,
                  "data": {"disposition": "started"}})
            def later_settle(m=msg):
                time.sleep(0.7)
                send({"type": "agent_settled", "aborted": False})
                with lock:
                    active["id"] = None
            threading.Thread(target=later_settle, daemon=True).start()
            continue
        if "promptdelay" in msg:
            def later_resp(m=msg, i=cid):
                time.sleep(0.8)
                send({"type": "response", "id": i, "command": "prompt", "success": True,
                      "data": {"disposition": "started"}})
                finish(m, i)
            threading.Thread(target=later_resp, daemon=True).start()
            continue
        send({"type": "response", "id": cid, "command": "prompt", "success": True,
              "data": {"disposition": "started"}})
        if "empty" in msg:
            send({"type": "agent_settled", "aborted": False})
            with lock:
                active["id"] = None
            continue
        if "crash" in msg:
            os._exit(3)
        if "partialslow" in msg:
            send({"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "途中まで"}})
            continue
        if "slow" in msg:
            continue
        if "delay" in msg:
            def later(m=msg, i=cid):
                time.sleep(0.2)
                finish(m, i)
            threading.Thread(target=later, daemon=True).start()
        else:
            finish(msg, cid)
'''


def _write_fake(tmp_path: Path) -> Path:
    p = tmp_path / "fake_rpc.py"
    p.write_text(textwrap.dedent(FAKE_RPC), encoding="utf-8")
    return p


def _make(tmp_path, monkeypatch, **kwargs):
    fake = _write_fake(tmp_path)
    src = tmp_path / "src-agent"
    src.mkdir()
    (src / "auth.json").write_text(json.dumps({"litellm": {"key": "sk-fake-secret"}}), encoding="utf-8")
    agent_dir = tmp_path / "pi-agent"
    monkeypatch.setenv("AIZUCHI_AGENT_CMD", f'"{sys.executable}" "{fake}"')
    kw = dict(agent_dir=agent_dir, source_agent_dir=src)
    kw.update(kwargs)
    return PiSubagent(**kw)


def _wait(cond, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_prepare_agent_dir_copies_only_litellm_auth_and_no_secret_log(tmp_path, monkeypatch, caplog):
    src = tmp_path / "src"
    src.mkdir()
    models = {"providers": {"litellm": {"baseUrl": "http://nas:4000/v1"}}}
    mcp = {"mcpServers": {"mcp-hub": {"url": "http://nas:26263/mcp"}}}
    auth = {
        "litellm": {"key": "sk-litellm-SECRET-XYZ", "type": "api_key"},
        "other": {"key": "sk-other-TOP-SECRET"},
    }
    (src / "models.json").write_text(json.dumps(models), encoding="utf-8")
    (src / "mcp.json").write_text(json.dumps(mcp), encoding="utf-8")
    (src / "auth.json").write_text(json.dumps(auth), encoding="utf-8")
    dst = tmp_path / "dst"
    dst.mkdir()
    (dst / "settings.json").write_text(json.dumps({"custom": "keep"}), encoding="utf-8")
    sub = PiSubagent(agent_dir=dst, source_agent_dir=src)
    with caplog.at_level("DEBUG"):
        sub._prepare_agent_dir()
    settings = json.loads((dst / "settings.json").read_text(encoding="utf-8"))
    assert settings["defaultProvider"] == "litellm"
    assert settings["defaultModel"] == "General"
    assert settings["defaultThinkingLevel"] == "off"
    assert settings["quietStartup"] is True
    assert settings["httpIdleTimeoutMs"] == 1800000
    assert settings["custom"] == "keep"
    assert json.loads((dst / "models.json").read_text(encoding="utf-8")) == models
    assert json.loads((dst / "mcp.json").read_text(encoding="utf-8")) == mcp
    copied = json.loads((dst / "auth.json").read_text(encoding="utf-8"))
    assert copied == {"litellm": auth["litellm"]}
    assert "TOP-SECRET" not in (dst / "auth.json").read_text(encoding="utf-8")
    assert "sk-litellm-SECRET-XYZ" not in caplog.text
    assert "sk-other-TOP-SECRET" not in caplog.text


def test_default_isolated_flags_and_child_env(tmp_path, monkeypatch):
    cap = tmp_path / "capture.json"
    marker = tmp_path / "marker.txt"
    monkeypatch.setenv("FAKE_RPC_CAPTURE", str(cap))
    monkeypatch.setenv("FAKE_RPC_MARKER", str(marker))
    sub = _make(tmp_path, monkeypatch)
    try:
        assert "--agent-dir" in sub.argv
        idx = sub.argv.index("--agent-dir")
        assert sub.argv[idx + 1] == str(tmp_path / "pi-agent")
        assert "--no-extensions" not in sub.argv
        assert "--no-tools" not in sub.argv
        done = []
        sub.submit("hello", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 1)
        assert done[0]["ok"] is True
        assert done[0]["result"] == "結果:hello"
        data = json.loads(cap.read_text(encoding="utf-8"))
        assert "--agent-dir" in data["argv"]
        assert data["agent_dir"] == str(tmp_path / "pi-agent")
        assert data["offline"] == "1"
        assert data["session_dir"] == str(subagent_mod.SESSIONS_DIR)
    finally:
        sub.close()


def test_submit_events_and_done(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch)
    seen = []
    done = []
    try:
        sub.submit(
            "天気を調べて",
            on_event=lambda e: seen.append(e),
            on_done=lambda r: done.append(r),
        )
        assert _wait(lambda: len(done) == 1)
        assert done[0]["ok"] is True
        assert done[0]["result"] == "結果:天気を調べて"
        assert done[0]["task"] == "天気を調べて"
        kinds = [e["kind"] for e in seen]
        assert "text" in kinds
        assert "tool_start" in kinds
        assert "tool_end" in kinds
        assert "status" in kinds
        te = next(e for e in seen if e["kind"] == "tool_end")
        assert te["ok"] is True
        assert te["duration_ms"] == 12
        assert "検索結果" in te["summary"]
        ts = next(e for e in seen if e["kind"] == "tool_start")
        assert ts["name"] == "web_search"
        assert "天気" in str(ts["args"])
        assert all(done[0]["id"] == i for i in [done[0]["id"]])
    finally:
        sub.close()


def test_fifo_two_tasks(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch)
    done = []
    order = []
    try:
        id1 = sub.submit("delay one", on_event=lambda e: None, on_done=lambda r: (order.append("one"), done.append(r)))
        id2 = sub.submit("two", on_event=lambda e: None, on_done=lambda r: (order.append("two"), done.append(r)))
        assert id1 != id2
        assert _wait(lambda: len(done) == 2, timeout=8.0)
        assert order == ["one", "two"]
        assert [d["result"] for d in done] == ["結果:delay one", "結果:two"]
        assert all(d["ok"] for d in done)
    finally:
        sub.close()


def test_timeout_sends_abort_and_fails(tmp_path, monkeypatch):
    marker = tmp_path / "abort_marker.txt"
    monkeypatch.setenv("FAKE_RPC_MARKER", str(marker))
    sub = _make(tmp_path, monkeypatch, timeout=0.4)
    done = []
    try:
        sub.submit("slow task", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 1, timeout=6.0)
        assert done[0]["ok"] is False
        assert "timeout" in done[0]["error"].lower()
        assert _wait(lambda: marker.exists(), timeout=2.0)
        assert "aborted" in marker.read_text(encoding="utf-8")
    finally:
        sub.close()


def test_process_crash_fails_and_next_submit_restarts(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch)
    done = []
    try:
        sub.submit("crash now", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 1)
        assert done[0]["ok"] is False
        sub.submit("after restart", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 2)
        assert done[1]["ok"] is True
        assert done[1]["result"] == "結果:after restart"
    finally:
        sub.close()


def test_prompt_error_response_fails_immediately(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch, timeout=30)
    done = []
    try:
        t0 = time.time()
        sub.submit("promptfail now", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 1, timeout=3.0)
        assert done[0]["ok"] is False
        assert "prompt failed" in done[0]["error"]
        assert "invalid/model" in done[0]["error"]
        assert time.time() - t0 < 3.0

        sub.submit("cancelfail now", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 2, timeout=3.0)
        assert done[1]["ok"] is False
        assert "cancelled" in done[1]["error"]
    finally:
        sub.close()


def test_empty_response_fails(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch)
    done, events = [], []
    try:
        sub.submit(
            "empty task",
            on_event=events.append,
            on_done=lambda r: done.append(r),
        )
        assert _wait(lambda: len(done) == 1)
        assert done[0]["ok"] is False
        assert done[0]["error"] == "empty response"
        assert any(e.get("status") == "failed" for e in events)
    finally:
        sub.close()


def test_timeout_without_settle_kills_and_cleans_process(tmp_path, monkeypatch):
    marker = tmp_path / "abort_marker.txt"
    monkeypatch.setenv("FAKE_RPC_MARKER", str(marker))
    sub = _make(tmp_path, monkeypatch, timeout=0.3)
    done = []
    try:
        sub.submit("slow noabortsettle", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 1, timeout=6.0)
        assert done[0]["ok"] is False
        assert "timeout" in done[0]["error"].lower()
        assert "aborted" in marker.read_text(encoding="utf-8")
        assert sub._proc is None
        sub.submit("新タスク", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 2, timeout=6.0)
        assert done[1]["ok"] is True
        assert done[1]["result"] == "結果:新タスク"
    finally:
        sub.close()


def test_stale_reader_events_ignored_after_process_replaced(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch)
    try:
        sub.prewarm()
        old_proc = sub._proc
        assert old_proc is not None
        with sub._proc_lock:
            old_reader, old_stderr = sub._cleanup_process_locked()
        sub._join_threads(old_reader, old_stderr)
        sub._ensure_process()
        assert sub._proc is not old_proc
        sentinel = {"settled": threading.Event(), "aborted": False}
        sub._current = sentinel
        sub._handle_event({"type": "agent_settled", "aborted": False}, old_proc)
        assert not sentinel["settled"].is_set()
    finally:
        sub.close()


def test_close_stops_thread_and_process(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch)
    sub.prewarm()
    assert sub._worker is not None and sub._worker.is_alive()
    sub.close()
    assert sub._worker is None or not sub._worker.is_alive()
    assert sub._proc is None
    sub.close()


def test_prompt_response_delay_hits_task_deadline_as_timeout(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch, timeout=30)
    done = []
    t0 = time.monotonic()
    try:
        sub.submit(
            "promptdelay task",
            on_event=lambda e: None,
            on_done=done.append,
            timeout_sec=0.3,
        )
        assert _wait(lambda: len(done) == 1, timeout=3.0)
        assert time.monotonic() - t0 < 1.6
        assert done[0]["ok"] is False
        assert done[0]["error"] == "timeout"
        assert sub._proc is None
    finally:
        sub.close()


class FakeWorker:
    def __init__(self):
        self.submitted = []
        self.cancelled_ids = []
        self.prewarm_calls = 0
        self.closed = False
        self.steered = []
        self.prewarm_error: Exception | None = None
        self.prewarm_gate: threading.Event | None = None
        self.prewarm_started: threading.Event | None = None

    def cancel(self, task_id):
        self.cancelled_ids.append(task_id)
        return True

    def steer(self, task_id, message):
        self.steered.append((task_id, message))
        return True

    def submit(self, task, *, timeout_sec, on_event=None, on_done, task_id=None):
        if "submitfail" in task:
            raise RuntimeError("boom")
        self.submitted.append(
            {
                "task": task,
                "timeout_sec": timeout_sec,
                "on_event": on_event,
                "on_done": on_done,
                "id": task_id,
            }
        )
        return task_id

    def prewarm(self):
        self.prewarm_calls += 1
        if self.prewarm_started is not None:
            self.prewarm_started.set()
        if self.prewarm_gate is not None:
            self.prewarm_gate.wait(2.0)
        if self.prewarm_error is not None:
            raise self.prewarm_error

    def close(self):
        self.closed = True

    def finish(self, index=0, *, ok=True, result=None, res_id=None, error=None, partial_result=None):
        entry = self.submitted[index]
        payload = {
            "ok": ok,
            "result": "結果:" + entry["task"] if result is None else result,
            "error": ("" if ok else "failed") if error is None else error,
            "task": entry["task"],
            "id": entry["id"] if res_id is None else res_id,
        }
        if partial_result is not None:
            payload["partial_result"] = partial_result
        entry["on_done"](payload)


def _pool(max_workers=2):
    made = []
    pool = subagent_mod.PiSubagentPool(
        max_workers=max_workers,
        factory=lambda: made.append(FakeWorker()) or made[-1],
    )
    return pool, made


def test_pool_parallel_and_pending_fifo():
    pool, made = _pool(2)
    done = []
    id1 = pool.submit("one", timeout_sec=60, on_done=done.append)
    id2 = pool.submit("two", timeout_sec=60, on_done=done.append)
    id3 = pool.submit("three", timeout_sec=60, on_done=done.append)
    assert len(made) == 2
    assert [w.submitted[0]["task"] for w in made] == ["one", "two"]
    assert all(len(w.submitted) == 1 for w in made)
    assert [id1, id2, id3] == ["task-1", "task-2", "task-3"]
    assert all(w.submitted[0]["timeout_sec"] == 60.0 for w in made)

    made[0].finish(0)
    assert made[0].closed is False
    assert len(made) == 2
    assert [e["task"] for e in made[0].submitted] == ["one", "three"]
    assert len(made[1].submitted) == 1
    by_id = {d["id"]: d for d in done}
    assert by_id["task-1"]["result"] == "結果:one"

    made[1].finish(0)
    made[0].finish(1)
    deadline = time.time() + 2.0
    while time.time() < deadline and len(done) < 3:
        time.sleep(0.01)
    assert {d["id"] for d in done} == {"task-1", "task-2", "task-3"}
    assert all(d["ok"] for d in done)
    assert made[0].closed is False and made[1].closed is False
    pool.close()
    assert made[0].closed is True and made[1].closed is True


def test_pool_ids_unique_and_done_id_overridden():
    pool, made = _pool(1)
    done = []
    tid = pool.submit("x", timeout_sec=60, on_done=done.append)
    assert tid == "task-1"
    made[0].finish(0, res_id="worker-id")
    assert done[0]["id"] == "task-1"
    assert pool.submit("y", timeout_sec=60, on_done=done.append) == "task-2"
    assert len(made) == 1 and made[0].submitted[1]["task"] == "y"
    pool.close()


@pytest.mark.parametrize("raw,expected", [("0", 1), ("99", 5), ("3", 3), ("5", 5)])
def test_pool_env_concurrency(monkeypatch, raw, expected):
    monkeypatch.setenv("AIZUCHI_AGENT_CONCURRENCY", raw)
    pool = subagent_mod.PiSubagentPool(factory=FakeWorker)
    assert pool.max_workers == expected


def test_pool_env_concurrency_default(monkeypatch):
    monkeypatch.delenv("AIZUCHI_AGENT_CONCURRENCY", raising=False)
    pool = subagent_mod.PiSubagentPool(factory=FakeWorker)
    assert pool.max_workers == 5


def test_pool_close_pending_and_after_close():
    pool, made = _pool(1)
    done = []
    pool.submit("one", timeout_sec=60, on_done=done.append)
    pool.submit("two", timeout_sec=60, on_done=done.append)
    pool.submit("three", timeout_sec=60, on_done=done.append)
    pool.close()
    pool.close()
    assert {d["id"] for d in done} == {"task-1", "task-2", "task-3"}
    assert all(d["error"] == "closed" and d["ok"] is False for d in done)
    assert made[0].closed is True

    after = []
    tid = pool.submit("late", timeout_sec=60, on_done=after.append)
    assert tid == "task-4"
    assert after[0]["id"] == "task-4"
    assert after[0]["error"] == "closed"


def test_pool_no_worker_before_submit():
    pool, made = _pool(2)
    assert made == []
    assert not hasattr(pool, "prewarm")


def test_pool_reuses_idle_worker_and_closes_on_pool_close():
    pool, made = _pool(1)
    done = []
    pool.submit("x", timeout_sec=60, on_done=done.append)
    assert len(made) == 1
    made[0].finish(0)
    assert made[0].closed is False
    pool.submit("y", timeout_sec=60, on_done=done.append)
    assert len(made) == 1 and made[0].submitted[1]["task"] == "y"
    made[0].finish(1)
    assert made[0].closed is False
    assert [d["id"] for d in done] == ["task-1", "task-2"]
    pool.close()
    assert made[0].closed is True


def test_pool_submit_failure_closes_worker_and_advances_pending():
    pool, made = _pool(1)
    done = []
    pool.submit("one", timeout_sec=60, on_done=done.append)
    pool.submit("submitfail-two", timeout_sec=60, on_done=done.append)
    pool.submit("three", timeout_sec=60, on_done=done.append)
    made[0].finish(0)
    by_id = {d["id"]: d for d in done}
    assert by_id["task-2"]["ok"] is False
    assert by_id["task-2"]["error"] == "submit failed: RuntimeError"
    assert by_id["task-2"]["task"] == "submitfail-two"
    assert by_id["task-2"]["result"] == ""
    assert made[0].closed is True
    assert len(made) == 2 and made[1].submitted[0]["task"] == "three"
    made[1].finish(0)
    by_id = {d["id"]: d for d in done}
    assert by_id["task-3"]["ok"] is True
    pool.close()


def test_subagent_submit_custom_task_id(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch)
    done = []
    try:
        tid = sub.submit("hello", on_event=lambda e: None, on_done=done.append, task_id="custom-7")
        assert tid == "custom-7"
        assert _wait(lambda: len(done) == 1)
        assert done[0]["id"] == "custom-7"
        assert done[0]["result"] == "結果:hello"
    finally:
        sub.close()


def test_pool_submit_dispatches_new_worker_immediately():
    pool, made = _pool(2)
    done = []
    tid = pool.submit("x", timeout_sec=45, on_done=done.append)
    assert tid == "task-1"
    assert len(made) == 1
    assert made[0].submitted and made[0].submitted[0]["task"] == "x"
    assert made[0].submitted[0]["timeout_sec"] == 45.0
    made[0].finish(0)
    assert done and done[0]["id"] == "task-1" and done[0]["ok"] is True
    assert made[0].closed is False
    pool.close()
    assert made[0].closed is True


def test_pool_duplicate_done_callback_does_not_double_free():
    pool, made = _pool(1)
    done = []
    pool.submit("one", timeout_sec=60, on_done=done.append)
    pool.submit("two", timeout_sec=60, on_done=done.append)
    pool.submit("three", timeout_sec=60, on_done=done.append)
    made[0].finish(0)
    made[0].finish(0)
    assert len(done) == 1
    assert [s["task"] for s in made[0].submitted] == ["one", "two"]
    made[0].finish(1)
    made[0].finish(1)
    assert len(done) == 2
    assert [s["task"] for s in made[0].submitted] == ["one", "two", "three"]
    made[0].finish(2)
    assert [d["id"] for d in done] == ["task-1", "task-2", "task-3"]
    pool.close()


def test_pool_factory_exception_notifies_and_recovers():
    made = []
    calls = {"n": 0}

    def factory():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("spawn boom")
        w = FakeWorker()
        made.append(w)
        return w

    pool = subagent_mod.PiSubagentPool(max_workers=1, factory=factory)
    done = []
    tid = pool.submit("one", timeout_sec=60, on_done=done.append)
    assert tid == "task-1"
    assert len(done) == 1
    assert done[0]["id"] == "task-1"
    assert done[0]["error"] == "submit failed: RuntimeError"
    assert done[0]["ok"] is False
    tid2 = pool.submit("two", timeout_sec=60, on_done=done.append)
    assert tid2 == "task-2"
    assert made and made[0].submitted[0]["task"] == "two"
    made[0].finish(0)
    assert any(d["id"] == "task-2" and d["ok"] for d in done)


def test_pool_concurrency_limit_and_pending_progress():
    pool, made = _pool(2)
    done = []
    for t in ("one", "two", "three", "four"):
        pool.submit(t, timeout_sec=60, on_done=done.append)
    assert len(made) == 2
    assert [w.submitted[0]["task"] for w in made] == ["one", "two"]
    made[0].finish(0)
    assert len(made) == 2
    assert [s["task"] for s in made[0].submitted] == ["one", "three"]
    assert made[0].closed is False
    made[1].finish(0)
    assert len(made) == 2
    assert [s["task"] for s in made[1].submitted] == ["two", "four"]
    assert made[1].closed is False
    made[0].finish(1)
    made[1].finish(1)
    assert {d["id"] for d in done} == {"task-1", "task-2", "task-3", "task-4"}
    assert all(not w.closed for w in made)
    pool.close()
    assert all(w.closed for w in made)


def test_pool_per_task_timeout_and_pending_progress(tmp_path, monkeypatch):
    monkeypatch.setenv("AIZUCHI_AGENT_RETRIES", "0")
    log = tmp_path / "rpc.log"
    monkeypatch.setenv("FAKE_RPC_LOG", str(log))
    made = []

    def factory():
        d = tmp_path / f"w{len(made)}"
        d.mkdir()
        w = _make(d, monkeypatch, timeout=30)
        made.append(w)
        return w

    pool = subagent_mod.PiSubagentPool(max_workers=1, factory=factory)
    done = []
    try:
        pool.submit("slow task", timeout_sec=0.3, on_done=done.append)
        pool.submit("hello", timeout_sec=5, on_done=done.append)
        assert _wait(lambda: len(done) == 2, timeout=10.0)
        by_id = {d["id"]: d for d in done}
        assert by_id["task-1"]["ok"] is False
        assert "timeout" in by_id["task-1"]["error"].lower()
        assert by_id["task-2"]["ok"] is True
        assert by_id["task-2"]["result"] == "結果:hello"
        assert len(made) == 2
        assert made[0]._proc is None
        assert made[1]._closing.is_set() is False
        cmds = log.read_text(encoding="utf-8").split()
        assert cmds.count("new_session") == 2
        assert cmds.count("prompt") == 2
    finally:
        pool.close()
    assert all(w._proc is None for w in made)


def test_pool_close_submit_race_notifies_once():
    for i in range(40):
        pool, _ = _pool(2)
        counts: dict[str, int] = {}
        lock = threading.Lock()

        def on_done(res, counts=counts, lock=lock):
            with lock:
                counts[res["id"]] = counts.get(res["id"], 0) + 1

        ids = []

        def submitter():
            for j in range(5):
                ids.append(pool.submit(f"t{j}", timeout_sec=60, on_done=on_done))
                time.sleep(0)

        def closer():
            time.sleep((i % 5) * 0.0002)
            pool.close()

        a = threading.Thread(target=submitter)
        b = threading.Thread(target=closer)
        a.start()
        b.start()
        a.join(5.0)
        b.join(5.0)
        pool.close()
        deadline = time.time() + 1.0
        while time.time() < deadline and len(counts) < 5:
            time.sleep(0.005)
        assert len(ids) == 5
        assert all(counts.get(x) == 1 for x in ids), (i, ids, counts)


def test_subagent_submit_after_close_notifies_closed(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch)
    sub.close()
    done = []
    tid = sub.submit("late", on_done=done.append)
    assert tid == "task-1"
    assert done and done[0]["id"] == "task-1" and done[0]["error"] == "closed"
    assert sub._worker is None


def test_pool_on_started_called_once_at_dispatch():
    pool, made = _pool(1)
    started = []
    done = []
    pool.submit("one", timeout_sec=60, on_done=done.append, on_started=started.append)
    pool.submit("two", timeout_sec=60, on_done=done.append, on_started=started.append)
    assert started == ["task-1"]
    assert len(made) == 1
    made[0].finish(0)
    assert started == ["task-1", "task-2"]
    assert len(made) == 1 and made[0].submitted[1]["task"] == "two"
    made[0].finish(1)
    made[0].finish(1)
    assert started == ["task-1", "task-2"]
    assert {d["id"] for d in done} == {"task-1", "task-2"}
    pool.close()


def test_pool_on_started_not_called_for_closed_pending():
    pool, made = _pool(1)
    started = []
    done = []
    pool.submit("one", timeout_sec=60, on_done=done.append, on_started=started.append)
    pool.submit("two", timeout_sec=60, on_done=done.append, on_started=started.append)
    pool.close()
    assert started == ["task-1"]
    assert {d["id"] for d in done} == {"task-1", "task-2"}
    assert all(d["error"] == "closed" for d in done)


def test_timeout_before_prompt_does_not_wait_abort_grace(tmp_path, monkeypatch):
    marker = tmp_path / "abort_marker.txt"
    monkeypatch.setenv("FAKE_RPC_SLOWNEW", "1")
    monkeypatch.setenv("FAKE_RPC_MARKER", str(marker))
    sub = _make(tmp_path, monkeypatch)
    done = []
    t0 = time.monotonic()
    try:
        sub.submit(
            "new_session consumes deadline",
            on_event=lambda e: None,
            on_done=done.append,
            timeout_sec=0.2,
        )
        assert _wait(lambda: len(done) == 1, timeout=2.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert done[0]["ok"] is False
        assert done[0]["error"] == "timeout"
        assert not marker.exists() or marker.read_text(encoding="utf-8") == ""
        assert sub._proc is None
    finally:
        sub.close()


def test_cleanup_rpc_past_deadline_reports_timeout(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch)
    done = []
    t0 = time.monotonic()
    try:
        sub.submit(
            "slowlast task",
            on_event=lambda e: None,
            on_done=done.append,
            timeout_sec=1.0,
        )
        assert _wait(lambda: len(done) == 1, timeout=3.0)
        assert time.monotonic() - t0 < 2.0
        assert done[0]["ok"] is False
        assert done[0]["error"] == "timeout"
        assert sub._proc is None
    finally:
        sub.close()

def test_pool_cancel_pending_notifies_once_and_skips_to_next():
    pool, made = _pool(1)
    done = []
    pool.submit("one", timeout_sec=60, on_done=done.append)
    pool.submit("two", timeout_sec=60, on_done=done.append)
    pool.submit("three", timeout_sec=60, on_done=done.append)
    assert pool.cancel("task-2") is True
    assert done == [
        {"id": "task-2", "ok": False, "result": "", "error": "cancelled", "task": "two", "attempts": 0}
    ]
    assert pool.cancel("task-2") is False
    assert len(done) == 1
    assert made[0].submitted[0]["task"] == "one"
    made[0].finish(0)
    assert [s["task"] for s in made[0].submitted] == ["one", "three"]
    made[0].finish(1)
    assert {d["id"] for d in done} == {"task-1", "task-2", "task-3"}
    assert all(d["ok"] for d in done if d["id"] != "task-2")
    pool.close()


def test_pool_cancel_unknown_and_double_returns_false():
    pool, made = _pool(1)
    done = []
    pool.submit("one", timeout_sec=60, on_done=done.append)
    assert pool.cancel("nope") is False
    assert pool.cancel("task-1") is True
    assert pool.cancel("task-1") is False
    assert made[0].cancelled_ids == ["task-1"]
    made[0].finish(0, ok=False, error="cancelled")
    assert made[0].closed is True
    assert done[0]["error"] == "cancelled"
    assert pool.cancel("task-1") is False
    assert len(done) == 1
    pool.close()


def test_pool_active_cancel_writes_abort_and_closes_worker(tmp_path, monkeypatch):
    marker = tmp_path / "abort_marker.txt"
    monkeypatch.setenv("FAKE_RPC_MARKER", str(marker))
    made = []

    def factory():
        d = tmp_path / f"w{len(made)}"
        d.mkdir()
        w = _make(d, monkeypatch, timeout=30)
        made.append(w)
        return w

    pool = subagent_mod.PiSubagentPool(max_workers=1, factory=factory)
    done, events = [], []
    try:
        pool.submit("slow task", timeout_sec=30, on_done=done.append, on_event=events.append)
        assert _wait(lambda: any(e.get("status") == "started" for e in events), timeout=5.0)
        assert pool.cancel("task-1") is True
        assert pool.cancel("task-1") is False
        assert _wait(lambda: len(done) == 1, timeout=5.0)
        assert len(done) == 1
        assert done[0]["ok"] is False
        assert done[0]["error"] == "cancelled"
        assert _wait(lambda: marker.exists(), timeout=2.0)
        assert "aborted" in marker.read_text(encoding="utf-8")
        assert made[0]._closing.is_set() is True
    finally:
        pool.close()


def test_subagent_cancel_during_final_text_rpc_returns_cancelled(tmp_path, monkeypatch):
    marker = tmp_path / "last_text.txt"
    monkeypatch.setenv("FAKE_RPC_MARKER", str(marker))
    sub = _make(tmp_path, monkeypatch, timeout=30)
    done = []
    try:
        tid = sub.submit("slowlast task", on_event=lambda e: None, on_done=done.append)
        assert _wait(
            lambda: marker.exists() and "last_text_start" in marker.read_text(encoding="utf-8"),
            timeout=5.0,
        )
        assert sub.cancel(tid) is True
        assert _wait(lambda: len(done) == 1, timeout=5.0)
        assert done[0]["ok"] is False
        assert done[0]["error"] == "cancelled"
    finally:
        sub.close()


def test_pool_reuses_idle_worker_without_new_session(tmp_path, monkeypatch):
    log = tmp_path / "rpc.log"
    monkeypatch.setenv("FAKE_RPC_LOG", str(log))
    made = []

    def factory():
        d = tmp_path / f"w{len(made)}"
        d.mkdir()
        w = _make(d, monkeypatch, timeout=30)
        made.append(w)
        return w

    pool = subagent_mod.PiSubagentPool(max_workers=1, factory=factory)
    done = []
    try:
        pool.submit("one", timeout_sec=5, on_done=done.append)
        assert _wait(lambda: len(done) == 1)
        pool.submit("two", timeout_sec=5, on_done=done.append)
        assert _wait(lambda: len(done) == 2)
        assert len(made) == 1
        assert [d["result"] for d in done] == ["結果:one", "結果:two"]
        cmds = log.read_text(encoding="utf-8").split()
        assert cmds.count("new_session") == 1
        assert cmds.count("prompt") == 2
        assert made[0]._proc is not None
    finally:
        pool.close()
    assert made[0]._proc is None


def test_subagent_reuses_session_across_tasks(tmp_path, monkeypatch):
    log = tmp_path / "rpc.log"
    monkeypatch.setenv("FAKE_RPC_LOG", str(log))
    sub = _make(tmp_path, monkeypatch)
    done = []
    try:
        sub.submit("first", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 1)
        proc = sub._proc
        sub.submit("second", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 2)
        assert sub._proc is proc
        cmds = log.read_text(encoding="utf-8").split()
        assert cmds.count("new_session") == 1
        assert cmds.count("prompt") == 2
    finally:
        sub.close()


def test_subagent_reuse_session_disabled_sends_new_session_each_task(tmp_path, monkeypatch):
    log = tmp_path / "rpc.log"
    monkeypatch.setenv("FAKE_RPC_LOG", str(log))
    monkeypatch.setenv("AIZUCHI_AGENT_REUSE_SESSION", "0")
    sub = _make(tmp_path, monkeypatch)
    done = []
    try:
        sub.submit("first", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 1)
        sub.submit("second", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 2)
        cmds = log.read_text(encoding="utf-8").split()
        assert cmds.count("new_session") == 2
        assert cmds.count("prompt") == 2
    finally:
        sub.close()


def test_pool_failed_task_discards_worker(monkeypatch):
    monkeypatch.setenv("AIZUCHI_AGENT_RETRIES", "0")
    pool, made = _pool(1)
    done = []
    pool.submit("one", timeout_sec=60, on_done=done.append)
    made[0].finish(0, ok=False, error="timeout")
    assert made[0].closed is True
    pool.submit("two", timeout_sec=60, on_done=done.append)
    assert len(made) == 2 and made[1].submitted[0]["task"] == "two"
    made[1].finish(0)
    assert done[-1]["ok"] is True
    pool.close()


def test_pool_submit_explicit_task_id_advances_counter():
    pool, made = _pool(1)
    done = []
    assert pool.submit("x", timeout_sec=60, on_done=done.append, task_id="task-7") == "task-7"
    assert pool.submit("y", timeout_sec=60, on_done=done.append) == "task-8"
    made[0].finish(0)
    assert made[0].submitted[1]["id"] == "task-8"
    made[0].finish(1)
    pool.close()


def test_pool_idle_ttl_prunes_expired_workers(monkeypatch):
    monkeypatch.setenv("AIZUCHI_AGENT_IDLE_TTL_SEC", "0.05")
    clock = {"t": 1000.0}
    monkeypatch.setattr(subagent_mod.time, "monotonic", lambda: clock["t"])
    pool, made = _pool(1)
    done = []
    pool.submit("one", timeout_sec=60, on_done=done.append)
    made[0].finish(0)
    assert made[0].closed is False
    clock["t"] += 0.2
    pool.submit("two", timeout_sec=60, on_done=done.append)
    assert made[0].closed is True
    assert len(made) == 2 and made[1].submitted[0]["task"] == "two"
    pool.close()
    assert made[1].closed is True


def test_pool_idle_ttl_zero_disables_prune(monkeypatch):
    monkeypatch.setenv("AIZUCHI_AGENT_IDLE_TTL_SEC", "0")
    clock = {"t": 1000.0}
    monkeypatch.setattr(subagent_mod.time, "monotonic", lambda: clock["t"])
    pool, made = _pool(1)
    done = []
    pool.submit("one", timeout_sec=60, on_done=done.append)
    made[0].finish(0)
    clock["t"] += 100.0
    pool.submit("two", timeout_sec=60, on_done=done.append)
    assert len(made) == 1 and made[0].submitted[1]["task"] == "two"
    pool.close()


def test_pool_close_closes_idle_workers():
    pool, made = _pool(1)
    done = []
    pool.submit("x", timeout_sec=60, on_done=done.append)
    made[0].finish(0)
    assert made[0].closed is False
    pool.close()
    assert made[0].closed is True


def test_subagent_cancel_before_finish_forced_cancelled_and_no_double_done(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch, timeout=30)
    done = []
    cancel_results = []
    orig_finish = sub._finish

    def racing_finish(task, ok, result, error):
        if ok:
            cancel_results.append(sub.cancel(task["id"]))
        orig_finish(task, ok, result, error)

    sub._finish = racing_finish
    try:
        tid = sub.submit("two", on_event=lambda e: None, on_done=done.append)
        assert _wait(lambda: len(done) == 1, timeout=5.0)
        assert cancel_results == [True]
        assert done[0]["ok"] is False
        assert done[0]["error"] == "cancelled"
        assert sub.cancel(tid) is False
        assert len(done) == 1
    finally:
        sub.close()


def test_pool_cancel_in_on_started_is_cancelled_and_not_reported_ok():
    made = []

    class StrictWorker(FakeWorker):
        def cancel(self, task_id):
            self.cancelled_ids.append(task_id)
            return any(s["id"] == task_id for s in self.submitted)

    pool = subagent_mod.PiSubagentPool(
        max_workers=1, factory=lambda: made.append(StrictWorker()) or made[-1]
    )
    done = []
    cancel_results = []

    def on_started(tid):
        cancel_results.append(pool.cancel(tid))

    try:
        pool.submit("one", timeout_sec=60, on_done=done.append, on_started=on_started)
        assert cancel_results == [True]
        assert made[0].cancelled_ids == ["task-1"]
        made[0].finish(0, ok=False, error="cancelled")
        assert len(done) == 1
        assert done[0]["ok"] is False
        assert done[0]["error"] == "cancelled"
        assert pool.cancel("task-1") is False
        assert len(done) == 1
    finally:
        pool.close()


# --- kanban #19 additions -------------------------------------------------

def test_subagent_steer_writes_rpc_and_rejects_noncurrent(tmp_path, monkeypatch):
    cmdlog = tmp_path / "cmds.jsonl"
    monkeypatch.setenv("FAKE_RPC_CMDLOG", str(cmdlog))
    sub = _make(tmp_path, monkeypatch, timeout=30)
    done = []
    try:
        assert sub.steer("task-1", "x") is False
        sub.submit("slow task", on_event=lambda e: None, on_done=done.append, task_id="t1")
        assert _wait(lambda: cmdlog.exists() and any("prompt" in line for line in cmdlog.read_text(encoding="utf-8").splitlines()))
        assert sub.steer("other", "x") is False
        assert sub.steer("t1", "追加で調べて") is True
        deadline = time.time() + 2.0
        while time.time() < deadline:
            lines = cmdlog.read_text(encoding="utf-8").splitlines()
            steered = [json.loads(x) for x in lines if '"steer"' in x]
            if steered:
                break
            time.sleep(0.02)
        assert steered == [{"type": "steer", "message": "追加で調べて"}]
        sub.cancel("t1")
        assert _wait(lambda: len(done) == 1)
        assert sub.steer("t1", "late") is False
    finally:
        sub.close()


def test_subagent_timeout_includes_partial_result(tmp_path, monkeypatch):
    sub = _make(tmp_path, monkeypatch, timeout=30)
    done = []
    try:
        sub.submit("partialslow task", on_event=lambda e: None, on_done=done.append, timeout_sec=0.4)
        assert _wait(lambda: len(done) == 1, timeout=5.0)
        assert done[0]["ok"] is False
        assert "timeout" in done[0]["error"]
        assert done[0]["partial_result"] == "途中まで"
    finally:
        sub.close()


def test_pool_steer_active_and_missing():
    pool, made = _pool(1)
    done = []
    assert pool.steer("task-1", "x") is False
    pool.submit("one", timeout_sec=60, on_done=done.append)
    assert pool.steer("task-1", "追加") is True
    assert made[0].steered == [("task-1", "追加")]
    assert pool.steer("task-999", "x") is False
    pool.close()


def test_pool_status_reports_live_states_and_last_event():
    pool, made = _pool(1)
    done = []
    pool.submit("one", timeout_sec=60, on_done=done.append)
    pool.submit("two", timeout_sec=60, on_done=done.append)
    st = {x["id"]: x for x in pool.status()}
    assert st["task-1"]["state"] == "running"
    assert st["task-1"]["attempts"] == 1
    assert st["task-1"]["elapsed_s"] >= 0
    assert st["task-2"]["state"] == "queued"
    made[0].submitted[0]["on_event"]({"kind": "text", "delta": "hi there"})
    st = {x["id"]: x for x in pool.status()}
    assert "hi there" in st["task-1"]["last_event"]
    made[0].finish(0)
    st = {x["id"]: x for x in pool.status()}
    assert "task-1" not in st and st["task-2"]["state"] == "running"
    pool.close()


def test_pool_retry_failure_then_success_new_worker_and_events():
    pool, made = _pool(1)
    done, events = [], []
    tid = pool.submit(
        "t", timeout_sec=60, retries=1,
        on_event=events.append, on_done=done.append,
    )
    assert len(made) == 1
    made[0].finish(0, ok=False, result="", error="timeout")
    assert done == []
    assert len(made) == 2 and made[0].closed is True
    assert made[1].submitted[0]["task"] == "t"
    retries = [e for e in events if e.get("kind") == "retry"]
    assert retries == [{"kind": "retry", "attempt": 2, "max_attempts": 2}]
    made[1].finish(0)
    assert len(done) == 1
    assert done[0]["id"] == tid
    assert done[0]["ok"] is True
    assert done[0]["attempts"] == 2
    pool.close()


def test_pool_retry_limit_exhausted():
    pool, made = _pool(1)
    done, events = [], []
    pool.submit("t", timeout_sec=60, retries=1, on_event=events.append, on_done=done.append)
    made[0].finish(0, ok=False, result="", error="boom")
    made[1].finish(0, ok=False, result="", error="boom2")
    assert len(made) == 2
    assert len(done) == 1
    assert done[0]["ok"] is False
    assert done[0]["attempts"] == 2
    assert len([e for e in events if e.get("kind") == "retry"]) == 1
    pool.close()


def test_pool_cancel_not_retried():
    pool, made = _pool(1)
    done = []
    pool.submit("t", timeout_sec=60, retries=3, on_done=done.append)
    assert pool.cancel("task-1") is True
    made[0].finish(0, ok=False, result="", error="cancelled")
    assert len(made) == 1
    assert len(done) == 1 and done[0]["error"] == "cancelled"
    assert done[0]["attempts"] == 1
    pool.close()


def test_pool_retries_env_default(monkeypatch):
    monkeypatch.setenv("AIZUCHI_AGENT_RETRIES", "0")
    pool, made = _pool(1)
    done = []
    pool.submit("t", timeout_sec=60, on_done=done.append)
    made[0].finish(0, ok=False, result="", error="timeout")
    assert len(made) == 1 and len(done) == 1 and done[0]["attempts"] == 1
    pool.close()
    monkeypatch.setenv("AIZUCHI_AGENT_RETRIES", "99")
    pool2, made2 = _pool(1)
    done2 = []
    pool2.submit("t2", timeout_sec=60, on_done=done2.append)
    made2[0].finish(0, ok=False, result="", error="boom")
    assert len(made2) == 2
    made2[1].finish(0, ok=False, result="", error="boom")
    assert len(made2) == 3
    made2[2].finish(0, ok=False, result="", error="boom")
    assert len(made2) == 4
    made2[3].finish(0, ok=True)
    assert done2 and done2[0]["attempts"] == 4
    pool2.close()

def test_pool_dependency_waits_and_injects_result():
    pool, made = _pool(1)
    recs = {}
    done = []

    def on_done(res):
        done.append(res)
        recs[res["id"]] = {
            "status": "done" if res["ok"] else "failed",
            "result": res["result"],
            "partial_result": res.get("partial_result", ""),
            "error": res["error"],
        }

    recs["dep"] = {"status": "pending", "result": "", "partial_result": "", "error": ""}
    resolver = lambda dep: recs.get(dep)
    pool.submit("dep task", timeout_sec=60, on_done=on_done, task_id="dep")
    pool.submit("child task", timeout_sec=60, on_done=on_done, task_id="child",
                depends_on="dep", dep_resolver=resolver)
    assert len(made) == 1
    assert made[0].submitted[0]["task"] == "dep task"
    made[0].finish(0, result="DEP-RESULT")
    assert len(made[0].submitted) == 2
    assert made[0].submitted[1]["task"] == "# 依存タスク dep の結果\nDEP-RESULT\n\n# タスク\nchild task"
    made[0].finish(1, result="child ok")
    assert {r["id"] for r in done} == {"dep", "child"}
    pool.close()


def test_pool_dependency_failed_marks_child_failed_with_partial():
    pool, made = _pool(1)
    recs = {}
    done = {}

    def on_done(res):
        done[res["id"]] = res
        recs[res["id"]] = {
            "status": "failed",
            "result": "",
            "partial_result": res.get("partial_result", ""),
            "error": res["error"],
        }

    recs["dep"] = {"status": "pending", "result": "", "partial_result": "", "error": ""}
    pool.submit("dep", timeout_sec=60, on_done=on_done, task_id="dep", retries=0)
    pool.submit("child", timeout_sec=60, on_done=on_done, task_id="child",
                depends_on="dep", dep_resolver=lambda d: recs.get(d))
    made[0].finish(0, ok=False, result="", error="timeout", partial_result="途中結果")
    assert len(made[0].submitted) == 1
    assert "child" in done
    assert done["child"]["ok"] is False
    assert "dep" in done["child"]["error"]
    assert "途中結果" in done["child"]["error"]
    assert done["child"]["partial_result"] == "途中結果"
    assert done["child"]["attempts"] == 0
    pool.close()


def test_pool_dependency_already_done_injects_immediately():
    pool, made = _pool(1)
    done = []
    recs = {"dep": {"status": "done", "result": "既存結果", "partial_result": "", "error": ""}}
    pool.submit("child", timeout_sec=60, on_done=done.append, task_id="child",
                depends_on="dep", dep_resolver=lambda d: recs.get(d))
    assert made[0].submitted[0]["task"] == "# 依存タスク dep の結果\n既存結果\n\n# タスク\nchild"
    made[0].finish(0)
    assert done[0]["ok"] is True
    pool.close()


def test_event_summary_retry_and_partial_buffer_capped(tmp_path, monkeypatch):
    assert subagent_mod._event_summary(
        {"kind": "retry", "attempt": 2, "max_attempts": 3}
    ) == "retry: attempt=2/3"
    sub = PiSubagent(agent_dir=tmp_path / "agent", source_agent_dir=tmp_path / "src")
    events = []
    task = {"task_id": "t1", "on_event": events.append, "partial": "x" * 3990}
    sub._current = task
    for delta in ("a" * 20, "b" * 20):
        sub._handle_event(
            {
                "type": "message_update",
                "assistantMessageEvent": {"type": "text_delta", "delta": delta},
            },
            None,
        )
    assert len(task["partial"]) == 4000
    assert task["partial"].startswith("x" * 3990 + "a" * 10)
    assert len(events) == 2


def test_pool_retry_updates_last_event_summary():
    pool, made = _pool(1)
    done = []
    pool.submit("t", timeout_sec=60, retries=1, on_done=done.append)
    made[0].finish(0, ok=False, result="", error="timeout")
    st = {x["id"]: x for x in pool.status()}
    assert st["task-1"]["state"] == "running"
    assert st["task-1"]["last_event"] == "retry: attempt=2/2"
    made[1].finish(0)
    pool.close()
