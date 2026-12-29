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
    if typ == "get_state":
        send({"type": "response", "id": cid, "command": "get_state", "success": True, "data": {"sessionId": "fake"}})
    elif typ == "new_session":
        send({"type": "response", "id": cid, "command": "new_session", "success": True, "data": {"cancelled": False}})
    elif typ == "get_last_assistant_text":
        msg = active["message"] or ""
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
        send({"type": "response", "id": cid, "command": "prompt", "success": True,
              "data": {"disposition": "started"}})
        if "empty" in msg:
            send({"type": "agent_settled", "aborted": False})
            with lock:
                active["id"] = None
            continue
        if "crash" in msg:
            os._exit(3)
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
