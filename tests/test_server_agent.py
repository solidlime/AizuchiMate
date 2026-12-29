import json
import threading
import time

import numpy as np
from fastapi.testclient import TestClient

import server
from aizuchi.audio import float32_to_pcm16


class FakeStreamResp:
    def __init__(self, lines, status=200):
        self.status_code = status
        self._lines = lines
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        return False

    def iter_lines(self):
        for line in self._lines:
            yield line


def _sse(obj):
    return "data: " + json.dumps(obj, ensure_ascii=False)


def _chunk(delta):
    return _sse({"choices": [{"delta": delta}]})


def _auth(tmp_path, monkeypatch):
    p = tmp_path / "auth.json"
    p.write_text(json.dumps({"litellm": {"key": "sk-test-do-not-log"}}), encoding="utf-8")
    monkeypatch.setattr(server, "AUTH_PATH", p)
    monkeypatch.setenv("AIZUCHI_NOUS_JSON", str(tmp_path / "no-nous.json"))
    server.nous.clear_cache()
    monkeypatch.delenv("AIZUCHI_LLM_MODEL", raising=False)
    monkeypatch.delenv("AZUCHI_LLM_MODEL", raising=False)
    monkeypatch.setenv("AIZUCHI_AGENT_ENABLED", "1")


def _tool_lines(preface=None, include_after=False):
    lines = []
    if preface:
        for ch in preface:
            lines.append(_chunk({"content": ch}))
    lines.append(
        _chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "function": {"name": "delegate_task", "arguments": "{\"ta"},
                    }
                ]
            }
        )
    )
    lines.append(
        _chunk(
            {
                "tool_calls": [
                    {"index": 0, "function": {"arguments": "sk\":\"東京の天気\"}"}}
                ]
            }
        )
    )
    if include_after:
        lines.append(_chunk({"content": "余計な文。"}))
    lines.append("data: [DONE]")
    return lines


def _content_lines(text):
    lines = [_chunk({"content": ch}) for ch in text]
    lines.append("data: [DONE]")
    return lines


class FakeBcEngine:
    def feed(self, samples):
        pass

    def poll(self):
        return []

    def close(self):
        pass


class FakeManager:
    def __init__(self):
        self.submissions = []
        self.prewarmed = False
        self.closed = False

    def submit(self, task, *, on_event, on_done):
        tid = f"task-{len(self.submissions) + 1}"
        self.submissions.append({"id": tid, "task": task, "on_event": on_event, "on_done": on_done})
        return tid

    def prewarm(self):
        self.prewarmed = True

    def close(self):
        self.closed = True


def _setup_ws(monkeypatch, fake_mgr, stream_handler):
    monkeypatch.setattr(server, "create_bc_engine", lambda: FakeBcEngine())
    monkeypatch.setattr(server, "transcribe", lambda audio: "明日の東京の天気を調べて")
    monkeypatch.setattr(
        server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav"
    )
    monkeypatch.setattr(server, "_get_subagent", lambda: fake_mgr)
    calls = []

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        calls.append(json.get("messages", []))
        return FakeStreamResp(stream_handler(json))

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    return calls


def _send_utterance(ws):
    loud = float32_to_pcm16(np.full(640, 0.2, dtype=np.float32))
    silence = float32_to_pcm16(np.zeros(640, dtype=np.float32))
    for _ in range(10):
        ws.send_bytes(loud)
    for _ in range(21):
        ws.send_bytes(silence)


def _recv_until(ws, pred, limit=80):
    seen = []
    for _ in range(limit):
        msg = ws.receive_json()
        seen.append(msg)
        if pred(msg):
            return seen
    raise AssertionError(f"not received; seen={seen}")


def test_system_prompt_mentions_delegate_task():
    assert "delegate_task" in server._system_prompt("テスト")


def test_stream_collects_delegation_and_suppresses_trailing_content(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    calls = []

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        calls.append(json)
        return FakeStreamResp(_tool_lines(preface="ちょっと調べてくるね。", include_after=True))

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    delegations = []
    out = list(server.generate_reply_stream([], "調べて", delegations=delegations))
    assert out == ["ちょっと調べてくるね。"]
    assert delegations == [{"name": "delegate_task", "task": "東京の天気"}]
    assert calls[0]["tools"][0]["function"]["name"] == "delegate_task"
    assert calls[0]["tool_choice"] == "auto"
    assert len(calls) == 1


def test_stream_disabled_agent_does_not_attach_tools(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setenv("AIZUCHI_AGENT_ENABLED", "0")
    calls = []

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        calls.append(json)
        return FakeStreamResp(_content_lines("やあ。"))

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    delegations = []
    out = list(server.generate_reply_stream([], "こんにちは", delegations=delegations))
    assert out == ["やあ。"]
    assert delegations == []
    assert "tools" not in calls[0]
    assert "tool_choice" not in calls[0]


def test_ws_zero_content_tool_call_speaks_fallback_and_submits(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    _setup_ws(monkeypatch, fake_mgr, lambda req: _tool_lines(preface=None))
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(ws, lambda m: m.get("type") == "agent_task")
        says = [m for m in seen if m.get("type") == "say"]
        assert [s["text"] for s in says] == ["ちょっと調べてくるね。"]
        assistant = [m for m in seen if m.get("type") == "assistant_text"]
        assert assistant == [{"type": "assistant_text", "text": "ちょっと調べてくるね。"}]
        started = seen[-1]
        assert started == {
            "type": "agent_task",
            "id": "task-1",
            "status": "started",
            "goal": "東京の天気",
        }
        assert len(fake_mgr.submissions) == 1
        assert fake_mgr.submissions[0]["task"] == "東京の天気"
        sess = server._current
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with sess._state_lock:
                if len(sess.history) >= 2:
                    break
            time.sleep(0.02)
        with sess._state_lock:
            hist = list(sess.history)
        assert hist[-2:] == [
            {"role": "user", "content": "明日の東京の天気を調べて"},
            {"role": "assistant", "content": "ちょっと調べてくるね。"},
        ]


def test_ws_auto_report_after_done(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()

    def handler(req):
        last = req["messages"][-1]["content"]
        if last.startswith("（システム通知："):
            return _content_lines("調べた結果、東京は晴れだったよ。")
        return _tool_lines(preface="ちょっと調べてくるね。")

    _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started")
        assert len(fake_mgr.submissions) == 1
        sub = fake_mgr.submissions[0]
        ws.send_json({"type": "playback_done"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}

        sub["on_event"]({"kind": "text", "delta": "調査中"})
        sub["on_event"]({"kind": "tool_start", "name": "web_search", "args": "東京 天気"})
        sub["on_event"]({"kind": "tool_end", "name": "web_search", "ok": True, "duration_ms": 120, "summary": "晴れ"})
        logs = [ws.receive_json() for _ in range(3)]
        assert all(m["type"] == "agent_log" and m["id"] == "task-1" for m in logs)
        assert [m["kind"] for m in logs] == ["text", "tool_start", "tool_end"]

        sub["on_done"]({"ok": True, "result": "東京は晴れ", "error": "", "task": sub["task"], "id": "task-1"})
        seen = _recv_until(ws, lambda m: m.get("type") == "say")
        assert seen[0] == {
            "type": "agent_task",
            "id": "task-1",
            "status": "done",
            "goal": "東京の天気",
            "result": "東京は晴れ",
        }
        assert {"type": "assistant_text", "text": "調べた結果、東京は晴れだったよ。"} in seen
        says = [m for m in seen if m.get("type") == "say"]
        assert says[-1]["text"] == "調べた結果、東京は晴れだったよ。"
        assert "vad_silence_ms" not in says[-1]["timings"]
        assert "stt_ms" not in says[-1]["timings"]

        sess = server._current
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with sess._state_lock:
                if len(sess.history) >= 4:
                    break
            time.sleep(0.02)
        with sess._state_lock:
            hist = list(sess.history)
        assert hist[-2:] == [
            {"role": "user", "content": "（システム通知：サブエージェントの結果が届いた）"},
            {"role": "assistant", "content": "調べた結果、東京は晴れだったよ。"},
        ]
        ws.send_json({"type": "playback_done"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}


def test_ws_report_waits_until_listening(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    calls = []

    def handler(req):
        calls.append(req["messages"][-1]["content"])
        last = req["messages"][-1]["content"]
        if last.startswith("（システム通知："):
            return _content_lines("レポートです。")
        return _tool_lines(preface="ちょっと調べてくるね。")

    _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(ws, lambda m: m.get("type") == "agent_task")
        sub = fake_mgr.submissions[0]
        sub["on_done"]({"ok": True, "result": "結果", "error": "", "task": sub["task"], "id": "task-1"})
        time.sleep(0.35)
        assert not any(c.startswith("（システム通知：") for c in calls)
        sess = server._current
        with sess._state_lock:
            assert sess.state == "speaking"
        ws.send_json({"type": "playback_done"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        seen = _recv_until(ws, lambda m: m.get("type") == "say")
        says = [m for m in seen if m.get("type") == "say"]
        assert says[-1]["text"] == "レポートです。"
        assert any(c.startswith("（システム通知：") for c in calls)


def test_report_failure_prompt_asks_apology(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    calls = []

    def handler(req):
        calls.append(req["messages"][-1]["content"])
        return _content_lines("ごめん、調べられなかった。")

    _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        sess = server._current
        sess.report_q.put({"id": "task-x", "goal": "調べ物", "ok": False, "result": "", "error": "timeout", "task": "調べ物"})
        seen = _recv_until(ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "done")
        done = seen[-1]
        assert done["result"] == "失敗（timeout）"
        _recv_until(ws, lambda m: m.get("type") == "say")
        assert any("失敗（timeout）" in c and "詫び" in c for c in calls)


def test_invalid_delegate_tool_call_falls_back_to_speech(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        return FakeStreamResp(
            [
                _chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_bad",
                                "function": {"name": "delegate_task", "arguments": "{not-json"},
                            }
                        ]
                    }
                ),
                "data: [DONE]",
            ]
        )

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    delegations = []
    out = list(server.generate_reply_stream([], "調べて", delegations=delegations))
    assert out == [server.LLM_FALLBACK]
    assert delegations == []


def test_unknown_tool_call_name_falls_back_to_speech(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        return FakeStreamResp(
            [
                _chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_x",
                                "function": {"name": "something_else", "arguments": "{}"},
                            }
                        ]
                    }
                ),
                "data: [DONE]",
            ]
        )

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    delegations = []
    out = list(server.generate_reply_stream([], "調べて", delegations=delegations))
    assert out == [server.LLM_FALLBACK]
    assert delegations == []


def test_multiple_delegations_are_parsed_and_submitted(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()

    def handler(req):
        return [
            _chunk({"content": "ちょっと調べてくるね。"}),
            _chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_a",
                            "function": {"name": "delegate_task", "arguments": '{"task":"東京の天気"}'},
                        }
                    ]
                }
            ),
            _chunk(
                {
                    "tool_calls": [
                        {
                            "index": 1,
                            "id": "call_b",
                            "function": {"name": "delegate_task", "arguments": '{"task":"大阪の天気"}'},
                        }
                    ]
                }
            ),
            "data: [DONE]",
        ]

    _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        started = []
        deadline = time.time() + 4.0
        while time.time() < deadline and len(started) < 2:
            msg = ws.receive_json()
            if msg.get("type") == "agent_task" and msg.get("status") == "started":
                started.append(msg)
        assert [m["goal"] for m in started] == ["東京の天気", "大阪の天気"]
        assert [s["task"] for s in fake_mgr.submissions] == ["東京の天気", "大阪の天気"]


def test_stale_agent_callbacks_ignored_after_stop_start(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    _setup_ws(monkeypatch, fake_mgr, lambda req: _tool_lines(preface="ちょっと調べてくるね。"))
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(ws, lambda m: m.get("type") == "agent_task")
        sub = fake_mgr.submissions[0]
        sess = server._current
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "state", "value": "idle"}
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        emitted = []
        monkeypatch.setattr(sess, "emit", lambda msg, log=True: emitted.append(msg))
        sub["on_event"]({"kind": "text", "delta": "古いログ"})
        sub["on_done"](
            {"ok": True, "result": "古い結果", "error": "", "task": sub["task"], "id": "task-1"}
        )
        time.sleep(0.25)
        assert not any(m.get("type") == "agent_log" for m in emitted)
        assert not any(
            m.get("type") == "agent_task" and m.get("status") == "done" for m in emitted
        )
        with sess._state_lock:
            assert sess.report_q.empty()


def test_report_requeues_when_state_changes_before_first_chunk(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)

    def fake_stream(history, text):
        with sess._state_lock:
            sess.state = "thinking"
        sess.turn_q.put(
            (
                np.zeros(1600, dtype=np.float32),
                {"t_speech_end": time.monotonic(), "t_trigger": time.monotonic()},
                0,
            )
        )
        yield "報告です。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    sess = server.Session()
    sess.active = True
    sess.state = "listening"
    emitted = []
    monkeypatch.setattr(sess, "emit", lambda msg, log=True: emitted.append(msg))
    rep = {
        "id": "task-1",
        "goal": "調べ物",
        "ok": True,
        "result": "結果",
        "error": "",
        "task": "調べ物",
        "gen": sess._gen,
    }
    sess._handle_report(rep)
    assert sess.report_q.get_nowait() is rep
    assert not any(m.get("type") in ("assistant_text", "say") for m in emitted)
    assert sum(1 for m in emitted if m.get("type") == "agent_task") == 1
    with sess._state_lock:
        assert sess.state == "thinking"

    emitted.clear()
    sess.turn_q.get_nowait()
    with sess._state_lock:
        sess.state = "listening"
    rep2 = dict(rep, id="task-2", _agent_done_emitted=False)
    sess._handle_report(rep2)
    assert sess.report_q.get_nowait() is rep2
    assert not any(m.get("type") in ("assistant_text", "say") for m in emitted)
    assert sum(1 for m in emitted if m.get("type") == "agent_task") == 1

    emitted.clear()
    sess.turn_q.get_nowait()
    with sess._state_lock:
        sess.state = "thinking"
    rep3 = dict(rep, id="task-3", _agent_done_emitted=False)
    sess._handle_report(rep3)
    assert sess.report_q.get_nowait() is rep3
    assert emitted == []


def test_turn_q_precedes_report(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setattr(server, "transcribe", lambda audio: "ユーザー発話")
    monkeypatch.setattr(server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav")
    order = []

    def fake_stream(history, text):
        order.append(text)
        yield "了解。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    sess = server.Session()
    sess.active = True
    sess.state = "listening"
    utt = np.zeros(1600, dtype=np.float32)
    sess.turn_q.put((utt, {"t_speech_end": time.monotonic(), "t_trigger": time.monotonic()}, 0))
    sess.report_q.put({"id": "task-1", "goal": "調べ物", "ok": True, "result": "結果", "error": "", "task": "調べ物"})
    t = threading.Thread(target=sess._turn_loop, daemon=True)
    t.start()
    try:
        deadline = time.time() + 3.0
        while time.time() < deadline and not order:
            time.sleep(0.02)
        assert order and order[0] == "ユーザー発話"
        sess._handle_json(json.dumps({"type": "playback_done"}))
        deadline = time.time() + 3.0
        while time.time() < deadline and len(order) < 2:
            time.sleep(0.02)
        assert len(order) >= 2
        assert order[1].startswith("（システム通知：")
    finally:
        sess._stop.set()
        sess.turn_q.put(None)
        t.join(timeout=2.0)
