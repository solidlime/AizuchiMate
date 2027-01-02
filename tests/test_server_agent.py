import json
import threading
import time

import numpy as np
import pytest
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
    server._persona_prompt_cache = None
    server._persona_prompt_fn = None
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
                    {
                        "index": 0,
                        "function": {
                            "arguments": "sk\":\"東京の天気\",\"timeout_sec\":120}"
                        },
                    }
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


def _tool_lines_args(args_json, preface=None):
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
                        "function": {"name": "delegate_task", "arguments": args_json},
                    }
                ]
            }
        )
    )
    lines.append("data: [DONE]")
    return lines


@pytest.fixture(autouse=True)
def _isolate_task_store(tmp_path):
    server.task_store.reset_task_store(tmp_path / "tasks.json")
    yield
    server.task_store.reset_task_store(None)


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
        self.cancels = []
        self.prewarmed = False
        self.closed = False
        self.auto_start = True

    def submit(
        self,
        task,
        *,
        timeout_sec,
        on_event,
        on_done,
        on_started=None,
        task_id=None,
        retries=None,
        depends_on="",
        dep_resolver=None,
    ):
        tid = task_id or f"task-{len(self.submissions) + 1}"
        self.submissions.append(
            {
                "id": tid,
                "task": task,
                "timeout_sec": timeout_sec,
                "on_event": on_event,
                "on_done": on_done,
                "on_started": on_started,
                "retries": retries,
                "depends_on": depends_on,
                "dep_resolver": dep_resolver,
            }
        )
        if on_started is not None and self.auto_start:
            on_started(tid)
        return tid

    def cancel(self, task_id):
        self.cancels.append(task_id)
        for sub in self.submissions:
            if sub["id"] == task_id and not sub.get("cancelled"):
                sub["cancelled"] = True
                if sub.get("on_done") is not None:
                    sub["on_done"](
                        {
                            "ok": False,
                            "result": "",
                            "error": "cancelled",
                            "task": sub["task"],
                            "id": task_id,
                        }
                    )
                return True
        return False

    def steer(self, task_id, message):
        self.steers = getattr(self, "steers", [])
        self.steers.append((task_id, message))
        return any(s["id"] == task_id for s in self.submissions)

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


def test_avatar_emotion_tool_schema_and_prompt():
    fn = server.AVATAR_EMOTION_TOOL["function"]
    assert fn["name"] == "set_avatar_emotion"
    props = fn["parameters"]["properties"]
    assert fn["parameters"]["required"] == ["emotion"]
    assert props["emotion"]["type"] == "string"
    assert props["emotion"]["enum"] == [
        "default",
        "happy",
        "amused",
        "focused",
        "angry",
        "sleepy",
        "sad",
        "shy",
        "surprised",
        "smug",
        "sweat",
        "cry",
        "smile_closed",
        "disgust",
        "tongue",
    ]
    assert "set_avatar_emotion" in server._system_prompt("テスト")


def _tool_call_lines(tool_calls, preface=None):
    lines = []
    if preface:
        for ch in preface:
            lines.append(_chunk({"content": ch}))
    for idx, (name, arguments) in enumerate(tool_calls):
        lines.append(
            _chunk(
                {
                    "tool_calls": [
                        {
                            "index": idx,
                            "id": f"call_{idx}",
                            "function": {"name": name, "arguments": arguments},
                        }
                    ]
                }
            )
        )
    lines.append("data: [DONE]")
    return lines


def test_stream_collects_avatar_emotion_and_keeps_delegate_tools(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    calls = []
    lines = _tool_call_lines(
        [
            ("set_avatar_emotion", '{"emotion":" Happy "}'),
            ("delegate_task", '{"task":"東京の天気","timeout_sec":120}'),
        ],
        preface="嬉しそうだね。",
    )

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        calls.append(json)
        return FakeStreamResp(lines)

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    delegations = []
    emotions = []
    out = list(
        server.generate_reply_stream(
            [], "やあ", delegations=delegations, emotions=emotions
        )
    )
    assert out == ["嬉しそうだね。"]
    assert emotions == ["happy"]
    assert delegations == [
        {"name": "delegate_task", "task": "東京の天気", "timeout_sec": 120.0}
    ]
    assert [t["function"]["name"] for t in calls[0]["tools"]] == [
        "delegate_task",
        "set_avatar_emotion",
        "compact_context",
    ]


def test_stream_emotion_only_without_sentence_punctuation_keeps_speech(
    tmp_path, monkeypatch
):
    _auth(tmp_path, monkeypatch)
    lines = _tool_call_lines(
        [("set_avatar_emotion", '{"emotion":"happy"}')], preface="うん"
    )

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        return FakeStreamResp(lines)

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    delegations = []
    emotions = []
    out = list(
        server.generate_reply_stream(
            [], "やあ", delegations=delegations, emotions=emotions
        )
    )
    assert out == ["うん"]
    assert emotions == ["happy"]
    assert delegations == []


def test_stream_emotions_only_attaches_tools(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    calls = []

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        calls.append(json)
        return FakeStreamResp(_content_lines("やあ。"))

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    emotions = []
    out = list(server.generate_reply_stream([], "やあ", emotions=emotions))
    assert out == ["やあ。"]
    assert emotions == []
    assert [t["function"]["name"] for t in calls[0]["tools"]] == [
        "delegate_task",
        "set_avatar_emotion",
        "compact_context",
    ]
    assert calls[0]["max_tokens"] == 1024


def test_ws_emotion_not_emitted_or_logged_after_bargein(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class BlockingEmotionStream(FakeStreamResp):
        def __init__(self):
            super().__init__([])

        def iter_lines(self):
            yield _chunk({"content": "嬉しそうだね。"})
            entered.set()
            assert release.wait(2.0)
            yield _chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_e",
                            "function": {
                                "name": "set_avatar_emotion",
                                "arguments": '{"emotion":"happy"}',
                            },
                        }
                    ]
                }
            )
            finished.set()
            yield "data: [DONE]"

    fake_mgr = FakeManager()
    _setup_ws(monkeypatch, fake_mgr, lambda req: [])
    monkeypatch.setattr(
        server.httpx, "stream", lambda *a, **k: BlockingEmotionStream()
    )
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        assert entered.wait(2.0)
        _recv_until(ws, lambda m: m.get("type") == "say")
        _barge_in(ws)
        release.set()
        assert finished.wait(2.0)
        time.sleep(0.1)
        ws.send_json({"type": "stop"})
        msgs = []
        while True:
            msg = ws.receive_json()
            msgs.append(msg)
            if msg.get("type") == "state" and msg.get("value") == "idle":
                break
        assert not [m for m in msgs if m.get("type") == "emotion"]
        sess = server._current
        recs = []
        if sess._log_path.is_file():
            recs = [
                json.loads(line)
                for line in sess._log_path.read_text(encoding="utf-8").splitlines()
            ]
        assert not [r for r in recs if r.get("type") == "emotion"]


@pytest.mark.parametrize(
    "arguments",
    [
        '{"emotion":',
        '["happy"]',
        "{}",
        '{"emotion": 3}',
        '{"emotion": "excited"}',
    ],
)
def test_stream_invalid_avatar_emotion_is_skipped_with_warning(
    tmp_path, monkeypatch, caplog, arguments
):
    _auth(tmp_path, monkeypatch)
    lines = _tool_call_lines([("set_avatar_emotion", arguments)], preface="やあ。")

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        return FakeStreamResp(lines)

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    delegations = []
    emotions = []
    with caplog.at_level("WARNING"):
        out = list(
            server.generate_reply_stream(
                [], "やあ", delegations=delegations, emotions=emotions
            )
        )
    assert out == ["やあ。"]
    assert emotions == []
    assert delegations == []
    assert "set_avatar_emotion arguments invalid" in caplog.text


def test_stream_avatar_emotion_ignored_when_emotions_is_none(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    lines = _tool_call_lines(
        [("set_avatar_emotion", '{"emotion":"happy"}')], preface="やあ。"
    )

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        return FakeStreamResp(lines)

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    delegations = []
    out = list(server.generate_reply_stream([], "やあ", delegations=delegations))
    assert out == ["やあ。"]
    assert delegations == []


def test_ws_emotion_event_emitted_and_logged(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    lines = _tool_call_lines(
        [("set_avatar_emotion", '{"emotion":"happy"}')], preface="嬉しそうだね。"
    )
    _setup_ws(monkeypatch, fake_mgr, lambda req: lines)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(ws, lambda m: m.get("type") == "emotion")
        assert seen[-1] == {"type": "emotion", "emotion": "happy"}
        say_idx = next(i for i, m in enumerate(seen) if m.get("type") == "say")
        emo_idx = next(i for i, m in enumerate(seen) if m.get("type") == "emotion")
        assert say_idx < emo_idx
        sess = server._current
        deadline = time.time() + 2.0
        lines_json = []
        while time.time() < deadline:
            if sess._log_path.is_file():
                lines_json = [
                    json.loads(line)
                    for line in sess._log_path.read_text(encoding="utf-8").splitlines()
                ]
                if any(
                    e.get("type") == "emotion" and e.get("emotion") == "happy"
                    for e in lines_json
                ):
                    break
            time.sleep(0.02)
        assert any(
            e.get("type") == "emotion" and e.get("emotion") == "happy"
            for e in lines_json
        )
        ws.send_json({"type": "stop"})
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "state" and msg.get("value") == "idle":
                break


def test_stream_collects_delegation_and_suppresses_trailing_content(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    calls = []

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        calls.append(json)
        return FakeStreamResp(_tool_lines(preface="ちょっと調べてくるね。", include_after=True))

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    delegations = []
    out = list(server.generate_reply_stream([], "調べて", delegations=delegations))
    assert out == ["ちょっと調べてくるね。", "余計な文。"]
    assert delegations == [
        {"name": "delegate_task", "task": "東京の天気", "timeout_sec": 120.0}
    ]
    assert calls[0]["max_tokens"] == 1024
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
    assert calls[0]["max_tokens"] == 512
    assert "tools" not in calls[0]
    assert "tool_choice" not in calls[0]


def test_ws_zero_content_tool_call_gets_llm_wording_and_submits(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()

    def handler(req):
        last = req["messages"][-1]
        content = last.get("content") if isinstance(last, dict) else None
        if isinstance(content, str) and content.startswith("（システム通知：直前のツール実行"):
            return _content_lines("承ったよ。")
        return _tool_lines(preface=None)

    _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(
            ws,
            lambda m: m.get("type") == "agent_task" and m.get("status") == "started",
        )
        says = [m for m in seen if m.get("type") == "say"]
        assert [s["text"] for s in says] == ["承ったよ。"]
        assistant = [m for m in seen if m.get("type") == "assistant_text"]
        assert assistant == [
            {"type": "assistant_text", "text": "承ったよ。", "seq": 2, "offset": 0}
        ]
        tasks = [m for m in seen if m.get("type") == "agent_task"]
        assert tasks == [
            {
                "type": "agent_task",
                "id": "task-1",
                "status": "queued",
                "goal": "東京の天気",
                "timeout_sec": 120.0,
            },
            {
                "type": "agent_task",
                "id": "task-1",
                "status": "started",
                "goal": "東京の天気",
                "timeout_sec": 120.0,
                "attempts": 1,
            },
        ]
        assert len(fake_mgr.submissions) == 1
        assert fake_mgr.submissions[0]["task"] == "東京の天気"
        assert fake_mgr.submissions[0]["timeout_sec"] == 120.0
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
            {"role": "assistant", "content": "承ったよ。"},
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
            "ok": True,
            "error": "",
            "timeout_sec": 120.0,
            "attempts": 1,
        }
        assert {
            "type": "assistant_text",
            "text": "調べた結果、東京は晴れだったよ。",
            "seq": 3,
            "offset": 0,
        } in seen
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
        _recv_until(
            ws,
            lambda m: m.get("type") == "agent_task" and m.get("status") == "started",
        )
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
        assert done["ok"] is False
        assert done["error"] == "timeout"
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
    with pytest.raises(server.LLMGenerationError):
        list(server.generate_reply_stream([], "調べて", delegations=delegations))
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
    with pytest.raises(server.LLMGenerationError):
        list(server.generate_reply_stream([], "調べて", delegations=delegations))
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
                            "function": {
                                "name": "delegate_task",
                                "arguments": '{"task":"東京の天気","timeout_sec":300}',
                            },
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
                            "function": {
                                "name": "delegate_task",
                                "arguments": '{"task":"大阪の天気","timeout_sec":60}',
                            },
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


def _barge_in(ws):
    loud = float32_to_pcm16(np.full(640, 0.2, dtype=np.float32))
    for _ in range(12):
        ws.send_bytes(loud)
    _recv_until(ws, lambda m: m.get("type") == "state" and m.get("value") == "listening")


def _report_handler(report_text):
    def handler(req):
        last = req["messages"][-1]["content"]
        if last.startswith("（システム通知："):
            return _content_lines(report_text)
        return _tool_lines(preface="ちょっと調べてくるね。")

    return handler


def test_bargein_keeps_agent_result_and_speaks_report(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    _setup_ws(monkeypatch, fake_mgr, _report_handler("調査完了、晴れだよ。"))
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started")
        sess = server._current
        with sess._state_lock:
            gen_before = sess._gen
        _barge_in(ws)
        with sess._state_lock:
            assert sess._gen > gen_before
        sub = fake_mgr.submissions[0]
        sub["on_done"](
            {"ok": True, "result": "東京は晴れ", "error": "", "task": sub["task"], "id": "task-1"}
        )
        seen = _recv_until(ws, lambda m: m.get("type") == "say")
        assert any(
            m.get("type") == "agent_task" and m.get("status") == "done" for m in seen
        )
        says = [m for m in seen if m.get("type") == "say"]
        assert says[-1]["text"] == "調査完了、晴れだよ。"


def test_bargein_keeps_agent_progress_events(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    _setup_ws(monkeypatch, fake_mgr, _report_handler("レポート。"))
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started")
        _barge_in(ws)
        sub = fake_mgr.submissions[0]
        sub["on_event"]({"kind": "text", "delta": "調査中"})
        seen = _recv_until(ws, lambda m: m.get("type") == "agent_log")
        assert seen[-1] == {
            "type": "agent_log",
            "id": "task-1",
            "kind": "text",
            "delta": "調査中",
        }


def test_stop_start_keeps_agent_result_and_report_speaks(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    _setup_ws(monkeypatch, fake_mgr, _report_handler("再開後レポート。"))
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started")
        sub = fake_mgr.submissions[0]
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "flush", "silent": True}
        assert ws.receive_json() == {"type": "state", "value": "idle"}
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        sub["on_event"]({"kind": "text", "delta": "再開後ログ"})
        log = _recv_until(ws, lambda m: m.get("type") == "agent_log")[-1]
        assert log == {"type": "agent_log", "id": "task-1", "kind": "text", "delta": "再開後ログ"}
        sub["on_done"](
            {"ok": True, "result": "再開後の結果", "error": "", "task": sub["task"], "id": "task-1"}
        )
        seen = _recv_until(ws, lambda m: m.get("type") == "say")
        assert any(
            m.get("type") == "agent_task" and m.get("status") == "done" for m in seen
        )
        says = [m for m in seen if m.get("type") == "say"]
        assert says[-1]["text"] == "再開後レポート。"


def test_closed_session_ignores_agent_callbacks(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    _setup_ws(monkeypatch, fake_mgr, _report_handler("レポート。"))
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started")
        sub = fake_mgr.submissions[0]
        sess = server._current
    deadline = time.time() + 2.0
    while time.time() < deadline and not sess._closed:
        time.sleep(0.02)
    assert sess._closed
    emitted = []
    monkeypatch.setattr(sess, "emit", lambda msg, log=True: emitted.append(msg))
    sub["on_event"]({"kind": "text", "delta": "close後ログ"})
    sub["on_done"](
        {"ok": True, "result": "close後結果", "error": "", "task": sub["task"], "id": "task-1"}
    )
    time.sleep(0.2)
    assert emitted == []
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


def test_report_generation_requeues_across_stop_start_and_done_emits_once(tmp_path, monkeypatch):
    """stop/start during report generation (before first emit) must requeue, not drop."""
    _auth(tmp_path, monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    calls = {"n": 0}

    def fake_stream(history, text):
        calls["n"] += 1
        if calls["n"] == 1:
            entered.set()
            assert release.wait(2.0)
        yield "報告です。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    monkeypatch.setattr(
        server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav"
    )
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
    }
    t = threading.Thread(target=sess._handle_report, args=(rep,), daemon=True)
    t.start()
    try:
        assert entered.wait(2.0)
        sess._handle_json(json.dumps({"type": "stop"}))
        release.set()
        t.join(2.0)
        assert not t.is_alive()
        assert sess.report_q.get_nowait() is rep
        assert not any(m.get("type") in ("assistant_text", "say") for m in emitted)
        assert sum(1 for m in emitted if m.get("type") == "agent_task") == 1

        sess._handle_json(json.dumps({"type": "start"}))
        sess._handle_report(rep)
        assert sess.report_q.empty()
        assert [m["text"] for m in emitted if m.get("type") == "say"] == ["報告です。"]
        assert sum(1 for m in emitted if m.get("type") == "agent_task") == 1
    finally:
        with sess._state_lock:
            sess._stop.set()


def test_report_generation_requeues_on_bargein_gen_advance(tmp_path, monkeypatch):
    """Barge-in advancing _gen before first emit requeues for the next listening."""
    _auth(tmp_path, monkeypatch)
    calls = {"n": 0}

    def fake_stream(history, text):
        calls["n"] += 1
        if calls["n"] == 1:
            with sess._state_lock:
                sess._gen += 1  # same effect as barge-in advancing the turn generation
            yield "捨てられる文。"
        else:
            yield "再開報告。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    monkeypatch.setattr(
        server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav"
    )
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
    }
    sess._handle_report(rep)
    assert sess.report_q.get_nowait() is rep
    assert not any(m.get("type") in ("assistant_text", "say") for m in emitted)
    assert sum(1 for m in emitted if m.get("type") == "agent_task") == 1

    sess._handle_report(rep)
    assert sess.report_q.empty()
    assert [m["text"] for m in emitted if m.get("type") == "say"] == ["再開報告。"]
    assert sum(1 for m in emitted if m.get("type") == "agent_task") == 1


def test_report_speaking_interrupted_after_first_chunk_is_not_requeued(tmp_path, monkeypatch):
    """Once a chunk was emitted, barge-in stops speech without requeueing."""
    _auth(tmp_path, monkeypatch)

    def fake_stream(history, text):
        yield "一文目。"
        with sess._state_lock:
            sess._gen += 1  # barge-in after the first say was emitted
        yield "二文目。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    monkeypatch.setattr(
        server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav"
    )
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
    }
    sess._handle_report(rep)
    assert sess.report_q.empty()
    assert [m["text"] for m in emitted if m.get("type") == "say"] == ["一文目。"]
    assert sum(1 for m in emitted if m.get("type") == "agent_task") == 1


def test_close_discards_report_backlog_and_old_callbacks_do_not_leak(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    _setup_ws(monkeypatch, fake_mgr, _report_handler("レポート。"))
    client = TestClient(server.app)

    import asyncio

    stale = server.Session()
    stale.report_q.put({"id": "task-old"})
    asyncio.run(stale.close())
    assert stale.report_q.empty()

    with client.websocket_connect("/ws") as ws1:
        ws1.send_json({"type": "start"})
        assert ws1.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws1)
        _recv_until(ws1, lambda m: m.get("type") == "agent_task" and m.get("status") == "started")
        old_sub = fake_mgr.submissions[0]
        old_sess = server._current
    deadline = time.time() + 2.0
    while time.time() < deadline and not old_sess._closed:
        time.sleep(0.02)
    assert old_sess._closed

    with client.websocket_connect("/ws") as ws2:
        ws2.send_json({"type": "start"})
        assert ws2.receive_json() == {"type": "state", "value": "listening"}
        new_sess = server._current
        new_emitted = []
        old_emitted = []
        monkeypatch.setattr(old_sess, "emit", lambda msg, log=True: old_emitted.append(msg))
        monkeypatch.setattr(new_sess, "emit", lambda msg, log=True: new_emitted.append(msg))
        old_sub["on_event"]({"kind": "text", "delta": "旧セッション進捗"})
        old_sub["on_done"](
            {
                "ok": True,
                "result": "旧セッション結果",
                "error": "",
                "task": old_sub["task"],
                "id": "task-1",
            }
        )
        time.sleep(0.2)
        assert old_emitted == []
        assert new_emitted == []
        assert old_sess.report_q.empty()
        assert new_sess.report_q.empty()


def test_delegate_tool_schema_requires_timeout_sec():
    fn = server.DELEGATE_TOOL["function"]
    props = fn["parameters"]["properties"]
    assert fn["parameters"]["required"] == ["action"]
    assert props["action"]["type"] == "string"
    assert props["action"]["enum"] == [
        "submit", "cancel", "ack", "list", "steer", "status", "search"
    ]
    assert props["action"]["default"] == "submit"
    assert props["timeout_sec"]["type"] == "integer"
    assert "task_id" in props
    assert "depends_on" in props and "retries" in props and "query" in props
    assert "timeout_sec" in server.DELEGATE_PROMPT
    assert "task" in server.DELEGATE_PROMPT
    desc = fn["description"]
    assert "submit" in desc and "cancel" in desc and "ack" in desc and "list" in desc


def _delegations_for_args(args_json, tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        return FakeStreamResp(
            [
                _chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_t",
                                "function": {
                                    "name": "delegate_task",
                                    "arguments": args_json,
                                },
                            }
                        ]
                    }
                ),
                "data: [DONE]",
            ]
        )

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    delegations = []
    try:
        list(server.generate_reply_stream([], "調べて", delegations=delegations))
    except server.LLMGenerationError:
        pass
    return delegations


@pytest.mark.parametrize(
    "args_json",
    [
        '{"task":"x"}',
        '{"task":"x","timeout_sec":0}',
        '{"task":"x","timeout_sec":-5}',
        '{"task":"x","timeout_sec":"60"}',
        '{"task":"x","timeout_sec":true}',
        '{"task":"x","timeout_sec":NaN}',
    ],
)
def test_delegate_invalid_timeout_is_skipped(args_json, tmp_path, monkeypatch):
    delegations = _delegations_for_args(args_json, tmp_path, monkeypatch)
    assert delegations == []


def test_delegate_timeout_clamped_to_env_bounds(tmp_path, monkeypatch):
    monkeypatch.setenv("AIZUCHI_AGENT_TIMEOUT_MIN_SEC", "10")
    monkeypatch.setenv("AIZUCHI_AGENT_TIMEOUT_MAX_SEC", "1800")
    low = _delegations_for_args('{"task":"x","timeout_sec":1}', tmp_path, monkeypatch)
    high = _delegations_for_args('{"task":"x","timeout_sec":9999}', tmp_path, monkeypatch)
    assert low == [{"name": "delegate_task", "task": "x", "timeout_sec": 10.0}]
    assert high == [{"name": "delegate_task", "task": "x", "timeout_sec": 1800.0}]


def test_delegate_timeout_default_bounds(tmp_path, monkeypatch):
    monkeypatch.delenv("AIZUCHI_AGENT_TIMEOUT_MIN_SEC", raising=False)
    monkeypatch.delenv("AIZUCHI_AGENT_TIMEOUT_MAX_SEC", raising=False)
    low = _delegations_for_args('{"task":"x","timeout_sec":1}', tmp_path, monkeypatch)
    high = _delegations_for_args('{"task":"x","timeout_sec":9999}', tmp_path, monkeypatch)
    assert low[0]["timeout_sec"] == 10.0
    assert high[0]["timeout_sec"] == 1800.0


def test_ws_agent_task_queued_then_started_on_dispatch_and_jsonl(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    two = _tool_lines(preface="ちょっと調べてくるね。")
    fake_mgr = FakeManager()
    fake_mgr.auto_start = False
    _setup_ws(monkeypatch, fake_mgr, lambda req: two)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "queued"
        )
        assert seen[-1] == {
            "type": "agent_task",
            "id": "task-1",
            "status": "queued",
            "goal": "東京の天気",
            "timeout_sec": 120.0,
        }
        sub = fake_mgr.submissions[0]
        assert sub["on_started"] is not None
        sub["on_started"]("task-1")
        seen = _recv_until(ws, lambda m: m.get("type") == "agent_task")
        assert seen[-1] == {
            "type": "agent_task",
            "id": "task-1",
            "status": "started",
            "goal": "東京の天気",
            "timeout_sec": 120.0,
            "attempts": 1,
        }
        sub["on_done"](
            {"ok": False, "result": "", "error": "closed", "task": sub["task"], "id": "task-1"}
        )
        ws.send_json({"type": "playback_done"})
        seen = _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "done"
        )
        assert seen[-1]["ok"] is False and seen[-1]["error"] == "closed"
        sess = server._current
        deadline = time.time() + 2.0
        while time.time() < deadline:
            lines = sess._log_path.read_text(encoding="utf-8").splitlines() if sess._log_path.is_file() else []
            if any('"status": "done"' in line for line in lines):
                break
            time.sleep(0.02)
        events = [json.loads(line) for line in lines]
        agent = [e for e in events if e.get("type") == "agent_task"]
        assert [e["status"] for e in agent] == ["queued", "started", "done"]
        assert agent[-1]["ok"] is False and agent[-1]["error"] == "closed"


def test_done_event_ok_true_even_if_result_starts_with_failure_prefix(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    _setup_ws(monkeypatch, fake_mgr, lambda req: _content_lines("了解。"))
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        sess = server._current
        sess.report_q.put(
            {
                "id": "task-x",
                "goal": "調べ物",
                "ok": True,
                "result": "失敗（という表現の成功結果）",
                "error": "",
                "task": "調べ物",
            }
        )
        seen = _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "done"
        )
        done = seen[-1]
        assert done["ok"] is True
        assert done["error"] == ""
        assert done["result"] == "失敗（という表現の成功結果）"
        _recv_until(ws, lambda m: m.get("type") == "say")


@pytest.mark.parametrize(
    "min_raw,max_raw",
    [
        ("nan", "1800"),
        ("0", "1800"),
        ("-5", "1800"),
        ("abc", "1800"),
        ("10", "-1"),
        ("10", "inf"),
        ("50", "20"),
    ],
)
def test_delegate_timeout_invalid_bounds_fallback_defaults(
    min_raw, max_raw, tmp_path, monkeypatch
):
    monkeypatch.setenv("AIZUCHI_AGENT_TIMEOUT_MIN_SEC", min_raw)
    monkeypatch.setenv("AIZUCHI_AGENT_TIMEOUT_MAX_SEC", max_raw)
    low = _delegations_for_args('{"task":"x","timeout_sec":1}', tmp_path, monkeypatch)
    high = _delegations_for_args('{"task":"x","timeout_sec":9999}', tmp_path, monkeypatch)
    assert low[0]["timeout_sec"] == 10.0
    assert high[0]["timeout_sec"] == 1800.0


def test_immediate_dispatch_orders_queued_started_log_done(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)

    class SyncImmediateManager(FakeManager):
        def submit(self, task, *, timeout_sec, on_event, on_done, on_started=None):
            tid = f"task-{len(self.submissions) + 1}"
            self.submissions.append({"id": tid, "task": task, "timeout_sec": timeout_sec})
            if on_started is not None:
                on_started(tid)
            if on_event is not None:
                on_event({"kind": "text", "delta": "途中"})
            if on_done is not None:
                on_done(
                    {"ok": True, "result": "完了", "error": "", "task": task, "id": tid}
                )
            return tid

    fake_mgr = SyncImmediateManager()
    _setup_ws(
        monkeypatch,
        fake_mgr,
        lambda req: _tool_lines(preface="ちょっと調べてくるね。"),
    )
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(ws, lambda m: m.get("type") == "agent_log")
        sess = server._current
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with sess._state_lock:
                if sess.state == "speaking":
                    break
            time.sleep(0.01)
        ws.send_json({"type": "playback_done"})
        seen += _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "done"
        )
        ordered = [
            m for m in seen if m.get("type") in ("agent_task", "agent_log")
        ]
        assert [(m["type"], m.get("status")) for m in ordered] == [
            ("agent_task", "queued"),
            ("agent_task", "started"),
            ("agent_log", None),
            ("agent_task", "done"),
        ]
        assert all(m["id"] == "task-1" for m in ordered)
        lines = sess._log_path.read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines]
        tasks = [e for e in events if e.get("type") == "agent_task"]
        assert [e["status"] for e in tasks] == ["queued", "started", "done"]
        assert [e["id"] for e in tasks] == ["task-1", "task-1", "task-1"]


def test_stream_tool_max_tokens_env_override(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setenv("AIZUCHI_LLM_TOOL_MAX_TOKENS", "2048")
    calls = []

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        calls.append(json)
        return FakeStreamResp(_tool_lines())

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    delegations = []
    list(server.generate_reply_stream([], "調べて", delegations=delegations))
    assert calls[0]["max_tokens"] == 2048
    assert len(delegations) == 1


def test_stream_parse_failure_skips_bad_call_keeps_valid(tmp_path, monkeypatch, caplog):
    _auth(tmp_path, monkeypatch)

    def handler(req):
        return [
            _chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_bad",
                            "function": {
                                "name": "delegate_task",
                                "arguments": '{"task":"broken","timeout_sec":}',
                            },
                        },
                        {
                            "index": 1,
                            "id": "call_ok",
                            "function": {
                                "name": "delegate_task",
                                "arguments": '{"task":"有効な依頼","timeout_sec":60}',
                            },
                        },
                    ]
                }
            ),
            "data: [DONE]",
        ]

    _setup_ws(monkeypatch, FakeManager(), handler)
    delegations = []
    logging = __import__("logging")
    with caplog.at_level(logging.WARNING):
        list(server.generate_reply_stream([], "調べて", delegations=delegations))
    assert delegations == [
        {"name": "delegate_task", "task": "有効な依頼", "timeout_sec": 60.0}
    ]
    assert "JSONDecodeError" in caplog.text
    assert "args_len=" in caplog.text and "tail=" in caplog.text


def test_parallel_delegation_done_goals_do_not_cross(tmp_path, monkeypatch):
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
                            "function": {
                                "name": "delegate_task",
                                "arguments": '{"task":"天気","timeout_sec":300}',
                            },
                        },
                        {
                            "index": 1,
                            "id": "call_b",
                            "function": {
                                "name": "delegate_task",
                                "arguments": '{"task":"株価","timeout_sec":60}',
                            },
                        },
                    ]
                }
            ),
            "data: [DONE]",
        ]

    _setup_ws(monkeypatch, fake_mgr, handler)
    report_sess = server.Session()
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
        assert [m["goal"] for m in started] == ["天気", "株価"]
        subs = fake_mgr.submissions
        subs[1]["on_done"]({"id": "task-2", "ok": True, "result": "株価結果", "error": "", "task": "株価"})
        subs[0]["on_done"]({"id": "task-1", "ok": True, "result": "天気結果", "error": "", "task": "天気"})
        sess = server._current
        reps = [sess.report_q.get_nowait(), sess.report_q.get_nowait()]
        assert [(r["id"], r["goal"], r["result"]) for r in reps] == [
            ("task-2", "株価", "株価結果"),
            ("task-1", "天気", "天気結果"),
        ]
    prompts = []

    def fake_report_stream(history, text):
        prompts.append(text)
        yield "報告です。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_report_stream)
    monkeypatch.setattr(
        server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav"
    )
    for rep in reps:
        report_sess.active = True
        report_sess.state = "listening"
        report_sess._stop.clear()
        monkeypatch.setattr(report_sess, "emit", lambda msg, log=True: None)
        report_sess._handle_report(rep)
        with report_sess._state_lock:
            report_sess._stop.set()
    assert "依頼: 株価" in prompts[0] and "株価結果" in prompts[0]
    assert "依頼: 天気" in prompts[1] and "天気結果" in prompts[1]


def test_delegate_action_omitted_equals_submit(tmp_path, monkeypatch):
    omitted = _delegations_for_args(
        '{"task":"東京の天気","timeout_sec":120}', tmp_path, monkeypatch
    )
    explicit = _delegations_for_args(
        '{"action":"submit","task":"東京の天気","timeout_sec":120}', tmp_path, monkeypatch
    )
    assert omitted == [
        {"name": "delegate_task", "task": "東京の天気", "timeout_sec": 120.0}
    ]
    assert explicit == omitted


def test_delegate_cancel_ack_list_delegations(tmp_path, monkeypatch):
    assert _delegations_for_args(
        '{"action":"cancel","task_id":"task-3"}', tmp_path, monkeypatch
    ) == [{"name": "delegate_task", "action": "cancel", "task_id": "task-3"}]
    assert _delegations_for_args(
        '{"action":"ack","task_id":"task-3"}', tmp_path, monkeypatch
    ) == [{"name": "delegate_task", "action": "ack", "task_id": "task-3"}]
    assert _delegations_for_args('{"action":"list"}', tmp_path, monkeypatch) == [
        {"name": "delegate_task", "action": "list"}
    ]


@pytest.mark.parametrize(
    "args_json",
    [
        '{"action":"cancel"}',
        '{"action":"cancel","task_id":""}',
        '{"action":"ack","task_id":5}',
    ],
)
def test_delegate_action_missing_task_id_skipped(args_json, tmp_path, monkeypatch):
    assert _delegations_for_args(args_json, tmp_path, monkeypatch) == []


def test_delegate_unknown_action_skipped_with_warning(tmp_path, monkeypatch, caplog):
    logging = __import__("logging")
    with caplog.at_level(logging.WARNING):
        delegations = _delegations_for_args(
            '{"action":"bogus","task":"x","timeout_sec":60}', tmp_path, monkeypatch
        )
    assert delegations == []
    assert "action unknown" in caplog.text


def test_ws_cancel_cancels_pool_and_store_without_report(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    fake_mgr = FakeManager()
    calls = []

    def handler(req):
        calls.append(req)
        if len(calls) == 1:
            return _tool_lines(preface="ちょっと調べてくるね。")
        tid = fake_mgr.submissions[0]["id"]
        return _tool_lines_args(
            '{"action":"cancel","task_id":"' + tid + '"}', preface="やめとくね。"
        )

    _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started"
        )
        tid = fake_mgr.submissions[0]["id"]
        ws.send_json({"type": "playback_done"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "cancelled"
        )
        cancelled = [
            m
            for m in seen
            if m.get("type") == "agent_task" and m.get("status") == "cancelled"
        ]
        assert cancelled == [
            {
                "type": "agent_task",
                "id": tid,
                "status": "cancelled",
                "goal": "東京の天気",
                "timeout_sec": 120.0,
            }
        ]
        assert fake_mgr.cancels == [tid]
        rec = store.get(tid)
        assert rec["status"] == "cancelled"
        assert rec["reported"] is True
        sess = server._current
        time.sleep(0.2)
        assert sess.report_q.empty()
        assert len(calls) == 2


def test_ws_on_done_cancelled_emits_and_skips_report(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    fake_mgr = FakeManager()
    _setup_ws(monkeypatch, fake_mgr, lambda req: _tool_lines(preface="ちょっと調べてくるね。"))
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started"
        )
        sub = fake_mgr.submissions[0]
        sub["on_done"](
            {
                "ok": False,
                "result": "",
                "error": "cancelled",
                "task": sub["task"],
                "id": sub["id"],
            }
        )
        seen = _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "cancelled"
        )
        msg = [m for m in seen if m.get("status") == "cancelled"][-1]
        assert msg == {
            "type": "agent_task",
            "id": sub["id"],
            "status": "cancelled",
            "goal": "東京の天気",
            "timeout_sec": 120.0,
        }
        sub["on_done"](
            {
                "ok": False,
                "result": "",
                "error": "cancelled",
                "task": sub["task"],
                "id": sub["id"],
            }
        )
        time.sleep(0.2)
        sess = server._current
        assert sess.report_q.empty()
        rec = store.get(sub["id"])
        assert rec["status"] == "cancelled"
        assert rec["reported"] is True


def test_ws_ack_removes_task_from_brief(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=120.0)
    store.mark_done(tid, ok=True, result="晴れ")
    assert store.pending_brief()
    fake_mgr = FakeManager()
    _setup_ws(
        monkeypatch,
        fake_mgr,
        lambda req: _tool_lines_args(
            '{"action":"ack","task_id":"' + tid + '"}', preface="わかった。"
        ),
    )
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(ws, lambda m: m.get("type") == "say")
        deadline = time.time() + 2.0
        while time.time() < deadline and not store.get(tid)["reported"]:
            time.sleep(0.02)
        assert store.get(tid)["reported"] is True
        assert store.pending_brief() == ""
        assert fake_mgr.submissions == []


def test_ws_list_does_not_submit(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    _setup_ws(
        monkeypatch,
        fake_mgr,
        lambda req: _tool_lines_args('{"action":"list"}', preface="見てみるね。"),
    )
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(ws, lambda m: m.get("type") == "say")
        sess = server._current
        lines = []
        deadline = time.time() + 2.0
        while time.time() < deadline:
            lines = (
                sess._log_path.read_text(encoding="utf-8").splitlines()
                if sess._log_path.is_file()
                else []
            )
            if any('"action": "list"' in line for line in lines):
                break
            time.sleep(0.02)
        assert fake_mgr.submissions == []
        assert any('"action": "list"' in line for line in lines)


def test_ws_report_includes_task_id_and_auto_acks(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    fake_mgr = FakeManager()
    calls = []

    def handler(req):
        calls.append(req["messages"])
        last = req["messages"][-1]["content"]
        if last.startswith("（システム通知："):
            return _content_lines("晴れだったよ。")
        return _tool_lines(preface="ちょっと調べてくるね。")

    _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started"
        )
        sub = fake_mgr.submissions[0]
        tid = sub["id"]
        assert tid == "task-1"
        ws.send_json({"type": "playback_done"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        sub["on_done"](
            {"ok": True, "result": "東京は晴れ", "error": "", "task": sub["task"], "id": tid}
        )
        _recv_until(ws, lambda m: m.get("type") == "say")
        deadline = time.time() + 2.0
        while time.time() < deadline and not store.get(tid)["reported"]:
            time.sleep(0.02)
        rec = store.get(tid)
        assert rec["status"] == "done"
        assert rec["reported"] is True
        report_msgs = [
            msgs[-1]["content"]
            for msgs in calls
            if msgs[-1]["content"].startswith("（システム通知：")
        ]
        assert any("依頼ID: task-1" in c for c in report_msgs)


def test_discarded_report_acks_task(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ")
    sess = server.Session()
    sess.report_q.put(
        {"id": tid, "goal": "天気", "ok": True, "result": "晴れ", "error": "", "task": "天気"}
    )
    sess._discard_reports()
    assert sess.report_q.empty()
    assert store.get(tid)["reported"] is True
    assert tid not in store.pending_brief()


def test_delegation_followup_wording_comes_from_llm_not_fixed_phrases(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    assert not hasattr(server, "_delegation_fallback")
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ")
    calls = []
    status_args = json.dumps({"action": "status", "task_id": tid})

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        calls.append(json["messages"])
        if len(calls) == 1:
            return FakeStreamResp(_tool_call_lines([("delegate_task", status_args)]))
        if len(calls) == 2:
            return FakeStreamResp(["data: [DONE]"])
        return FakeStreamResp(_content_lines("確認できたよ。"))

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    out = list(server.generate_reply_stream([], "状況教えて", delegations=[]))
    assert out == ["確認できたよ。"]
    assert len(calls) == 3


def test_delegation_silent_when_llm_gives_no_wording(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ")
    calls = []
    status_args = json.dumps({"action": "status", "task_id": tid})

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        calls.append(json["messages"])
        if len(calls) == 1:
            return FakeStreamResp(_tool_call_lines([("delegate_task", status_args)]))
        return FakeStreamResp(["data: [DONE]"])

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    out = list(server.generate_reply_stream([], "状況教えて", delegations=[]))
    assert out == []
    assert len(calls) == 3


def test_new_session_acks_other_session_unreported(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    old_done = store.create(goal="旧", task="旧", timeout_sec=60.0, session_id="voice-old")
    store.mark_done(old_done, ok=True, result="結果")
    old_pending = store.create(
        goal="旧待ち", task="旧待ち", timeout_sec=60.0, session_id="voice-old"
    )
    blank = store.create(goal="無所属", task="無所属", timeout_sec=60.0)
    store.mark_done(blank, ok=True, result="結果")
    server.Session()
    assert store.get(old_done)["reported"] is True
    assert store.get(old_pending)["reported"] is False
    assert store.get(blank)["reported"] is False


def test_closed_session_on_done_acks_task(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    fake_mgr = FakeManager()
    _setup_ws(monkeypatch, fake_mgr, _report_handler("レポート。"))
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started"
        )
        sub = fake_mgr.submissions[0]
        sess = server._current
    deadline = time.time() + 2.0
    while time.time() < deadline and not sess._closed:
        time.sleep(0.02)
    assert sess._closed
    sub["on_done"](
        {
            "ok": True,
            "result": "close後結果",
            "error": "",
            "task": sub["task"],
            "id": "task-1",
        }
    )
    deadline = time.time() + 2.0
    while time.time() < deadline and not store.get("task-1")["reported"]:
        time.sleep(0.02)
    rec = store.get("task-1")
    assert rec["status"] == "done"
    assert rec["reported"] is True
    assert store.pending_brief() == ""


def _capture_llm_calls(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    calls = []

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        calls.append(json)
        return FakeStreamResp(_content_lines("うん。"))

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    return calls


def test_task_brief_appended_to_last_user_only(tmp_path, monkeypatch):
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    calls = _capture_llm_calls(tmp_path, monkeypatch)
    history = [
        {"role": "user", "content": "前"},
        {"role": "assistant", "content": "あ"},
    ]
    list(server.generate_reply_stream(history, "今", delegations=[]))
    assert calls[0]["messages"][0] == {
        "role": "system",
        "content": server._system_prompt("今"),
    }
    assert calls[0]["messages"][1:3] == history
    assert calls[0]["messages"][-1] == {"role": "user", "content": "今"}
    assert history == [
        {"role": "user", "content": "前"},
        {"role": "assistant", "content": "あ"},
    ]

    store.create(goal="天気", task="天気", timeout_sec=60.0)
    calls.clear()
    list(server.generate_reply_stream(history, "今", delegations=[]))
    msgs = calls[0]["messages"]
    brief = store.pending_brief()
    assert brief
    assert msgs[0] == {"role": "system", "content": server._system_prompt("今")}
    assert msgs[1:3] == history
    assert msgs[-1] == {"role": "user", "content": "今\n\n" + brief}


def test_generate_reply_applies_task_brief(tmp_path, monkeypatch):
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    _auth(tmp_path, monkeypatch)
    store.create(goal="天気", task="天気", timeout_sec=60.0)
    seen = []

    class Resp:
        status_code = 200

        def json(self):
            return {
                "choices": [
                    {"message": {"content": "うん。"}, "finish_reason": "stop"}
                ]
            }

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.append(json["messages"])
        return Resp()

    monkeypatch.setattr(server.httpx, "post", fake_post)
    assert server.generate_reply([], "今") == "うん。"
    assert seen[0][0] == {"role": "system", "content": server._system_prompt("今")}
    assert seen[0][-1] == {
        "role": "user",
        "content": "今\n\n" + store.pending_brief(),
    }


def test_task_brief_disabled_when_agent_disabled(tmp_path, monkeypatch):
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    calls = _capture_llm_calls(tmp_path, monkeypatch)
    store.create(goal="天気", task="天気", timeout_sec=60.0)
    monkeypatch.setenv("AIZUCHI_AGENT_ENABLED", "0")
    list(server.generate_reply_stream([], "今", delegations=[]))
    assert calls[0]["messages"][-1] == {"role": "user", "content": "今"}

def test_handle_delegate_action_cancel_states(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    fake_mgr = FakeManager()
    monkeypatch.setattr(server, "_get_subagent", lambda: fake_mgr)
    sess = server.Session()
    sess._log_event = lambda msg: None
    events = []
    sess.emit = events.append

    # active: pool.cancel True -> handler leaves store/event to on_done
    active = store.create(goal="天気", task="天気", timeout_sec=60.0)
    fake_mgr.submissions.append(
        {
            "id": active,
            "task": "天気",
            "timeout_sec": 60.0,
            "on_event": None,
            "on_done": lambda res: None,
            "on_started": None,
        }
    )
    assert sess._handle_delegate_action("cancel", active) == "キャンセルした"
    assert store.get(active)["status"] == "pending"
    assert events == []
    assert fake_mgr.cancels == [active]

    # done unreported: drop queued report and mark reported
    done = store.create(goal="完了", task="完了", timeout_sec=60.0)
    store.mark_done(done, ok=True, result="晴れ")
    sess.report_q.put({"id": done, "goal": "完了", "ok": True, "result": "晴れ"})
    assert sess._handle_delegate_action("cancel", done) == "キャンセルした（報告は破棄）"
    assert sess.report_q.empty()
    rec = store.get(done)
    assert rec["status"] == "cancelled"
    assert rec["reported"] is True
    assert events == []

    # already cancelled (second cancel)
    assert sess._handle_delegate_action("cancel", done) == "既に中止済み"

    # already reported done
    reported = store.create(goal="報告済み", task="報告済み", timeout_sec=60.0)
    store.mark_done(reported, ok=True, result="晴れ")
    store.ack(reported)
    assert (
        sess._handle_delegate_action("cancel", reported)
        == "実行中ではない/見つからない"
    )

    # already cancelled
    canc = store.create(goal="中止", task="中止", timeout_sec=60.0)
    store.mark_done(canc, ok=False, error="cancelled")
    assert sess._handle_delegate_action("cancel", canc) == "既に中止済み"

    # unknown
    assert sess._handle_delegate_action("cancel", "task-999") == "実行中ではない/見つからない"


def test_cancelled_report_guard_skips_llm(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=60.0)
    store.mark_done(tid, ok=False, error="cancelled")
    sess = server.Session()
    sess._log_event = lambda msg: None
    events = []
    sess.emit = events.append
    sess.active = True
    sess.state = "listening"
    called = []
    monkeypatch.setattr(
        server,
        "generate_reply_stream",
        lambda *a, **k: called.append((a, k)) or [],
    )
    sess._handle_report(
        {"id": tid, "goal": "天気", "ok": False, "result": "", "error": "cancelled"}
    )
    assert called == []
    assert events == []
    assert sess.report_q.empty()


def test_ws_non_submit_reply_wording_comes_from_llm(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()

    def handler(req):
        last = req["messages"][-1]
        content = last.get("content") if isinstance(last, dict) else None
        if isinstance(content, str) and content.startswith("（システム通知：直前のツール実行"):
            return _content_lines("わかったよ。")
        return _tool_lines_args('{"action":"list"}')

    _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(ws, lambda m: m.get("type") == "say")
        texts = [m["text"] for m in seen if m.get("type") == "say"]
        assert "わかったよ。" in texts


def test_ws_status_action_result_reaches_user_and_llm(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ")
    fake_mgr = FakeManager()
    calls_seen = []

    def handler(req):
        calls_seen.append(req)
        if len(calls_seen) == 1:
            return _tool_call_lines(
                [("delegate_task", json.dumps({"action": "status", "task_id": tid}))]
            )
        return _content_lines("完了してるよ。")

    calls = _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(
            ws,
            lambda m: m.get("type") == "agent_log"
            and m.get("kind") == "status"
            and m.get("id") == tid,
            limit=200,
        )
    logs = [m for m in seen if m.get("type") == "agent_log" and m.get("kind") == "status"]
    assert logs and f"id={tid}" in logs[-1]["text"] and "status=done" in logs[-1]["text"]
    spoken = "".join(m.get("text", "") for m in seen if m.get("type") == "say")
    assert "完了してるよ。" in spoken
    assert len(calls) >= 2
    tool_msgs = [m for m in calls[1] if m.get("role") == "tool"]
    assert tool_msgs and f"id={tid}" in tool_msgs[-1]["content"]
    assert "status=done" in tool_msgs[-1]["content"]


def test_ws_search_action_result_reaches_user_and_llm(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="東京の天気", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ")
    fake_mgr = FakeManager()
    calls_seen = []

    def handler(req):
        calls_seen.append(req)
        if len(calls_seen) == 1:
            return _tool_call_lines(
                [("delegate_task", json.dumps({"action": "search", "query": "晴れ"}))]
            )
        return _content_lines("見つかったよ。")

    calls = _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(
            ws,
            lambda m: m.get("type") == "agent_log" and m.get("kind") == "search",
            limit=200,
        )
    logs = [m for m in seen if m.get("type") == "agent_log" and m.get("kind") == "search"]
    assert logs and tid in logs[-1]["text"] and "晴れ" in logs[-1]["text"]
    spoken = "".join(m.get("text", "") for m in seen if m.get("type") == "say")
    assert "見つかったよ。" in spoken
    assert len(calls) >= 2
    tool_msgs = [m for m in calls[1] if m.get("role") == "tool"]
    assert tool_msgs and tid in tool_msgs[-1]["content"]
    assert "晴れ" in tool_msgs[-1]["content"]


def test_ws_invalid_depends_on_reported_without_accept_speech(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    server.task_store.reset_task_store(tmp_path / "tasks.json")
    fake_mgr = FakeManager()
    calls_seen = []

    def handler(req):
        calls_seen.append(req)
        if len(calls_seen) == 1:
            return _tool_call_lines(
                [("delegate_task", '{"task":"次","timeout_sec":60,"depends_on":"missing-task"}')]
            )
        return _content_lines("依存先が見つからないよ。")

    calls = _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(
            ws,
            lambda m: m.get("type") == "error"
            and "unknown dependency" in str(m.get("message") or ""),
            limit=200,
        )
    spoken = "".join(
        m.get("text", "") for m in seen if m.get("type") in ("say", "assistant_text")
    )
    assert "任せて" not in spoken
    assert "依存先が見つからないよ。" in spoken
    assert fake_mgr.submissions == []
    assert len(calls) >= 2
    tool_msgs = [m for m in calls[1] if m.get("role") == "tool"]
    assert tool_msgs and "unknown dependency" in tool_msgs[-1]["content"]


def test_system_prompt_stable_and_recall_in_last_user(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setattr(server.nous, "persona_prompt", lambda: "PERSONA_FIXED")
    recalls = iter(["MEM_A", "MEM_B"])
    monkeypatch.setattr(server.nous, "recall", lambda text: next(recalls))
    calls = []

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        calls.append(json)
        return FakeStreamResp(_content_lines("うん。"))

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    history = [{"role": "user", "content": "前"}, {"role": "assistant", "content": "あ"}]
    list(server.generate_reply_stream(history, "今", delegations=[]))
    list(server.generate_reply_stream(history, "今", delegations=[]))
    assert calls[0]["messages"][0] == calls[1]["messages"][0]
    assert "PERSONA_FIXED" in calls[0]["messages"][0]["content"]
    for i, mem in enumerate(["MEM_A", "MEM_B"]):
        msgs = calls[i]["messages"]
        assert "【回想（Nous）】" not in msgs[0]["content"]
        assert mem in msgs[-1]["content"]
        assert msgs[-1]["content"].startswith("今")
        assert msgs[1:3] == history
    assert history == [
        {"role": "user", "content": "前"},
        {"role": "assistant", "content": "あ"},
    ]


def test_startup_marks_stale_cancelled_and_excluded_from_brief(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="古い依頼", task="古い依頼", timeout_sec=60.0)
    assert tid in store.pending_brief()
    server._mark_stale_tasks()
    rec = store.get(tid)
    assert rec["status"] == "cancelled"
    assert rec["reported"] is True
    assert store.pending_brief() == ""


def test_brief_goes_to_last_user_not_system_or_history(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ")
    calls = _capture_llm_calls(tmp_path, monkeypatch)
    history = [{"role": "user", "content": "前"}, {"role": "assistant", "content": "あ"}]
    list(server.generate_reply_stream(history, "今", delegations=[]))
    msgs = calls[0]["messages"]
    brief = store.pending_brief()
    assert brief
    assert brief not in msgs[0]["content"]
    assert msgs[-1]["role"] == "user"
    assert msgs[-1]["content"] == "今\n\n" + brief
    assert history == [
        {"role": "user", "content": "前"},
        {"role": "assistant", "content": "あ"},
    ]


def test_agent_disabled_no_delegate_tool_no_brief(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    store.create(goal="天気", task="天気", timeout_sec=60.0)
    monkeypatch.setenv("AIZUCHI_AGENT_ENABLED", "0")
    calls = []
    monkeypatch.setattr(
        server.httpx,
        "stream",
        lambda method, url, headers=None, json=None, timeout=None: (
            calls.append(json) or FakeStreamResp(_content_lines("うん。"))
        ),
    )
    list(server.generate_reply_stream([], "今", delegations=[]))
    assert "tools" not in calls[0]
    assert calls[0]["messages"][-1] == {"role": "user", "content": "今"}


def test_ws_cancel_after_mark_done_before_queue_report(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    fake_mgr = FakeManager()
    fake_mgr.cancel = lambda tid: False
    calls = []

    def handler(req):
        calls.append(req)
        return _tool_lines(preface="ちょっと調べてくるね。")

    _setup_ws(monkeypatch, fake_mgr, handler)
    orig_mark_done = store.mark_done

    def mark_done_then_cancel(task_id, ok, result="", error="", **kwargs):
        orig_mark_done(task_id, ok, result, error, **kwargs)
        sess = server._current
        if sess is not None:
            sess._handle_delegate_action("cancel", task_id)

    monkeypatch.setattr(store, "mark_done", mark_done_then_cancel)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started"
        )
        sub = fake_mgr.submissions[0]
        sub["on_done"](
            {
                "ok": True,
                "result": "晴れ",
                "error": "",
                "task": sub["task"],
                "id": sub["id"],
            }
        )
        time.sleep(0.2)
        sess = server._current
        assert sess.report_q.empty()
        rec = store.get(sub["id"])
        assert rec["status"] == "cancelled"
        assert rec["reported"] is True
        assert len(calls) == 1


def test_reported_task_report_guard_skips_llm(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ")
    store.ack(tid)
    sess = server.Session()
    sess._log_event = lambda msg: None
    events = []
    sess.emit = events.append
    sess.active = True
    sess.state = "listening"
    called = []
    monkeypatch.setattr(
        server,
        "generate_reply_stream",
        lambda *a, **k: called.append((a, k)) or [],
    )
    sess._handle_report(
        {"id": tid, "goal": "天気", "ok": True, "result": "晴れ", "error": ""}
    )
    assert called == []
    assert events == []
    assert sess.report_q.empty()


def test_report_interrupted_after_say_is_acked_without_history(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ")

    def fake_stream(history, text):
        yield "一文目。"
        with sess._state_lock:
            sess._gen += 1
        yield "二文目。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    monkeypatch.setattr(
        server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav"
    )
    sess = server.Session()
    sess.active = True
    sess.state = "listening"
    emitted = []
    monkeypatch.setattr(sess, "emit", lambda msg, log=True: emitted.append(msg))
    sess._handle_report(
        {"id": tid, "goal": "天気", "ok": True, "result": "晴れ", "error": ""}
    )
    assert sess.report_q.empty()
    assert [m["text"] for m in emitted if m.get("type") == "say"] == ["一文目。"]
    assert sess.history == []
    assert store.get(tid)["reported"] is True


def test_persona_prompt_cache_respects_ttl(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    calls = []
    prompts = iter(["P1", "P2"])

    def fake_persona():
        calls.append(1)
        return next(prompts)

    monkeypatch.setattr(server.nous, "persona_prompt", fake_persona)
    assert server._persona_prompt() == "P1"
    assert server._persona_prompt() == "P1"
    assert len(calls) == 1
    assert server._system_prompt().startswith("P1")
    monkeypatch.setattr(
        server, "_persona_prompt_at", time.monotonic() - server.nous.PROMPT_TTL_SEC - 1
    )
    assert server._persona_prompt() == "P2"
    assert len(calls) == 2


def test_persona_prompt_cache_recovers_from_fallback_after_ttl(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    calls = []

    def flaky_persona():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return "RECOVERED"

    monkeypatch.setattr(server.nous, "persona_prompt", flaky_persona)
    assert server._persona_prompt() == server.nous.FALLBACK_PROMPT
    assert server._persona_prompt() == server.nous.FALLBACK_PROMPT
    assert len(calls) == 1
    monkeypatch.setattr(
        server, "_persona_prompt_at", time.monotonic() - server.nous.PROMPT_TTL_SEC - 1
    )
    assert server._persona_prompt() == "RECOVERED"
    assert len(calls) == 2


def test_delegate_new_actions_and_options_parsed(tmp_path, monkeypatch):
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    store.create(goal="先行", task="先行", timeout_sec=60.0, task_id="task-1")
    assert _delegations_for_args(
        '{"action":"steer","task_id":"task-2","task":"もっと詳しく"}',
        tmp_path,
        monkeypatch,
    ) == [
        {
            "name": "delegate_task",
            "action": "steer",
            "task_id": "task-2",
            "task": "もっと詳しく",
        }
    ]
    status = _delegations_for_args('{"action":"status"}', tmp_path, monkeypatch)
    assert [{k: v for k, v in d.items() if k != "result"} for d in status] == [
        {"name": "delegate_task", "action": "status"}
    ]
    assert "task-1" in status[0]["result"]
    status1 = _delegations_for_args(
        '{"action":"status","task_id":"task-1"}', tmp_path, monkeypatch
    )
    assert [{k: v for k, v in d.items() if k != "result"} for d in status1] == [
        {"name": "delegate_task", "action": "status", "task_id": "task-1"}
    ]
    assert "status=queued" in status1[0]["result"]
    search = _delegations_for_args(
        '{"action":"search","query":"先"}', tmp_path, monkeypatch
    )
    assert [{k: v for k, v in d.items() if k != "result"} for d in search] == [
        {"name": "delegate_task", "action": "search", "query": "先"}
    ]
    assert "先行" in search[0]["result"]
    assert _delegations_for_args(
        '{"task":"次","timeout_sec":60,"depends_on":"task-1","retries":2}',
        tmp_path,
        monkeypatch,
    ) == [
        {
            "name": "delegate_task",
            "task": "次",
            "timeout_sec": 60.0,
            "depends_on": "task-1",
            "retries": 2,
        }
    ]


@pytest.mark.parametrize(
    "args_json",
    [
        '{"action":"steer","task_id":"task-1"}',
        '{"action":"steer","task_id":"task-1","task":"  "}',
        '{"action":"search","query":""}',
        '{"action":"status","task_id":5}',
        '{"task":"x","timeout_sec":60,"depends_on":3}',
        '{"task":"x","timeout_sec":60,"retries":-1}',
        '{"task":"x","timeout_sec":60,"retries":4}',
        '{"task":"x","timeout_sec":60,"retries":true}',
        '{"task":"x","timeout_sec":60,"retries":"1"}',
    ],
)
def test_delegate_new_invalid_args_skipped(args_json, tmp_path, monkeypatch):
    assert _delegations_for_args(args_json, tmp_path, monkeypatch) == []


def test_settings_api_get_post_persistence_and_validation(tmp_path, monkeypatch):
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(server, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(server, "acting_available", lambda: False)
    client = TestClient(server.app)
    r = client.get("/api/settings")
    assert r.status_code == 200
    assert r.json() == {
        "assistant_name": "ヘルタ",
        "acting_tags": True,
        "acting_available": False,
    }
    r = client.post("/api/settings", json={"assistant_name": "  ハル  "})
    assert r.status_code == 200
    assert r.json() == {
        "assistant_name": "ハル",
        "acting_tags": True,
        "acting_available": False,
    }
    assert json.loads(settings_path.read_text(encoding="utf-8")) == {
        "assistant_name": "ハル"
    }
    assert client.get("/api/settings").json() == {
        "assistant_name": "ハル",
        "acting_tags": True,
        "acting_available": False,
    }
    for body in [
        {"assistant_name": ""},
        {"assistant_name": "   "},
        {"assistant_name": "x" * 31},
        {"assistant_name": "改\n行"},
        {"assistant_name": "制御\x01文字"},
        {"assistant_name": "削除\x7f"},
        {"assistant_name": 123},
        {},
    ]:
        r = client.post("/api/settings", json=body)
        assert r.status_code == 400, body
    assert json.loads(settings_path.read_text(encoding="utf-8")) == {
        "assistant_name": "ハル"
    }


def test_ws_llm_failure_emits_error_only_and_logs_kind_error(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    _setup_ws(monkeypatch, fake_mgr, lambda req: [])
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(ws, lambda m: m.get("type") == "error")
        assert not any(m.get("type") in ("assistant_text", "say") for m in seen)
        err = seen[-1]
        assert err == {
            "type": "error",
            "message": "応答の生成に失敗した",
            "seq": 2,
            "offset": 0,
        }
        sess = server._current
        deadline = time.time() + 2.0
        events = []
        while time.time() < deadline:
            if sess._log_path.is_file():
                events = [
                    json.loads(line)
                    for line in sess._log_path.read_text(encoding="utf-8").splitlines()
                ]
                if any(e.get("type") == "error" for e in events):
                    break
            time.sleep(0.02)
        assert any(
            e.get("type") == "error" and e.get("kind") == "error" for e in events
        )


def test_ws_llm_stream_exception_emits_error_only(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    _setup_ws(monkeypatch, FakeManager(), lambda req: [])

    class Broken:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_lines(self):
            raise RuntimeError("stream broke")
            yield ""

    monkeypatch.setattr(
        server.httpx, "stream", lambda method, url, headers=None, json=None, timeout=None: Broken()
    )
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(ws, lambda m: m.get("type") == "error")
        assert not any(m.get("type") in ("assistant_text", "say") for m in seen)
        assert seen[-1] == {
            "type": "error",
            "message": "応答の生成に失敗した",
            "seq": 2,
            "offset": 0,
        }


def test_ws_steer_sends_pool_and_emits_agent_log(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    n = 0

    def handler(req):
        nonlocal n
        n += 1
        if n == 1:
            return _tool_lines(preface="調べるね。")
        return _tool_lines_args(
            '{"action":"steer","task_id":"task-1","task":"もっと詳しく"}',
            preface="了解。",
        )

    _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started"
        )
        ws.send_json({"type": "playback_done"})
        _recv_until(ws, lambda m: m.get("type") == "state" and m.get("value") == "listening")
        _send_utterance(ws)
        seen = _recv_until(
            ws,
            lambda m: m.get("type") == "agent_log" and m.get("kind") == "steer",
        )
        steer = seen[-1]
        assert steer["id"] == "task-1"
        assert steer["message"] == "もっと詳しく"
        assert steer["ok"] is True
        assert fake_mgr.steers == [("task-1", "もっと詳しく")]
        sess = server._current
        deadline = time.time() + 2.0
        lines = []
        while time.time() < deadline:
            if sess._log_path.is_file():
                lines = [
                    json.loads(line)
                    for line in sess._log_path.read_text(encoding="utf-8").splitlines()
                ]
                if any(e.get("action") == "steer" for e in lines):
                    break
            time.sleep(0.02)
        assert any(
            e.get("type") == "delegate_action"
            and e.get("action") == "steer"
            and e.get("ok") is True
            for e in lines
        )


def test_ws_retry_partial_in_done_store_and_report(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    fake_mgr = FakeManager()
    prompts = []

    def handler(req):
        last = req["messages"][-1]["content"]
        if last.startswith("（システム通知："):
            prompts.append(last)
            return _content_lines("ごめん、途中までだよ。")
        return _tool_lines(preface="調べるね。")

    _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started"
        )
        ws.send_json({"type": "playback_done"})
        _recv_until(ws, lambda m: m.get("type") == "state" and m.get("value") == "listening")
        sub = fake_mgr.submissions[0]
        sub["on_event"]({"kind": "retry", "attempt": 2, "max_attempts": 2})
        seen = _recv_until(
            ws, lambda m: m.get("type") == "agent_log" and m.get("kind") == "retry"
        )
        assert seen[-1]["attempt"] == 2
        assert seen[-1]["max_attempts"] == 2
        assert server.task_store.get_task_store().get("task-1")["attempts"] == 2
        sub["on_done"](
            {
                "ok": False,
                "result": "",
                "error": "timeout",
                "partial_result": "途中まで",
                "attempts": 2,
                "task": sub["task"],
                "id": "task-1",
            }
        )
        seen = _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "done"
        )
        done = seen[-1]
        assert done["ok"] is False
        assert done["attempts"] == 2
        assert done["partial_result"] == "途中まで"
        assert "タイムアウトしましたが途中経過: 途中まで" in done["result"]
        rec = server.task_store.get_task_store().get("task-1")
        assert rec["status"] == "timeout"
        assert rec["attempts"] == 2
        assert rec["partial_result"] == "途中まで"
        _recv_until(ws, lambda m: m.get("type") == "say")
        assert prompts
        assert "タイムアウトしましたが途中経過: 途中まで" in prompts[0]


def test_ws_submit_depends_on_passes_resolver_and_rejects_unknown(
    tmp_path, monkeypatch, caplog
):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    dep = store.create(goal="元", task="元", timeout_sec=60.0)
    store.mark_done(dep, ok=True, result="元の結果")
    fake_mgr = FakeManager()
    n = 0

    def handler(req):
        nonlocal n
        n += 1
        if n == 1:
            return _tool_lines_args(
                json.dumps(
                    {"task": "次", "timeout_sec": 60, "depends_on": dep}
                ),
                preface="やるね。",
            )
        return _tool_lines_args(
            json.dumps(
                {"task": "未知", "timeout_sec": 60, "depends_on": "task-999"}
            ),
            preface="だめだね。",
        )

    _setup_ws(monkeypatch, fake_mgr, handler)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        _send_utterance(ws)
        seen = _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "started"
        )
        tid = seen[-1]["id"]
        sub = fake_mgr.submissions[0]
        assert sub["depends_on"] == dep
        assert sub["dep_resolver"](dep)["result"] == "元の結果"
        assert store.get(tid)["depends_on"] == dep
        ws.send_json({"type": "playback_done"})
        _recv_until(ws, lambda m: m.get("type") == "state" and m.get("value") == "listening")
        _send_utterance(ws)
        sess = server._current
        deadline = time.time() + 2.0
        events = []
        while time.time() < deadline:
            if sess._log_path.is_file():
                events = [
                    json.loads(line)
                    for line in sess._log_path.read_text(encoding="utf-8").splitlines()
                ]
                if any(
                    e.get("type") == "delegate_action"
                    and e.get("action") == "submit"
                    and e.get("error")
                    for e in events
                ):
                    break
            time.sleep(0.02)
        assert len(fake_mgr.submissions) == 1
        assert any(
            "unknown dependency: task-999" in str(e.get("error") or "")
            for e in events
            if e.get("type") == "delegate_action"
        )


def test_handle_delegate_action_status_search_and_steer_missing(
    tmp_path, monkeypatch
):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    fake_mgr = FakeManager()
    monkeypatch.setattr(server, "_get_subagent", lambda: fake_mgr)
    tid = store.create(goal="天気", task="東京の天気を調べる", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ", attempts=1)
    sess = server.Session()
    logs = []
    sess._log_event = logs.append
    events = []
    sess.emit = lambda msg, log=True: events.append(msg)

    out = sess._handle_delegate_action("status", tid)
    assert f"id={tid}" in out and "status=done" in out and "attempts=1" in out
    assert "result=晴れ" in out and "東京の天気を調べる" not in out
    out_all = sess._handle_delegate_action("status", "")
    assert tid in out_all
    out_search = sess._handle_delegate_action("search", "", query="晴れ")
    assert tid in out_search and "晴れ" in out_search
    out_missing = sess._handle_delegate_action("steer", "task-999", "x")
    assert "失敗" in out_missing
    assert events[-1]["type"] == "agent_log" and events[-1]["kind"] == "steer"
    assert events[-1]["ok"] is False
    assert any(
        e.get("type") == "delegate_action" and e.get("action") == "status" for e in logs
    )
    assert any(
        e.get("type") == "delegate_action" and e.get("action") == "search" for e in logs
    )


def test_handle_report_llm_failure_emits_error_only(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    sess = server.Session()
    sess.active = True
    sess.state = "listening"
    events = []
    sess.emit = lambda msg, log=True: events.append(msg)
    sess._log_event = lambda msg: None

    def fail_stream(*args, **kwargs):
        raise server.LLMGenerationError("failed")
        yield ""

    monkeypatch.setattr(server, "generate_reply_stream", fail_stream)
    rep = {"id": "", "goal": "調べ物", "ok": True, "result": "結果", "error": ""}
    sess._handle_report(rep)
    assert sess.report_q.get_nowait() is rep
    assert not any(e.get("type") == "error" for e in events)
    events.clear()
    sess._handle_report(rep)
    assert sess.report_q.empty()
    assert not any(e.get("type") in ("assistant_text", "say") for e in events)
    errs = [e for e in events if e.get("type") == "error"]
    assert len(errs) == 1
    assert errs[0] == {"type": "error", "message": "応答の生成に失敗した"}


def test_report_tag_only_stream_emits_error_and_returns_listening(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setattr(server, "generate_reply_stream", lambda history, text: iter(["[amused]"]))
    monkeypatch.setattr(
        server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav"
    )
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
    }
    sess._handle_report(rep)
    assert sess.report_q.get_nowait() is rep
    assert not any(m.get("type") == "error" for m in emitted)
    emitted.clear()
    sess._handle_report(rep)
    assert sess.report_q.empty()
    assert not any(m.get("type") in ("assistant_text", "say") for m in emitted)
    assert any(m.get("type") == "error" for m in emitted)
    assert sess.state == "listening"


def test_report_generation_exception_requeues_then_succeeds(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ")
    calls = {"n": 0}

    def fake_stream(history, text):
        calls["n"] += 1
        if calls["n"] == 1:
            raise server.LLMGenerationError("failed")
        yield "晴れだよ。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    monkeypatch.setattr(
        server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav"
    )
    sess = server.Session()
    sess._log_event = lambda msg: None
    sess.active = True
    sess.state = "listening"
    emitted = []
    monkeypatch.setattr(sess, "emit", lambda msg, log=True: emitted.append(msg))
    rep = {"id": tid, "goal": "天気", "ok": True, "result": "晴れ", "error": ""}
    sess._handle_report(rep)
    assert sess.report_q.get_nowait() is rep
    assert not any(m.get("type") == "error" for m in emitted)
    assert not any(m.get("type") == "say" for m in emitted)
    assert store.get(tid)["reported"] is False
    sess._handle_report(rep)
    assert sess.report_q.empty()
    assert calls["n"] == 2
    assert [m["text"] for m in emitted if m.get("type") == "say"] == ["晴れだよ。"]
    assert not any(m.get("type") == "error" for m in emitted)
    assert store.get(tid)["reported"] is True


def test_report_empty_stream_retries_then_emits_error_and_acks(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ")
    calls = {"n": 0}

    def empty_stream(history, text):
        calls["n"] += 1
        return iter(())

    monkeypatch.setattr(server, "generate_reply_stream", empty_stream)
    sess = server.Session()
    sess._log_event = lambda msg: None
    sess.active = True
    sess.state = "listening"
    emitted = []
    monkeypatch.setattr(sess, "emit", lambda msg, log=True: emitted.append(msg))
    rep = {"id": tid, "goal": "天気", "ok": True, "result": "晴れ", "error": ""}
    sess._handle_report(rep)
    assert sess.report_q.get_nowait() is rep
    assert not any(m.get("type") == "error" for m in emitted)
    assert store.get(tid)["reported"] is False
    sess._handle_report(rep)
    assert sess.report_q.empty()
    assert calls["n"] == 2
    assert len([m for m in emitted if m.get("type") == "error"]) == 1
    assert store.get(tid)["reported"] is True


def test_report_tts_exception_after_emit_emits_error_and_acks(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ")
    monkeypatch.setattr(server, "generate_reply_stream", lambda h, t: iter(["晴れだよ。"]))
    calls = {"n": 0}

    def fail_tts(text):
        calls["n"] += 1
        raise RuntimeError("tts down")

    monkeypatch.setattr(server, "synthesize_speech", fail_tts)
    sess = server.Session()
    sess._log_event = lambda msg: None
    sess.active = True
    sess.state = "listening"
    emitted = []
    monkeypatch.setattr(sess, "emit", lambda msg, log=True: emitted.append(msg))
    rep = {"id": tid, "goal": "天気", "ok": True, "result": "晴れ", "error": ""}
    sess._handle_report(rep)
    assert sess.report_q.empty()
    assert calls["n"] == 1
    assert not any(m.get("type") == "say" for m in emitted)
    assert len([m for m in emitted if m.get("type") == "error"]) == 1
    assert sess.state == "listening"
    assert [m for m in emitted if m.get("type") == "state"][-1] == {
        "type": "state",
        "value": "listening",
    }
    assert store.get(tid)["reported"] is True


def test_report_waits_for_recent_user_voice_and_state_reset_clears(
    tmp_path, monkeypatch
):
    _auth(tmp_path, monkeypatch)
    store = server.task_store.reset_task_store(tmp_path / "tasks.json")
    tid = store.create(goal="天気", task="天気", timeout_sec=60.0)
    store.mark_done(tid, ok=True, result="晴れ")
    calls = {"n": 0}

    def fake_stream(history, text):
        calls["n"] += 1
        yield "晴れだよ。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    monkeypatch.setattr(
        server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav"
    )
    sess = server.Session()
    sess.active = True
    sess.state = "listening"
    emitted = []
    monkeypatch.setattr(sess, "emit", lambda msg, log=True: emitted.append(msg))
    rep = {"id": tid, "goal": "天気", "ok": True, "result": "晴れ", "error": ""}
    sess._user_voice_ts = time.time()
    sess._handle_report(rep)
    assert sess.report_q.get_nowait() is rep
    assert calls["n"] == 0
    with sess._state_lock:
        sess._apply_state_locked("thinking")
        assert sess._user_voice_ts is None
        assert sess._user_holding is False
        sess._apply_state_locked("listening")
    sess._user_voice_ts = 10.0
    assert sess._user_busy_locked(10.0 + server.REPORT_SILENCE_SEC) is False
    assert sess._user_busy_locked(10.0 + server.REPORT_SILENCE_SEC - 0.01) is True
    sess._user_voice_ts = time.time() - server.REPORT_SILENCE_SEC - 0.001
    sess._handle_report(rep)
    assert sess.report_q.empty()
    assert calls["n"] == 1
    assert [m["text"] for m in emitted if m.get("type") == "say"] == ["晴れだよ。"]
    assert store.get(tid)["reported"] is True
