
import json
import logging
import threading
import time

import numpy as np
import pytest

import server
from aizuchi.compact import SUMMARY_PREFIX

_BAR = "\uff5c"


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


class FakePostResp:
    def __init__(self, content, finish="stop", status=200):
        self.status_code = status
        self._content = content
        self._finish = finish

    def json(self):
        return {
            "choices": [
                {"message": {"content": self._content}, "finish_reason": self._finish}
            ]
        }


def _sse(obj):
    return "data: " + json.dumps(obj, ensure_ascii=False)


def _chunk(delta):
    return _sse({"choices": [{"delta": delta}]})


def _content_lines(text):
    return [_chunk({"content": ch}) for ch in text] + ["data: [DONE]"]


def _tool_call_lines(name, arguments, preface=None):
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
                        "function": {"name": name, "arguments": arguments},
                    }
                ]
            }
        )
    )
    lines.append("data: [DONE]")
    return lines


def _dsml_call(name, params):
    lines = [f"<{_BAR}DSML{_BAR} calls>", f'<{_BAR}DSML{_BAR} invoke name="{name}">']
    for pname, value, is_string in params:
        kind = "true" if is_string else "false"
        lines.append(
            f'<{_BAR}DSML{_BAR} parameter name="{pname}" string="{kind}">'
            f"{value}</{_BAR}DSML{_BAR} parameter>"
        )
    lines.append(f"</{_BAR}DSML{_BAR} invoke>")
    lines.append(f"</{_BAR}DSML{_BAR} calls>")
    return "\n".join(lines)


def _auth(tmp_path, monkeypatch):
    p = tmp_path / "auth.json"
    p.write_text(json.dumps({"litellm": {"key": "sk-test-do-not-log"}}), encoding="utf-8")
    monkeypatch.setattr(server, "AUTH_PATH", p)
    monkeypatch.setattr(server, "SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setenv("AIZUCHI_NOUS_JSON", str(tmp_path / "no-nous.json"))
    server.nous.clear_cache()
    server._persona_prompt_cache = None
    server._persona_prompt_fn = None
    monkeypatch.delenv("AIZUCHI_LLM_MODEL", raising=False)
    monkeypatch.delenv("AZUCHI_LLM_MODEL", raising=False)
    monkeypatch.setenv("AIZUCHI_AGENT_ENABLED", "1")


@pytest.fixture(autouse=True)
def _isolate_task_store(tmp_path):
    server.task_store.reset_task_store(tmp_path / "tasks.json")
    yield
    server.task_store.reset_task_store(None)


def _wait_until(pred, timeout=4.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return False


def _make_session(monkeypatch, history=None):
    monkeypatch.setattr(server, "transcribe", lambda audio: "今の発話")
    monkeypatch.setattr(
        server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav"
    )
    sess = server.Session()
    sess.active = True
    sess.state = "listening"
    if history is not None:
        with sess._state_lock:
            sess.history = [dict(m) for m in history]
    emitted = []
    monkeypatch.setattr(sess, "emit", lambda msg, log=True: emitted.append(dict(msg)))
    return sess, emitted


def _start_turn_thread(sess):
    t = threading.Thread(target=sess._turn_loop, daemon=True)
    t.start()
    return t


def _stop_turn_thread(sess, t):
    sess._stop.set()
    sess.turn_q.put(None)
    t.join(timeout=2.0)


def _enqueue_turn(sess, gen=0):
    sess.turn_q.put(
        (
            np.zeros(1600, dtype=np.float32),
            {"t_speech_end": time.monotonic(), "t_trigger": time.monotonic()},
            gen,
        )
    )


def _finish_turn(sess, expect_len):
    assert _wait_until(
        lambda: len(sess.history) == expect_len
    ), f"history len={len(sess.history)} expected={expect_len}"
    sess._handle_json(json.dumps({"type": "playback_done"}))
    assert _wait_until(lambda: sess.state == "listening")


def _history_pair(prefix, n=4, size=20):
    hist = []
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        hist.append({"role": role, "content": (prefix + str(i))[:size] + "あ" * max(0, size - 4)})
    return hist


def _read_jsonl(sess):
    if not sess._log_path.exists():
        return []
    return [
        json.loads(line)
        for line in sess._log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_llm_summarize_reuses_llm_settings_filter_and_timeout(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    calls = []
    content = (
        f"<{_BAR}DSML{_BAR} function_calls>ゴミ"
        f"</{_BAR}DSML{_BAR} function_calls>要約"
    )

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "json": json, "timeout": timeout})
        return FakePostResp(content)

    monkeypatch.setattr(server.httpx, "post", fake_post)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "会話"},
    ]
    assert server._llm_summarize(messages) == "要約"
    assert calls[0]["url"].endswith("/chat/completions")
    assert calls[0]["json"]["messages"] == messages
    assert "tools" not in calls[0]["json"]
    assert calls[0]["timeout"] == 60.0
    assert calls[0]["json"]["max_tokens"] == 1024

    monkeypatch.setenv("AIZUCHI_COMPACT_TIMEOUT_SEC", "5")
    assert server._llm_summarize(messages) == "要約"
    assert calls[1]["timeout"] == 5.0


def test_auto_compaction_replaces_history_and_reaches_next_generate(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setenv("AIZUCHI_CONTEXT_WINDOW", "200")
    monkeypatch.setenv("AIZUCHI_COMPACT_RESERVE_TOKENS", "50")
    monkeypatch.setenv("AIZUCHI_COMPACT_KEEP_RECENT_TOKENS", "20")
    summarizer_calls = []

    def fake_summarize(messages):
        summarizer_calls.append(messages)
        return "## 目的\n- 自動要約本文"

    monkeypatch.setattr(server, "_llm_summarize", fake_summarize)
    history = _history_pair("初", n=8, size=30)
    seen = []

    def fake_generate(hist, text):
        seen.append([dict(m) for m in hist])
        yield "了解。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_generate)
    sess, emitted = _make_session(monkeypatch, history)
    t = _start_turn_thread(sess)
    try:
        _enqueue_turn(sess)
        assert _wait_until(
            lambda: len(seen) >= 1 and len(sess.history) == 5
        ), f"seen={len(seen)} hist={len(sess.history)}"
        assert len(summarizer_calls) == 1
        assert sess.history[0]["role"] == "user"
        assert sess.history[0]["content"].startswith(SUMMARY_PREFIX)
        assert "自動要約本文" in sess.history[0]["content"]
        assert seen[0][0]["content"].startswith(SUMMARY_PREFIX)
        assert len(seen[0]) == 3  # summary + kept user/assistant
        sess._handle_json(json.dumps({"type": "playback_done"}))
        assert _wait_until(lambda: sess.state == "listening")

        _enqueue_turn(sess)
        assert _wait_until(lambda: len(seen) >= 2 and len(sess.history) == 7)
        assert len(summarizer_calls) == 1  # no re-compaction on next turn
        assert seen[1][0]["content"].startswith(SUMMARY_PREFIX)
    finally:
        _stop_turn_thread(sess, t)

    compacted = [m for m in emitted if m.get("type") == "context_compacted"]
    assert len(compacted) == 1
    assert compacted[0]["auto"] is True
    assert compacted[0]["tokens_before"] > compacted[0]["tokens_after"]
    assert compacted[0]["removed_messages"] == 6
    assert compacted[0]["summary_length"] == len("## 目的\n- 自動要約本文")
    spoken = [
        m.get("text", "")
        for m in emitted
        if m.get("type") in ("assistant_text", "say")
    ]
    assert spoken and all("自動要約本文" not in s for s in spoken)
    log = _read_jsonl(sess)
    compacts = [e for e in log if e.get("type") == "compact"]
    assert len(compacts) == 1
    assert compacts[0]["auto"] is True
    assert compacts[0]["error"] is None
    assert compacts[0]["tokens_before"] > compacts[0]["tokens_after"]
    assert "自動要約本文" not in sess._log_path.read_text(encoding="utf-8")


def test_below_threshold_does_not_compact(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setenv("AIZUCHI_CONTEXT_WINDOW", "128000")
    calls = []
    monkeypatch.setattr(
        server, "_llm_summarize", lambda messages: calls.append(messages) or "要約"
    )
    history = [
        {"role": "user", "content": "前"},
        {"role": "assistant", "content": "あ"},
    ]
    seen = []

    def fake_generate(hist, text):
        seen.append([dict(m) for m in hist])
        yield "うん。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_generate)
    sess, emitted = _make_session(monkeypatch, history)
    t = _start_turn_thread(sess)
    try:
        _enqueue_turn(sess)
        assert _wait_until(lambda: len(seen) >= 1 and len(sess.history) == 4)
    finally:
        _stop_turn_thread(sess, t)
    assert calls == []
    assert seen[0] == history
    assert sess.history[:2] == history
    assert not [m for m in emitted if m.get("type") == "context_compacted"]
    assert not [e for e in _read_jsonl(sess) if e.get("type") == "compact"]


def test_summarizer_failure_keeps_history_and_conversation(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setenv("AIZUCHI_CONTEXT_WINDOW", "200")
    monkeypatch.setenv("AIZUCHI_COMPACT_RESERVE_TOKENS", "50")
    monkeypatch.setenv("AIZUCHI_COMPACT_KEEP_RECENT_TOKENS", "20")
    calls = []

    def fake_summarize(messages):
        calls.append(messages)
        raise RuntimeError("boom")

    monkeypatch.setattr(server, "_llm_summarize", fake_summarize)
    history = _history_pair("初", n=8, size=30)
    seen = []

    def fake_generate(hist, text):
        seen.append([dict(m) for m in hist])
        yield "通常会話。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_generate)
    sess, emitted = _make_session(monkeypatch, history)
    t = _start_turn_thread(sess)
    try:
        _enqueue_turn(sess)
        assert _wait_until(lambda: len(seen) >= 1 and len(sess.history) == 10)
    finally:
        _stop_turn_thread(sess, t)
    assert len(calls) == 1
    assert seen[0] == history
    assert sess.history[:8] == history
    assert sess.history[-2:] == [
        {"role": "user", "content": "今の発話"},
        {"role": "assistant", "content": "通常会話。"},
    ]
    assert not [m for m in emitted if m.get("type") == "context_compacted"]
    compacts = [e for e in _read_jsonl(sess) if e.get("type") == "compact"]
    assert len(compacts) == 1
    assert compacts[0]["auto"] is True
    assert "boom" in compacts[0]["error"]
    assert any(m.get("text") == "通常会話。" for m in emitted if m.get("type") == "say")


def test_history_not_truncated_after_eleven_turns(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setenv("AIZUCHI_CONTEXT_WINDOW", "1000000")
    monkeypatch.setenv("AIZUCHI_COMPACT_RESERVE_TOKENS", "1000")
    calls = []
    monkeypatch.setattr(
        server, "_llm_summarize", lambda messages: calls.append(messages) or "要約"
    )

    def fake_generate(hist, text):
        yield "了解。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_generate)
    sess, _ = _make_session(monkeypatch, [])
    t = _start_turn_thread(sess)
    try:
        for i in range(11):
            _enqueue_turn(sess)
            _finish_turn(sess, (i + 1) * 2)
    finally:
        _stop_turn_thread(sess, t)
    assert len(sess.history) == 22
    assert calls == []
    assert all(
        not m["content"].startswith(SUMMARY_PREFIX) for m in sess.history
    )


@pytest.mark.parametrize("mode", ["structured", "dsml"])
def test_compact_context_tool_force_compacts_and_emits_events(
    tmp_path, monkeypatch, mode
):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setenv("AIZUCHI_CONTEXT_WINDOW", "1000000")
    monkeypatch.setenv("AIZUCHI_COMPACT_KEEP_RECENT_TOKENS", "5")
    summary = "## 目的\n- 手動要約本文"
    summarizer_calls = []
    monkeypatch.setattr(
        server,
        "_llm_summarize",
        lambda messages: summarizer_calls.append(messages) or summary,
    )
    history = _history_pair("前", n=4, size=20)
    args = json.dumps({"instructions": "決定だけ残して"}, ensure_ascii=False)
    if mode == "structured":
        first = _tool_call_lines("compact_context", args)
    else:
        dsml = _dsml_call("compact_context", [("instructions", "決定だけ残して", True)])
        first = [_chunk({"content": dsml}), "data: [DONE]"]
    responses = [first, _content_lines("圧縮したよ。")]
    llm_calls = []

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        llm_calls.append(json)
        return FakeStreamResp(responses.pop(0))

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    sess, emitted = _make_session(monkeypatch, history)
    t = _start_turn_thread(sess)
    try:
        _enqueue_turn(sess)
        assert _wait_until(
            lambda: sess.history
            and sess.history[0]["content"].startswith(SUMMARY_PREFIX)
        ), f"hist={sess.history!r} emitted={emitted!r}"
    finally:
        _stop_turn_thread(sess, t)
    assert len(responses) == 0  # follow-up turn was used for tool-only call
    assert len(summarizer_calls) == 1
    assert "決定だけ残して" in summarizer_calls[0][1]["content"]
    assert sess.history[0]["content"] == SUMMARY_PREFIX + summary
    assert [t["function"]["name"] for t in llm_calls[0]["tools"]] == [
        "delegate_task",
        "set_avatar_emotion",
        "compact_context",
    ]
    compacted = [m for m in emitted if m.get("type") == "context_compacted"]
    assert len(compacted) == 1
    assert compacted[0]["auto"] is False
    assert compacted[0]["summary_length"] == len(summary)
    assert compacted[0]["removed_messages"] >= 1
    spoken = [
        m.get("text", "")
        for m in emitted
        if m.get("type") in ("assistant_text", "say")
    ]
    assert spoken and all(t == "圧縮したよ。" for t in spoken)
    assert all("手動要約本文" not in t for t in spoken)
    log = _read_jsonl(sess)
    compacts = [e for e in log if e.get("type") == "compact"]
    assert len(compacts) == 1
    assert compacts[0]["auto"] is False
    assert compacts[0]["instructions"] == "決定だけ残して"
    assert compacts[0]["error"] is None
    assert "手動要約本文" not in sess._log_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "bad_args",
    [
        '{"instructions": 123}',
        '{"instructions": ["x"]}',
        json.dumps({"instructions": "あ" * 501}, ensure_ascii=False),
        "{not-json",
    ],
)
def test_compact_context_invalid_args_not_executed(
    tmp_path, monkeypatch, caplog, bad_args
):
    _auth(tmp_path, monkeypatch)
    calls = []

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        return FakeStreamResp(
            _tool_call_lines("compact_context", bad_args, preface="うん。")
        )

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    monkeypatch.setattr(
        server, "_llm_summarize", lambda messages: calls.append(messages) or "要約"
    )
    compact_requests = []
    with caplog.at_level(logging.WARNING):
        out = list(
            server.generate_reply_stream(
                [], "やあ", compact_requests=compact_requests
            )
        )
    assert out == ["うん。"]
    assert compact_requests == []
    assert calls == []
    assert "compact_context arguments invalid" in caplog.text


def test_report_turn_auto_compacts_and_keeps_over_ten_history(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setenv("AIZUCHI_CONTEXT_WINDOW", "250")
    monkeypatch.setenv("AIZUCHI_COMPACT_RESERVE_TOKENS", "10")
    monkeypatch.setenv("AIZUCHI_COMPACT_KEEP_RECENT_TOKENS", "200")
    summary = "## 目的\n- レポート要約本文"
    monkeypatch.setattr(server, "_llm_summarize", lambda messages: summary)
    history = _history_pair("旧", n=14, size=20)
    seen = []

    def fake_generate(hist, text):
        seen.append([dict(m) for m in hist])
        yield "報告です。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_generate)
    sess, emitted = _make_session(monkeypatch, history)
    monkeypatch.setattr(sess, "_closed", False)
    sess._handle_report(
        {
            "id": "task-1",
            "goal": "調べ物",
            "ok": True,
            "result": "結果",
            "error": "",
            "task": "調べ物",
        }
    )
    assert len(seen) == 1
    assert seen[0][0]["content"] == SUMMARY_PREFIX + summary
    assert len(seen[0]) >= 11  # summary + kept recent (>= 10)
    assert len(sess.history) == len(seen[0]) + 2  # + report user/assistant
    assert len(sess.history) > 10  # not truncated
    assert sess.history[-2:] == [
        {"role": "user", "content": "（システム通知：サブエージェントの結果が届いた）"},
        {"role": "assistant", "content": "報告です。"},
    ]
    compacted = [m for m in emitted if m.get("type") == "context_compacted"]
    assert len(compacted) == 1 and compacted[0]["auto"] is True
    spoken = [
        m.get("text", "")
        for m in emitted
        if m.get("type") in ("assistant_text", "say")
    ]
    assert all("レポート要約本文" not in s for s in spoken)
    compacts = [e for e in _read_jsonl(sess) if e.get("type") == "compact"]
    assert len(compacts) == 1
    assert compacts[0]["auto"] is True
    assert compacts[0]["error"] is None
    assert "レポート要約本文" not in sess._log_path.read_text(encoding="utf-8")



def test_compact_context_default_keep_short_history_succeeds(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.delenv("AIZUCHI_COMPACT_KEEP_RECENT_TOKENS", raising=False)
    monkeypatch.setenv("AIZUCHI_CONTEXT_WINDOW", "1000000")
    summary = "## 目的\n- 既定keep手動要約"
    summarizer_calls = []
    monkeypatch.setattr(
        server,
        "_llm_summarize",
        lambda messages: summarizer_calls.append(messages) or summary,
    )
    history = _history_pair("短", n=4, size=400)
    args = json.dumps({"instructions": "既定設定で圧縮"}, ensure_ascii=False)
    responses = [
        _tool_call_lines("compact_context", args),
        _content_lines("会話を圧縮するね。"),
    ]

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        return FakeStreamResp(responses.pop(0))

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    sess, emitted = _make_session(monkeypatch, history)
    t = _start_turn_thread(sess)
    try:
        _enqueue_turn(sess)
        assert _wait_until(
            lambda: sess.history
            and sess.history[0]["content"].startswith(SUMMARY_PREFIX)
        ), f"hist={sess.history!r} emitted={emitted!r}"
    finally:
        _stop_turn_thread(sess, t)
    assert len(summarizer_calls) == 1
    assert "既定設定で圧縮" in summarizer_calls[0][1]["content"]
    assert sess.history[0]["content"] == SUMMARY_PREFIX + summary
    assert len(sess.history) > 1  # recent kept
    compacted = [m for m in emitted if m.get("type") == "context_compacted"]
    assert len(compacted) == 1
    assert compacted[0]["auto"] is False
    assert compacted[0]["compacted"] is True
    assert compacted[0]["removed_messages"] == 2
    assert compacted[0]["tokens_after"] < compacted[0]["tokens_before"]
    assert not [m for m in emitted if m.get("type") == "error"]
    compacts = [e for e in _read_jsonl(sess) if e.get("type") == "compact"]
    assert len(compacts) == 1
    assert compacts[0]["error"] is None
    assert compacts[0]["instructions"] == "既定設定で圧縮"


def test_manual_compact_nothing_to_compact_is_info_not_error(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    sess, emitted = _make_session(
        monkeypatch, [{"role": "user", "content": "短い"}]
    )
    sess._apply_manual_compaction([{"instructions": "x"}], 0)
    assert sess.history == [{"role": "user", "content": "短い"}]
    compacted = [m for m in emitted if m.get("type") == "context_compacted"]
    assert len(compacted) == 1
    assert compacted[0]["auto"] is False
    assert compacted[0]["compacted"] is False
    assert compacted[0]["removed_messages"] == 0
    assert not [m for m in emitted if m.get("type") == "error"]
    compacts = [e for e in _read_jsonl(sess) if e.get("type") == "compact"]
    assert len(compacts) == 1
    assert compacts[0]["error"] is None


def test_manual_compact_failure_speech_is_neutral_and_error_emitted(
    tmp_path, monkeypatch
):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setenv("AIZUCHI_CONTEXT_WINDOW", "1000000")
    history = _history_pair("前", n=4, size=50)

    def fake_summarize(messages):
        raise RuntimeError("boom")

    monkeypatch.setattr(server, "_llm_summarize", fake_summarize)
    args = json.dumps({"instructions": "失敗確認"}, ensure_ascii=False)
    responses = [
        _tool_call_lines("compact_context", args),
        _content_lines("会話を圧縮するね。"),
    ]

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        return FakeStreamResp(responses.pop(0))

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    sess, emitted = _make_session(monkeypatch, history)
    t = _start_turn_thread(sess)
    try:
        _enqueue_turn(sess)
        assert _wait_until(
            lambda: any(
                m.get("type") == "error"
                and m.get("message") == "会話の圧縮に失敗した"
                for m in emitted
            )
        ), f"emitted={emitted!r}"
    finally:
        _stop_turn_thread(sess, t)
    spoken = [
        m.get("text", "")
        for m in emitted
        if m.get("type") in ("assistant_text", "say")
    ]
    assert spoken and all(s == "会話を圧縮するね。" for s in spoken)
    assert all("圧縮したよ" not in s for s in spoken)
    assert not [m for m in emitted if m.get("type") == "context_compacted"]
    assert sess.history[:4] == history
    assert all(not m["content"].startswith(SUMMARY_PREFIX) for m in sess.history)
    assert len(sess.history) == 6
    compacts = [e for e in _read_jsonl(sess) if e.get("type") == "compact"]
    assert len(compacts) == 1
    assert "boom" in compacts[0]["error"]
    assert compacts[0]["instructions"] == "失敗確認"


def test_compaction_failure_discarded_after_generation_change(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setenv("AIZUCHI_CONTEXT_WINDOW", "200")
    monkeypatch.setenv("AIZUCHI_COMPACT_RESERVE_TOKENS", "50")
    history = _history_pair("初", n=8, size=30)
    sess, emitted = _make_session(monkeypatch, history)

    def fake_summarize(messages):
        with sess._state_lock:
            sess._gen += 1
        raise RuntimeError("boom")

    monkeypatch.setattr(server, "_llm_summarize", fake_summarize)
    sess._apply_manual_compaction([{"instructions": "bargein"}], 0)
    assert emitted == []
    assert not [e for e in _read_jsonl(sess) if e.get("type") == "compact"]

    sess2, emitted2 = _make_session(monkeypatch, history)

    def fake_summarize_auto(messages):
        with sess2._state_lock:
            sess2._gen += 1
        raise RuntimeError("boom2")

    monkeypatch.setattr(server, "_llm_summarize", fake_summarize_auto)
    out = sess2._auto_compact_history(0)
    assert out == history
    assert emitted2 == []
    assert not [e for e in _read_jsonl(sess2) if e.get("type") == "compact"]


def test_duplicate_compact_context_only_first_appended(tmp_path, monkeypatch, caplog):
    _auth(tmp_path, monkeypatch)
    lines = [
        _chunk({"content": "うん。"}),
        _chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_0",
                        "function": {
                            "name": "compact_context",
                            "arguments": json.dumps(
                                {"instructions": "first"}, ensure_ascii=False
                            ),
                        },
                    },
                    {
                        "index": 1,
                        "id": "call_1",
                        "function": {
                            "name": "compact_context",
                            "arguments": json.dumps(
                                {"instructions": "second"}, ensure_ascii=False
                            ),
                        },
                    },
                ]
            }
        ),
        "data: [DONE]",
    ]

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        return FakeStreamResp(lines)

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    compact_requests = []
    with caplog.at_level(logging.WARNING):
        out = list(
            server.generate_reply_stream(
                [], "やあ", compact_requests=compact_requests
            )
        )
    assert out == ["うん。"]
    assert compact_requests == [{"instructions": "first"}]
    assert "duplicate compact_context ignored" in caplog.text

