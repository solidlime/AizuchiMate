import json
import logging

import pytest

import server


class FakeStreamResp:
    def __init__(self, lines, status=200, fail_after=None):
        self.status_code = status
        self._lines = lines
        self._fail_after = fail_after
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        return False

    def iter_lines(self):
        for i, line in enumerate(self._lines):
            if self._fail_after is not None and i >= self._fail_after:
                raise RuntimeError("stream broke")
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


def test_llm_attempt_stream_yields_content_only(tmp_path, monkeypatch, caplog):
    _auth(tmp_path, monkeypatch)
    lines = [
        _chunk({"reasoning_content": "考え中"}),
        _chunk({"content": None}),
        _chunk({"content": "やあ"}),
        _chunk({"content": "。"}),
        _chunk({"content": "元気？"}),
        "data: [DONE]",
        _chunk({"content": "after done"}),
    ]
    calls = []

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        calls.append({"method": method, "url": url, "json": json, "timeout": timeout})
        return FakeStreamResp(lines)

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    with caplog.at_level(logging.WARNING):
        out = list(
            server._llm_attempt_stream(
                "http://x/v1", "sk-test-do-not-log", "m", [{"role": "user", "content": "hi"}]
            )
        )
    assert out == ["やあ", "。", "元気？"]
    assert calls[0]["method"] == "POST"
    assert calls[0]["url"] == "http://x/v1/chat/completions"
    assert calls[0]["json"]["stream"] is True
    assert "sk-test-do-not-log" not in caplog.text


def test_llm_attempt_stream_http_error_and_bad_format_raise(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setattr(
        server.httpx, "stream", lambda *a, **k: FakeStreamResp([], status=500)
    )
    with pytest.raises(Exception):
        list(server._llm_attempt_stream("http://x/v1", "k", "m", []))
    monkeypatch.setattr(
        server.httpx,
        "stream",
        lambda *a, **k: FakeStreamResp(["data: {not-json"]),
    )
    with pytest.raises(Exception):
        list(server._llm_attempt_stream("http://x/v1", "k", "m", []))


def test_llm_attempt_stream_midstream_failure_stops_quietly(tmp_path, monkeypatch, caplog):
    _auth(tmp_path, monkeypatch)
    lines = [_chunk({"content": "やあ。"}), _chunk({"content": "元気？"})]
    monkeypatch.setattr(
        server.httpx, "stream", lambda *a, **k: FakeStreamResp(lines, fail_after=1)
    )
    with caplog.at_level(logging.WARNING):
        out = list(server._llm_attempt_stream("http://x/v1", "k", "m", []))
    assert out == ["やあ。"]
    assert "stream" in caplog.text or "RuntimeError" in caplog.text


def test_generate_reply_stream_sentences_limited_to_three(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    deltas = ["やあ", "。", "元気", "？", "今日もいい天気だね。", "四文目だよ。"]
    lines = [_chunk({"reasoning_content": "考え中"})]
    lines += [_chunk({"content": d}) for d in deltas]
    lines.append("data: [DONE]")
    opened = []

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        resp = FakeStreamResp(lines)
        opened.append(resp)
        return resp

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    out = list(server.generate_reply_stream([], "こんにちは"))
    assert out == ["やあ。", "元気？", "今日もいい天気だね。"]
    assert "".join(out) == server._limit_llm_text("".join(deltas))
    assert len(opened) == 1
    assert opened[0].closed


@pytest.mark.parametrize(
    "status,lines",
    [
        (500, []),
        (200, ["data: [DONE]"]),
        (200, ["data: {not-json"]),
    ],
)
def test_generate_reply_stream_raises_after_two_failures(
    tmp_path, monkeypatch, status, lines
):
    _auth(tmp_path, monkeypatch)
    stream_calls = []

    def fake_stream(*a, **k):
        stream_calls.append(1)
        return FakeStreamResp(lines, status=status)

    monkeypatch.setattr(server.httpx, "stream", fake_stream)
    post_calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        post_calls.append(json)
        return FakePostResp("使われない応答。")

    monkeypatch.setattr(server.httpx, "post", fake_post)
    with pytest.raises(server.LLMGenerationError):
        list(server.generate_reply_stream([], "こんにちは"))
    assert len(stream_calls) == 2
    assert len(post_calls) == 0


def test_generate_reply_stream_passthrough_when_generate_reply_patched(monkeypatch):
    monkeypatch.setattr(server, "generate_reply", lambda history, text: "やあ。元気？")

    def boom(*a, **k):
        raise AssertionError("stream must not be called")

    monkeypatch.setattr(server.httpx, "stream", boom)
    assert list(server.generate_reply_stream([], "やあ")) == ["やあ。元気？"]


def test_generate_reply_stream_handles_delimiter_only_deltas(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    deltas = ["えっ", "！", "？", "本当…。", "一。", "二。"]
    lines = [_chunk({"content": d}) for d in deltas] + ["data: [DONE]"]
    monkeypatch.setattr(server.httpx, "stream", lambda *a, **k: FakeStreamResp(lines))
    out = list(server.generate_reply_stream([], "こんにちは"))
    full = "".join(deltas)
    assert out == ["えっ！", "？本当…。", "一。"]
    assert len(out) == 3
    assert "".join(out) == server._limit_llm_text(full)


def test_generate_reply_stream_drops_whitespace_between_sentences(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    lines = [
        _chunk({"content": "やあ。\n元気？"}),
        "data: [DONE]",
    ]
    monkeypatch.setattr(server.httpx, "stream", lambda *a, **k: FakeStreamResp(lines))
    assert list(server.generate_reply_stream([], "こんにちは")) == ["やあ。", "元気？"]


def test_generate_reply_stream_accepts_non_generator_stream(tmp_path, monkeypatch, caplog):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setattr(
        server, "_llm_attempt_stream", lambda *a, **k: ["やあ。", "元気？"]
    )
    with caplog.at_level(logging.WARNING):
        out = list(server.generate_reply_stream([], "こんにちは"))
    assert out == ["やあ。", "元気？"]
    assert "failed" not in caplog.text
