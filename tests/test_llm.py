import json
import logging

import pytest

import server


class FakeResp:
    def __init__(self, content, finish="stop", status=200):
        self.status_code = status
        self._content = content
        self._finish = finish

    def json(self):
        return {
            "choices": [
                {
                    "message": {"content": self._content},
                    "finish_reason": self._finish,
                }
            ]
        }


def _auth(tmp_path, monkeypatch):
    p = tmp_path / "auth.json"
    p.write_text(json.dumps({"litellm": {"key": "sk-test-do-not-log"}}), encoding="utf-8")
    monkeypatch.setattr(server, "AUTH_PATH", p)
    monkeypatch.setenv("AIZUCHI_NOUS_JSON", str(tmp_path / "no-nous.json"))
    server.nous.clear_cache()
    monkeypatch.delenv("AIZUCHI_LLM_MODEL", raising=False)
    monkeypatch.delenv("AZUCHI_LLM_MODEL", raising=False)


def test_default_model_and_max_tokens(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "json": json})
        return FakeResp("やあ、元気だよ。")

    monkeypatch.setattr(server.httpx, "post", fake_post)
    reply = server.generate_reply([], "こんにちは")
    assert reply == "やあ、元気だよ。"
    assert len(calls) == 1
    assert calls[0]["json"]["model"] == "opencode-go/deepseek-v4.1-flash"
    assert calls[0]["json"]["max_tokens"] == 512


def test_model_env_override(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setenv("AIZUCHI_LLM_MODEL", "custom/model")
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json)
        return FakeResp("うん。")

    monkeypatch.setattr(server.httpx, "post", fake_post)
    assert server.generate_reply([], "ねえ") == "うん。"
    assert calls[0]["model"] == "custom/model"


def test_empty_or_length_retries_once_then_raises(tmp_path, monkeypatch, caplog):
    _auth(tmp_path, monkeypatch)
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json)
        return FakeResp("", finish="length")

    monkeypatch.setattr(server.httpx, "post", fake_post)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(server.LLMGenerationError):
            server.generate_reply([], "こんにちは")
    assert len(calls) == 2
    assert "length" in caplog.text
    assert "sk-test-do-not-log" not in caplog.text


def test_retry_second_attempt_succeeds(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    responses = [FakeResp("", finish="length"), FakeResp("いいね、楽しそう。")]
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json)
        return responses.pop(0)

    monkeypatch.setattr(server.httpx, "post", fake_post)
    assert server.generate_reply([], "映画を見たんだ") == "いいね、楽しそう。"
    assert len(calls) == 2


def test_nonempty_length_returns_limited_content_without_retry(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    calls = []
    long_text = "一文目だよ。二文目だよ。三文目だよ。四文目だよ。"

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json)
        return FakeResp(long_text, finish="length")

    monkeypatch.setattr(server.httpx, "post", fake_post)
    assert server.generate_reply([], "長く話した") == "一文目だよ。二文目だよ。三文目だよ。"
    assert len(calls) == 1

def test_generate_reply_strips_leaked_dsml_markup(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    bar = "\uff5c"
    markup = (
        f"<{bar}DSML{bar} calls>\n"
        f'<{bar}DSML{bar} invoke name="set_avatar_emotion">\n'
        f'<{bar}DSML{bar} parameter name="emotion" string="true">happy'
        f"</{bar}DSML{bar} parameter>\n"
        f"</{bar}DSML{bar} invoke>\n"
        f"</{bar}DSML{bar} calls>"
    )
    monkeypatch.setattr(
        server.httpx, "post", lambda *a, **k: FakeResp("やあ。\n" + markup)
    )
    assert server.generate_reply([], "こんにちは") == "やあ。"

