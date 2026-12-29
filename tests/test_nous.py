import json
import logging

import pytest
import httpx

import server
from aizuchi import nous


class FakeResp:
    def __init__(self, data=None, status=200):
        self.status_code = status
        self._data = data

    def json(self):
        if isinstance(self._data, Exception):
            raise self._data
        return self._data


class FakeLlmResp:
    def __init__(self, content):
        self.status_code = 200
        self._content = content

    def json(self):
        return {
            "choices": [
                {"message": {"content": self._content}, "finish_reason": "stop"}
            ]
        }


@pytest.fixture(autouse=True)
def _reset_nous(monkeypatch):
    nous.clear_cache()
    server._persona_prompt_cache = None
    server._persona_prompt_fn = None
    monkeypatch.delenv("AIZUCHI_NOUS_ENABLED", raising=False)
    monkeypatch.delenv("AIZUCHI_NOUS_URL", raising=False)
    monkeypatch.delenv("AIZUCHI_NOUS_PERSONA", raising=False)
    monkeypatch.delenv("AIZUCHI_NOUS_TIMEOUT", raising=False)
    yield
    nous.clear_cache()
    server._persona_prompt_cache = None
    server._persona_prompt_fn = None


def _enable(tmp_path, monkeypatch):
    p = tmp_path / "nous.json"
    p.write_text(
        json.dumps(
            {
                "nous": {
                    "url": "http://nous.test",
                    "persona": "herta",
                    "apiKey": "sk-nous-test-do-not-log",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AIZUCHI_NOUS_JSON", str(p))


def test_config_prompt_cached(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch)
    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append({"url": url, "headers": headers, "timeout": timeout})
        return FakeResp({"system_prompt": "PERSONA_PROMPT"})

    monkeypatch.setattr(nous.httpx, "get", fake_get)
    assert nous.persona_prompt() == "PERSONA_PROMPT"
    assert nous.persona_prompt() == "PERSONA_PROMPT"
    assert len(calls) == 1
    assert calls[0]["url"] == "http://nous.test/api/chat/herta/config"
    assert calls[0]["headers"]["Accept"] == "application/json"
    assert calls[0]["headers"]["Authorization"].startswith("Bearer ")
    assert calls[0]["timeout"] > 0


def test_failure_returns_fallback_and_empty_recall(tmp_path, monkeypatch, caplog):
    _enable(tmp_path, monkeypatch)

    def fail_get(url, headers=None, timeout=None):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(nous.httpx, "get", fail_get)
    with caplog.at_level(logging.WARNING):
        assert nous.persona_prompt() == nous.FALLBACK_PROMPT
        assert nous.recall("何か") == ""
    assert "sk-nous-test-do-not-log" not in caplog.text

    def bad_json_get(url, headers=None, timeout=None):
        return FakeResp(ValueError("bad json"))

    monkeypatch.setattr(nous.httpx, "get", bad_json_get)
    assert nous.persona_prompt() == nous.FALLBACK_PROMPT
    assert nous.recall("何か") == ""


def test_missing_nous_json_disables_nous(tmp_path, monkeypatch):
    monkeypatch.setenv("AIZUCHI_NOUS_JSON", str(tmp_path / "missing.json"))

    def boom(url, headers=None, timeout=None):
        raise AssertionError("must not call HTTP when disabled")

    monkeypatch.setattr(nous.httpx, "get", boom)
    assert nous.persona_prompt() == nous.FALLBACK_PROMPT
    assert nous.recall("こんにちは") == ""

    _enable(tmp_path, monkeypatch)
    monkeypatch.setenv("AIZUCHI_NOUS_ENABLED", "0")
    assert nous.persona_prompt() == nous.FALLBACK_PROMPT
    assert nous.recall("こんにちは") == ""


def test_generate_reply_injects_persona_and_recall(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch)
    get_calls = []

    def fake_get(url, headers=None, timeout=None):
        get_calls.append(url)
        if "/api/chat/" in url:
            return FakeResp({"system_prompt": "PERSONA_MARK"})
        assert "/api/search/herta" in url
        assert "q=" in url and "limit=3" in url
        return FakeResp({"injection": "[NOUS CONTEXT]\nMEMORY_MARK", "edges": []})

    monkeypatch.setattr(nous.httpx, "get", fake_get)
    monkeypatch.setattr(server, "_llm_settings", lambda: ("http://llm.test/v1", "k", "m"))
    posted = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted.append(json)
        return FakeLlmResp("やあ。")

    monkeypatch.setattr(server.httpx, "post", fake_post)
    history = [
        {"role": "user", "content": "前の話"},
        {"role": "assistant", "content": "そうだね"},
    ]
    assert server.generate_reply(history, "今日の話") == "やあ。"
    assert len(get_calls) == 2
    messages = posted[0]["messages"]
    assert messages[0]["role"] == "system"
    system = messages[0]["content"]
    assert "PERSONA_MARK" in system
    assert "[NOUS CONTEXT]" not in system
    assert "MEMORY_MARK" not in system
    user_msg = messages[-1]["content"]
    assert user_msg.startswith("今日の話")
    assert "【回想（Nous）】" in user_msg
    assert "[NOUS CONTEXT]" in user_msg
    assert "MEMORY_MARK" in user_msg
    assert messages[1:-1] == history


def test_generate_reply_still_answers_when_nous_fails(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch)
    monkeypatch.setattr(
        nous.httpx,
        "get",
        lambda url, headers=None, timeout=None: (_ for _ in ()).throw(
            RuntimeError("nous down")
        ),
    )
    monkeypatch.setattr(server, "_llm_settings", lambda: ("http://llm.test/v1", "k", "m"))
    posted = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted.append(json)
        return FakeLlmResp("普通の返事。")

    monkeypatch.setattr(server.httpx, "post", fake_post)
    assert server.generate_reply([], "ねえ") == "普通の返事。"
    assert nous.FALLBACK_PROMPT in posted[0]["messages"][0]["content"]
