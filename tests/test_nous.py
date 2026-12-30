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
    monkeypatch.delenv("AIZUCHI_RECALL_TOP_K", raising=False)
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
        assert "q=" in url and "limit=100" in url and "mode=hybrid" in url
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


def _mem(key, content, created_at):
    return {
        "memory": {
            "key": key,
            "content": content,
            "created_at": created_at,
        },
        "score": 0.9,
        "source": "hybrid",
    }


def _wiki(slug, title="T", excerpt="E"):
    return {"slug": slug, "title": title, "project": "p", "excerpt": excerpt, "score": 0.5}


def test_search_url_params(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch)
    urls = []

    def fake_get(url, headers=None, timeout=None):
        urls.append(url)
        return FakeResp({"results": [], "wiki": []})

    monkeypatch.setattr(nous.httpx, "get", fake_get)
    assert nous.search("テスト 質問") == []
    assert len(urls) == 1
    url = urls[0]
    assert url.startswith("http://nous.test/api/search/herta?")
    assert "q=" in url and "limit=100" in url and "mode=hybrid" in url
    assert "date_range" not in url

    urls.clear()
    nous.search("x", mode="keyword")
    assert urls[0].endswith("&mode=keyword")


def test_memory_time_range_boundaries_jst(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch)
    payload = {
        "results": [
            _mem("before", "x", "2026-12-28T23:59:59+09:00"),
            _mem("start", "x", "2026-12-29T00:00:00+09:00"),
            _mem("end", "x", "2026-12-29T23:59:59+09:00"),
            _mem("after", "x", "2026-12-30T00:00:00+09:00"),
            _mem("naive", "x", "2026-12-29T12:00:00"),
            _mem("utc_start", "x", "2026-12-28T15:00:00+00:00"),
            _mem("utc_end", "x", "2026-12-29T14:59:59+00:00"),
            _mem("utc_after", "x", "2026-12-29T15:00:00+00:00"),
            _mem("nodate", "x", None),
        ],
        "wiki": [],
    }
    monkeypatch.setattr(
        nous.httpx, "get", lambda url, headers=None, timeout=None: FakeResp(payload)
    )
    items = nous.search("q", date_from="2026-12-29", date_to="2026-12-29")
    ids = {i.id for i in items}
    assert ids == {"start", "end", "naive", "utc_start", "utc_end"}
    assert all(i.date == "2026-12-29" for i in items)


def test_wiki_utc_to_jst_range_and_missing_updated(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch)
    payload = {
        "results": [_mem("m1", "mem", "2026-12-29T10:00:00+09:00")],
        "wiki": [_wiki(s) for s in ("a", "b", "c", "d", "e")],
    }
    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append(url)
        if "/api/wiki/" in url:
            return FakeResp(
                {
                    "wiki": [
                        {"slug": "a", "updated": "2026-12-28T15:00:00+00:00"},
                        {"slug": "b", "updated": "2026-12-28T14:59:59+00:00"},
                        {"slug": "c", "updated": "2026-12-29T15:00:00+00:00"},
                        {"slug": "d"},
                        {"slug": "e", "updated": "2026-12-29T14:59:59+00:00"},
                    ]
                }
            )
        return FakeResp(payload)

    monkeypatch.setattr(nous.httpx, "get", fake_get)
    items = nous.search("q", top_k=10, date_from="2026-12-29", date_to="2026-12-29")
    wiki_items = [i for i in items if i.kind == "wiki"]
    assert {i.id for i in wiki_items} == {"a", "e"}
    assert all(i.date == "2026-12-29" for i in wiki_items)
    wiki_calls = [u for u in calls if "/api/wiki/" in u]
    assert len(wiki_calls) == 1

    def fail_wiki(url, headers=None, timeout=None):
        if "/api/wiki/" in url:
            return FakeResp(None, status=500)
        return FakeResp(payload)

    monkeypatch.setattr(nous.httpx, "get", fail_wiki)
    items = nous.search("q", date_from="2026-12-29", date_to="2026-12-29")
    assert [i.id for i in items] == ["m1"]


def test_include_wiki_false_skips_wiki(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch)
    urls = []

    def fake_get(url, headers=None, timeout=None):
        urls.append(url)
        if "/api/wiki/" in url:
            raise AssertionError("must not fetch wiki list")
        return FakeResp(
            {
                "results": [_mem("m1", "mem", "2026-12-29T10:00:00+09:00")],
                "wiki": [_wiki("w1")],
            }
        )

    monkeypatch.setattr(nous.httpx, "get", fake_get)
    items = nous.search("q", include_wiki=False, date_from="2026-12-29")
    assert [i.kind for i in items] == ["memory"]
    assert len(urls) == 1


def test_rrf_merge_and_top_k(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch)
    payload = {
        "results": [
            _mem("m1", "c1", "2026-12-29T10:00:00+09:00"),
            _mem("m2", "c2", "2026-12-29T10:00:00+09:00"),
            _mem("m3", "c3", "2026-12-29T10:00:00+09:00"),
            _mem("m1", "c1-dup", "2026-12-29T10:00:00+09:00"),
        ],
        "wiki": [_wiki("w1"), _wiki("w2")],
    }
    monkeypatch.setattr(
        nous.httpx, "get", lambda url, headers=None, timeout=None: FakeResp(payload)
    )
    one = nous.search("q", top_k=1)
    assert [i.id for i in one] == ["m1"]
    five = nous.search("q", top_k=5)
    assert [i.id for i in five] == ["m1", "w1", "m2", "w2", "m3"]
    assert abs(five[0].score - 1 / 61) < 1e-12
    assert abs(five[2].score - 1 / 62) < 1e-12
    ten = nous.search("q", top_k=10)
    assert len(ten) == 5
    assert len(nous.search("q", top_k=5)) == 5
    assert [i.id for i in nous.search("q", top_k=3)] == ["m1", "w1", "m2"]


def test_recall_top_k_env(tmp_path, monkeypatch, caplog):
    _enable(tmp_path, monkeypatch)
    payload = {
        "results": [
            _mem(f"m{n}", f"c{n}", "2026-12-29T10:00:00+09:00") for n in range(25)
        ],
        "wiki": [_wiki("w1")],
    }
    monkeypatch.setattr(
        nous.httpx, "get", lambda url, headers=None, timeout=None: FakeResp(payload)
    )
    monkeypatch.setenv("AIZUCHI_RECALL_TOP_K", "2")
    assert len(nous.recall("q").splitlines()) == 2
    monkeypatch.setenv("AIZUCHI_RECALL_TOP_K", "0")
    assert len(nous.recall("q").splitlines()) == 1
    monkeypatch.setenv("AIZUCHI_RECALL_TOP_K", "99")
    assert len(nous.recall("q").splitlines()) == 20
    monkeypatch.setenv("AIZUCHI_RECALL_TOP_K", "abc")
    with caplog.at_level(logging.WARNING):
        assert len(nous.recall("q").splitlines()) == 5
    assert "AIZUCHI_RECALL_TOP_K" in caplog.text
    monkeypatch.delenv("AIZUCHI_RECALL_TOP_K")
    assert len(nous.recall("q").splitlines()) == 5
    assert len(nous.recall("q", 3).splitlines()) == 3


def test_legacy_injection_fallback(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch)
    monkeypatch.setattr(
        nous.httpx,
        "get",
        lambda url, headers=None, timeout=None: FakeResp({"injection": "LEGACY_MARK"}),
    )
    assert nous.recall("q") == "LEGACY_MARK"
    assert nous.search("q") == []
    monkeypatch.setattr(
        nous.httpx,
        "get",
        lambda url, headers=None, timeout=None: FakeResp({"edges": []}),
    )
    assert nous.recall("q") == ""


def test_recall_format_truncate_and_budget(tmp_path, monkeypatch):
    _enable(tmp_path, monkeypatch)
    long_content = "あ" * 300
    long_excerpt = "い" * 260
    payload = {
        "results": [_mem("k1", long_content, "2026-12-29T10:00:00+09:00")],
        "wiki": [_wiki("w1", "TITLE", long_excerpt)],
    }
    def fake_get(url, headers=None, timeout=None):
        if "/api/wiki/" in url:
            return FakeResp(
                [{"slug": "w1", "updated": "2026-12-29T01:00:00+00:00"}]
            )
        return FakeResp(payload)

    monkeypatch.setattr(nous.httpx, "get", fake_get)
    lines = nous.recall(
        "q", date_from="2026-12-29", date_to="2026-12-29"
    ).splitlines()
    assert lines[0] == f"- [memory 2026-12-29] {'あ' * 240} (k1)"
    assert lines[1] == f"- [wiki 2026-12-29] TITLE [w1] {'い' * 200}"

    many = {
        "results": [
            _mem(f"k{n}", "あ" * 300, "2026-12-29T10:00:00+09:00") for n in range(20)
        ],
        "wiki": [],
    }
    monkeypatch.setattr(
        nous.httpx, "get", lambda url, headers=None, timeout=None: FakeResp(many)
    )
    out = nous.recall("q", 20)
    assert 0 < len(out) <= 1500
    assert len(out.splitlines()) < 20


def test_search_failures_http_timeout_bad_json(tmp_path, monkeypatch, caplog):
    _enable(tmp_path, monkeypatch)
    with caplog.at_level(logging.WARNING):
        monkeypatch.setattr(
            nous.httpx,
            "get",
            lambda url, headers=None, timeout=None: FakeResp({}, status=500),
        )
        assert nous.recall("q") == ""
        assert nous.search("q") == []

        def timeout_get(url, headers=None, timeout=None):
            raise httpx.TimeoutException("timeout")

        monkeypatch.setattr(nous.httpx, "get", timeout_get)
        assert nous.recall("q") == ""
        assert nous.search("q") == []

        monkeypatch.setattr(
            nous.httpx,
            "get",
            lambda url, headers=None, timeout=None: FakeResp(ValueError("bad")),
        )
        assert nous.recall("q") == ""
        assert nous.search("q") == []
    assert "sk-nous-test-do-not-log" not in caplog.text
    assert "nous recall failed" in caplog.text

