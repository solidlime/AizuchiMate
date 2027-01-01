import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aizuchi import acting
import server


FAKE_WORKER = """
import json, sys, time

def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\\n")
    sys.stdout.flush()

emit({"ready": True})
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    text = str(req.get("text") or "")
    if text == "slow":
        time.sleep(5)
    if text == "boom":
        emit({"id": req.get("id"), "error": "ValueError: bad text"})
        continue
    ctx = str(req.get("context") or "")
    prefix = "[sad]" if ctx else "[excited]"
    emit({"id": req.get("id"), "tagged": prefix + text})
"""


def _fake_client(tmp_path, monkeypatch):
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    return acting.ActingTaggerClient(python=sys.executable, script=script)


def test_acting_worker_python_and_available(tmp_path, monkeypatch):
    monkeypatch.delenv("ACTING_TAGGER_PYTHON", raising=False)
    assert acting.acting_worker_python() == acting.ROOT / ".venv-acting/Scripts/python.exe"
    monkeypatch.setenv("ACTING_TAGGER_PYTHON", str(tmp_path / "py.exe"))
    assert acting.acting_worker_python() == tmp_path / "py.exe"
    monkeypatch.setattr(acting, "acting_worker_python", lambda: tmp_path / "nope.exe")
    assert acting.acting_available() is False
    monkeypatch.setattr(acting, "acting_worker_python", lambda: Path(sys.executable))
    assert acting.acting_available() is True


def test_client_tags_with_and_without_context(tmp_path, monkeypatch):
    monkeypatch.delenv("ACTING_TIMEOUT_SEC", raising=False)
    c = _fake_client(tmp_path, monkeypatch)
    try:
        assert c.tag("本当に？") == "[excited]本当に？"
        assert c.tag("本当に？", "直前の発言") == "[sad]本当に？"
    finally:
        c.close()


def test_client_error_response_returns_none_and_recovers(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTING_RETRY_COOLDOWN_SEC", "0")
    c = _fake_client(tmp_path, monkeypatch)
    try:
        assert c.tag("boom") is None
        assert c.tag("ok") == "[excited]ok"
    finally:
        c.close()


def test_client_timeout_returns_none_and_recovers(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTING_TIMEOUT_SEC", "0.4")
    monkeypatch.setenv("ACTING_RETRY_COOLDOWN_SEC", "0")
    c = _fake_client(tmp_path, monkeypatch)
    try:
        assert c.tag("slow") is None
        assert c.tag("ok") == "[excited]ok"
    finally:
        c.close()


def test_client_missing_python_returns_none(tmp_path, monkeypatch):
    c = acting.ActingTaggerClient(python=tmp_path / "missing.exe", script=tmp_path / "x.py")
    assert c.tag("本当に？") is None


def test_singleton_and_close(monkeypatch):
    acting.close_acting_tagger()
    a = acting.get_acting_tagger()
    b = acting.get_acting_tagger()
    assert a is b
    acting.close_acting_tagger()
    assert acting.get_acting_tagger() is not a
    acting.close_acting_tagger()


class FakeTagger:
    def __init__(self, result="[excited]"):
        self.result = result
        self.calls = []

    def tag(self, text, context=""):
        self.calls.append((text, context))
        if isinstance(self.result, Exception):
            raise self.result
        return None if self.result is None else self.result + text


def _server_env(tmp_path, monkeypatch, backend="irodori-v5", settings=None):
    sp = tmp_path / "settings.json"
    if settings is not None:
        sp.write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(server, "SETTINGS_PATH", sp)
    monkeypatch.setattr(server, "_tts", None)
    monkeypatch.setattr(server, "_tts_current_backend", None)
    monkeypatch.setattr(server, "_active_tts_backend_id", lambda: backend)
    monkeypatch.setattr(server, "acting_available", lambda: True)
    return sp


def test_speak_text_for_tts_on_off_and_context(tmp_path, monkeypatch):
    _server_env(tmp_path, monkeypatch)
    tagger = FakeTagger()
    monkeypatch.setattr(server, "get_acting_tagger", lambda: tagger)
    assert server._speak_text_for_tts("やあ。", "こんにちは") == "[excited]やあ。"
    assert tagger.calls == [("やあ。", "こんにちは")]

    _server_env(tmp_path, monkeypatch, settings={"acting_tags": False})
    tagger = FakeTagger()
    monkeypatch.setattr(server, "get_acting_tagger", lambda: tagger)
    assert server._speak_text_for_tts("やあ。") == "やあ。"
    assert tagger.calls == []


@pytest.mark.parametrize("backend", ["irodori", "irodori-v5", "irodori-cpu"])
def test_speak_text_for_tts_tagged_on_irodori_backends(tmp_path, monkeypatch, backend):
    _server_env(tmp_path, monkeypatch, backend=backend)
    monkeypatch.setattr(server, "get_acting_tagger", lambda: FakeTagger())
    assert server._speak_text_for_tts("やあ。") == "[excited]やあ。"


@pytest.mark.parametrize("backend", ["chibi-tts", "stub"])
def test_speak_text_for_tts_plain_on_other_backends(tmp_path, monkeypatch, backend):
    _server_env(tmp_path, monkeypatch, backend=backend)
    tagger = FakeTagger()
    monkeypatch.setattr(server, "get_acting_tagger", lambda: tagger)
    assert server._speak_text_for_tts("やあ。") == "やあ。"
    assert tagger.calls == []


def test_speak_text_for_tts_falls_back_on_error_or_none(tmp_path, monkeypatch):
    _server_env(tmp_path, monkeypatch)
    monkeypatch.setattr(server, "get_acting_tagger", lambda: FakeTagger(RuntimeError("boom")))
    assert server._speak_text_for_tts("やあ。") == "やあ。"
    monkeypatch.setattr(server, "get_acting_tagger", lambda: FakeTagger(None))
    assert server._speak_text_for_tts("やあ。") == "やあ。"


def test_settings_api_acting_tags_get_post_persist_and_validate(tmp_path, monkeypatch):
    sp = _server_env(tmp_path, monkeypatch)
    monkeypatch.setattr(server, "acting_available", lambda: False)
    client = TestClient(server.app)
    r = client.get("/api/settings")
    assert r.status_code == 200
    assert r.json() == {"assistant_name": "ヘルタ", "acting_tags": True, "acting_available": False}
    r = client.post("/api/settings", json={"acting_tags": False})
    assert r.status_code == 200
    assert r.json() == {"assistant_name": "ヘルタ", "acting_tags": False, "acting_available": False}
    assert json.loads(sp.read_text(encoding="utf-8")) == {"acting_tags": False}
    assert client.get("/api/settings").json()["acting_tags"] is False
    r = client.post("/api/settings", json={"assistant_name": "ハル", "acting_tags": True})
    assert r.status_code == 200
    assert json.loads(sp.read_text(encoding="utf-8")) == {"assistant_name": "ハル", "acting_tags": True}
    for body in [
        {"acting_tags": 1},
        {"acting_tags": "true"},
        {"acting_tags": None},
        {"acting_tags": False, "assistant_name": ""},
        {"acting_tags": False, "assistant_name": 123},
        {},
    ]:
        r = client.post("/api/settings", json=body)
        assert r.status_code == 400, body
    assert json.loads(sp.read_text(encoding="utf-8")) == {"assistant_name": "ハル", "acting_tags": True}


def test_ui_has_acting_tags_checkbox():
    html = (server.ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="actingTags"' in html
    assert "acting_available" in html
    assert "acting_tags" in html
    assert "演技タグ" in html



def test_ui_acting_unavailable_keeps_checked_and_omits_acting_tags_on_save():
    html = (server.ROOT / "static" / "index.html").read_text(encoding="utf-8")
    load_start = html.index("async function loadSettings()")
    save_start = html.index("async function saveSettings()")
    load_body = html[load_start:save_start]
    save_body = html[save_start : save_start + 1200]
    assert "acting_available === false" in load_body
    assert "$actingTags.disabled = true" in load_body
    assert "$actingTags.checked = false" not in load_body
    assert "if ($actingTags && !$actingTags.disabled) body.acting_tags" in save_body
    assert "JSON.stringify(body)" in save_body


def test_speak_text_for_tts_skips_when_acting_unavailable(tmp_path, monkeypatch):
    _server_env(tmp_path, monkeypatch)
    monkeypatch.setattr(server, "acting_available", lambda: False)
    tagger = FakeTagger()
    monkeypatch.setattr(server, "get_acting_tagger", lambda: tagger)
    assert server._speak_text_for_tts("やあ。") == "やあ。"
    assert tagger.calls == []


def test_warmup_starts_worker_without_tagging(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    c = _fake_client(tmp_path, monkeypatch)
    try:
        c.warmup()
        assert c.proc is not None and c.proc.poll() is None
        assert c._ready is True
        assert c.tag("ok") == "[excited]ok"
    finally:
        c.close()


SLOW_READY_WORKER = """
import json, sys, time

def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\\n")
    sys.stdout.flush()

time.sleep(0.6)
emit({"ready": True})
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    emit({"id": req.get("id"), "tagged": "[excited]" + str(req.get("text") or "")})
"""


def test_ready_wait_uses_separate_timeout(tmp_path, monkeypatch):
    script = tmp_path / "slow_ready.py"
    script.write_text(SLOW_READY_WORKER, encoding="utf-8")
    monkeypatch.setenv("ACTING_TIMEOUT_SEC", "0.2")
    monkeypatch.setenv("ACTING_RETRY_COOLDOWN_SEC", "0")
    c = acting.ActingTaggerClient(python=sys.executable, script=script)
    try:
        t0 = time.monotonic()
        assert c.tag("ok") is None
        assert time.monotonic() - t0 < 1.5
    finally:
        c.close()
    monkeypatch.setenv("ACTING_TIMEOUT_SEC", "5")
    c2 = acting.ActingTaggerClient(python=sys.executable, script=script)
    try:
        assert c2.tag("ok") == "[excited]ok"
    finally:
        c2.close()


def test_warmup_uses_ready_timeout_not_tag_timeout(tmp_path, monkeypatch):
    script = tmp_path / "slow_ready.py"
    script.write_text(SLOW_READY_WORKER, encoding="utf-8")
    monkeypatch.setenv("ACTING_TIMEOUT_SEC", "0.2")
    monkeypatch.setenv("ACTING_READY_TIMEOUT_SEC", "5")
    c = acting.ActingTaggerClient(python=sys.executable, script=script)
    try:
        c.warmup()
        assert c.proc is not None and c._ready is True
        assert c.tag("ok") == "[excited]ok"
    finally:
        c.close()


def test_failure_cooldown_fails_fast_then_recovers(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTING_RETRY_COOLDOWN_SEC", "0.1")
    c = _fake_client(tmp_path, monkeypatch)
    try:
        assert c.tag("boom") is None
        t0 = time.monotonic()
        assert c.tag("ok") is None
        assert time.monotonic() - t0 < 0.2
        time.sleep(0.15)
        assert c.tag("ok") == "[excited]ok"
    finally:
        c.close()


def test_busy_lock_returns_none_within_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTING_TIMEOUT_SEC", "0.2")
    c = _fake_client(tmp_path, monkeypatch)
    locked = threading.Event()
    release = threading.Event()

    def hold():
        with c._lock:
            locked.set()
            release.wait(timeout=5)

    t = threading.Thread(target=hold, daemon=True)
    t.start()
    locked.wait(timeout=2)
    try:
        t0 = time.monotonic()
        assert c.tag("ok") is None
        assert time.monotonic() - t0 < 1.0
    finally:
        release.set()
        t.join(timeout=2)
        c.close()


def test_tts_text_for_chunk_branches(tmp_path, monkeypatch):
    _server_env(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(
        server, "_speak_text_for_tts", lambda text, context="": calls.append((text, context)) or "plain:" + text
    )
    assert server._tts_text_for_chunk("[amused] やあ", "やあ", "prev") == "[amused] やあ"
    assert calls == []
    assert server._tts_text_for_chunk("やあ", "やあ", "prev") == "plain:やあ"
    assert calls == [("やあ", "prev")]
    _server_env(tmp_path, monkeypatch, settings={"acting_tags": False})
    assert server._tts_text_for_chunk("[amused] やあ", "やあ", "prev") == "plain:やあ"
    assert calls[-1] == ("やあ", "prev")


def test_concurrent_tag_calls_both_succeed(tmp_path, monkeypatch):
    c = _fake_client(tmp_path, monkeypatch)
    barrier = threading.Barrier(2)

    def call(text):
        barrier.wait(timeout=5)
        return c.tag(text)

    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(call, "one")
            f2 = ex.submit(call, "two")
            assert f1.result(timeout=10) == "[excited]one"
            assert f2.result(timeout=10) == "[excited]two"
    finally:
        c.close()


def test_close_terminates_worker_process(tmp_path, monkeypatch):
    c = _fake_client(tmp_path, monkeypatch)
    assert c.tag("ok") == "[excited]ok"
    proc = c.proc
    assert proc is not None
    c.close()
    assert proc.poll() is not None
    assert c.proc is None
    assert c.tag("ok") is None


def test_worker_stdout_is_protocol_json_only(tmp_path):
    (tmp_path / "irodori_acting.py").write_text(
        "class ActingTagger:\n"
        "    def predict(self, text, context=None):\n"
        "        print('library noise on fd1', flush=True)\n"
        "        import sys; print('stderr note', file=sys.stderr, flush=True)\n"
        "        return '[tag]' + text + (('|' + context) if context else '')\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    script = server.ROOT / "scripts" / "acting_worker.py"
    payload = json.dumps({"id": "1", "text": "本当に？", "context": ""}, ensure_ascii=False) + "\n"
    proc = subprocess.run(
        [sys.executable, str(script)],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(server.ROOT),
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert [json.loads(ln) for ln in lines] == [{"ready": True}, {"id": "1", "tagged": "[tag]本当に？"}]
    assert "library noise on fd1" in proc.stderr


NEVER_READY_WORKER = """
import time

while True:
    time.sleep(0.05)
"""


def test_close_interrupts_warmup_quickly(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("ACTING_READY_TIMEOUT_SEC", "30")
    script = tmp_path / "never_ready.py"
    script.write_text(NEVER_READY_WORKER, encoding="utf-8")
    c = acting.ActingTaggerClient(python=sys.executable, script=script)
    t = threading.Thread(target=c.warmup, daemon=True)
    t.start()
    for _ in range(100):
        if c.proc is not None:
            break
        time.sleep(0.02)
    proc = c.proc
    assert proc is not None
    t0 = time.monotonic()
    c.close()
    t.join(timeout=2)
    assert not t.is_alive()
    assert time.monotonic() - t0 < 2
    assert proc.poll() is not None


def test_strip_acting_tags():
    assert server._strip_acting_tags("[amused] 演技タグのテストだって？") == "演技タグのテストだって？"
    assert server._strip_acting_tags("タグなしの文。") == "タグなしの文。"
    assert server._strip_acting_tags("[amused][sad] やあ") == "やあ"
    assert server._strip_acting_tags("前[amused]後") == "前後"
    assert server._strip_acting_tags("[amused]   ") == ""
    assert server._strip_acting_tags("[123] 数字はタグじゃない") == "[123] 数字はタグじゃない"
    assert server._strip_acting_tags("") == ""
    for untouched in ["arr[i]", "[OK]", "[a-z]", "[label](url)", "[123]", "[foo]", "<b>やあ</b>"]:
        assert server._strip_acting_tags(untouched) == untouched
    assert server._strip_acting_tags("[amused]") == ""
    assert server._strip_acting_tags("[tender]やあ") == "やあ"
    assert server._strip_acting_tags("[excited, calm]やあ") == "やあ"
    assert server._strip_acting_tags("[soft inhale]やあ") == "やあ"
    assert server._strip_acting_tags("[calm, calm]") == "[calm, calm]"
    assert server._strip_acting_tags("[whisper]") == "[whisper]"
    assert server._strip_acting_tags("[soft]") == "[soft]"
    assert server._strip_acting_tags("<soft>やあ</soft>") == "やあ"
    assert server._strip_acting_tags("<whisper>やあ</whisper>") == "やあ"
    assert server._strip_acting_tags("</slow>") == ""


def test_speak_text_for_tts_skips_tagger_when_input_has_tags(tmp_path, monkeypatch):
    _server_env(tmp_path, monkeypatch)

    def fail_tagger():
        raise AssertionError("tagger should not be called")

    monkeypatch.setattr(server, "get_acting_tagger", fail_tagger)
    assert server._speak_text_for_tts("[amused] 演技タグのテストだって？") == "[amused] 演技タグのテストだって？"
    assert server._speak_text_for_tts("<b>やあ</b>") == "<b>やあ</b>"


def test_invalid_timeout_env_does_not_raise(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTING_TIMEOUT_SEC", "abc")
    monkeypatch.setenv("ACTING_RETRY_COOLDOWN_SEC", "xyz")
    c = _fake_client(tmp_path, monkeypatch)
    try:
        assert c.tag("ok") == "[excited]ok"
    finally:
        c.close()
