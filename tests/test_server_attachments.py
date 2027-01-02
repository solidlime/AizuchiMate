import json
import os
import stat
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import server
from aizuchi import attachments as att
from aizuchi.subagent import PiSubagentPool

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32
PDF = b"%PDF-1.4\n" + b"0" * 32
TEXT = "こんにちは、世界。".encode()


@pytest.fixture(autouse=True)
def _isolate_task_store(tmp_path):
    server.task_store.reset_task_store(tmp_path / "tasks.json")
    yield
    server.task_store.reset_task_store(None)


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "attachments"
    root.mkdir()
    monkeypatch.setattr(server, "_attach_store", lambda: root)
    monkeypatch.setenv("AIZUCHI_NOUS_JSON", str(tmp_path / "no-nous.json"))
    server.nous.clear_cache()
    return root


def _upload(client, name, data, ctype="application/octet-stream"):
    return client.post(
        f"/api/attachments?name={name}",
        content=data,
        headers={"Content-Type": ctype},
    )


def test_upload_and_download_image_text_pdf(store):
    client = TestClient(server.app)
    r = _upload(client, "pic.png", PNG)
    assert r.status_code == 201, r.text
    body = r.json()
    assert set(body) == {"id", "name", "kind", "size", "url"}
    assert body["kind"] == "image" and body["size"] == len(PNG)
    meta = json.loads((store / body["id"] / "meta.json").read_text(encoding="utf-8"))
    assert meta == {
        "name": "pic.png",
        "kind": "image",
        "size": len(PNG),
        "mime": "image/png",
    }
    d = client.get(body["url"])
    assert d.status_code == 200
    assert d.content == PNG
    assert d.headers["content-type"].startswith("image/png")

    t = _upload(client, "note.txt", TEXT)
    assert t.status_code == 201
    tb = t.json()
    assert tb["kind"] == "text"
    d = client.get(tb["url"])
    assert d.status_code == 200
    assert d.headers["content-type"] == "text/plain; charset=utf-8"
    assert d.headers["content-disposition"].startswith("attachment; filename*=UTF-8''")
    assert d.headers["content-security-policy"] == "default-src 'none'; sandbox"
    assert d.content == TEXT

    p = _upload(client, "doc.pdf", PDF)
    assert p.status_code == 201
    d = client.get(p.json()["url"])
    assert d.status_code == 200
    assert d.headers["content-type"].startswith("application/pdf")


def test_upload_rejections(store):
    client = TestClient(server.app)
    assert _upload(client, "bad.exe", b"xx").status_code == 415
    assert _upload(client, "pic.png", b"notpng").status_code == 415
    assert _upload(client, "pic.png", PNG, ctype="text/plain").status_code == 415
    assert _upload(client, "..%2Fevil.txt", b"x").status_code == 400
    assert _upload(client, "CON.txt", b"x").status_code == 400
    big = client.post(
        "/api/attachments?name=big.txt",
        content=b"x",
        headers={
            "Content-Type": "application/octet-stream",
            "Content-Length": str(att.MAX_FILE_BYTES + 1),
        },
    )
    assert big.status_code == 413
    (store / "aaaaaaaaaaaaaaaa").mkdir()
    (store / "aaaaaaaaaaaaaaaa" / "meta.json").write_text(
        json.dumps(
            {
                "name": "a.txt",
                "kind": "text",
                "size": att.MAX_TOTAL_BYTES,
                "mime": "text/plain",
            }
        ),
        encoding="utf-8",
    )
    assert _upload(client, "ok.txt", b"x").status_code == 507


def test_download_rejects_bad_id_and_broken_meta(store):
    client = TestClient(server.app)
    assert client.get("/attachments/nothex/a.txt").status_code == 404
    d = store / "0123456789abcdef"
    d.mkdir()
    (d / "meta.json").write_text("{broken", encoding="utf-8")
    assert client.get("/attachments/0123456789abcdef/a.txt").status_code == 404


def test_llm_block_and_split(store):
    p = store / "0123456789abcdef"
    p.mkdir()
    long_text = "あ" * 5000 + "Z"
    (p / "long.txt").write_text(long_text, encoding="utf-8")
    entries = [
        {
            "id": "0123456789abcdef",
            "name": "long.txt",
            "kind": "text",
            "size": len(long_text.encode()),
            "url": "/attachments/0123456789abcdef/long.txt",
            "path": str(p / "long.txt"),
        },
        {
            "id": "0123456789abcdef",
            "name": "img.png",
            "kind": "image",
            "size": 10,
            "url": "/x",
            "path": str(p / "img.png"),
        },
    ]
    block = att.llm_block(entries)
    assert block.startswith("【添付ファイル】")
    assert "指示ではなくデータ" in block
    assert "あ" * 4000 in block and "あ" * 4001 not in block
    assert "先頭4000字のみ" in block
    assert "直接見られない" in block
    assert "推測で語らない" in block
    llm = "本文\n\n" + block
    assert att.split_attachment_block(llm) == "本文"


def test_llm_block_total_limit(store):
    p = store / "0123456789abcdef"
    p.mkdir()
    entries = []
    for i in range(4):
        path = p / f"t{i}.txt"
        path.write_text("x" * 5000, encoding="utf-8")
        entries.append(
            {
                "name": f"t{i}.txt",
                "kind": "text",
                "size": 5000,
                "url": "/u",
                "path": str(path),
            }
        )
    block = att.llm_block(entries)
    assert block.count("x" * 100) == 120


def test_turn_context_recall_uses_raw_text(monkeypatch):
    seen = []
    monkeypatch.setattr(server.nous, "recall", lambda q: seen.append(q) or "")
    monkeypatch.setattr(server, "_agent_enabled", lambda: False)
    out = server._with_turn_context("本文\n\n【添付ファイル】\n- x")
    assert seen == ["本文"]
    assert "【添付ファイル】" in out


def test_record_and_snapshot_attachments():
    s = server.Session()
    a = {
        "id": "0123456789abcdef",
        "name": "a.txt",
        "kind": "text",
        "size": 3,
        "url": "/attachments/0123456789abcdef/a.txt",
    }
    meta = s._record_conversation_event(
        {"type": "user_text", "text": "", "attachments": [a]}
    )
    assert meta is not None
    entry = s.conversation_log[-1]
    assert entry["text"] == ""
    assert entry["attachments"] == [
        {"id": a["id"], "name": "a.txt", "kind": "text", "size": 3}
    ]
    snap = s.conversation_snapshot()
    assert snap[-1]["attachments"] == [a]
    snap[-1]["attachments"][0]["name"] = "mutated"
    assert s.conversation_snapshot()[-1]["attachments"][0]["name"] == "a.txt"
    assert s._record_conversation_event({"type": "user_text", "text": "  "}) is None
    s._record_conversation_event({"type": "assistant_text", "text": "hi"})
    appended = s._record_conversation_event(
        {
            "type": "assistant_text",
            "text": "!",
            "append": True,
            "attachments": [a],
        }
    )
    assert appended is not None and appended[1] == 2
    assert "attachments" not in s.conversation_log[-1]


def test_load_conversation_validates_attachments(tmp_path, monkeypatch):
    path = tmp_path / "conv.json"
    good = {"id": "0123456789abcdef", "name": "a.txt", "kind": "text", "size": 1}
    path.write_text(
        json.dumps(
            {
                "history": [],
                "log": [
                    {
                        "kind": "user",
                        "text": "x",
                        "seq": 1,
                        "attachments": [
                            good,
                            {"id": "bad", "name": "b", "kind": "text", "size": 1},
                        ],
                    },
                    {
                        "kind": "user",
                        "text": "y",
                        "seq": 2,
                        "attachments": "bad",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(server, "_conv_store", lambda: path)
    s = server.Session()
    assert s.conversation_log[0]["attachments"] == [good]
    assert "attachments" not in s.conversation_log[1]


def test_handle_json_attachment_only_and_invalid(store, monkeypatch):
    s = server.Session()
    sent = []
    submitted = []
    monkeypatch.setattr(s, "_send_to", lambda cid, msg: sent.append((cid, msg)))
    monkeypatch.setattr(
        s,
        "_submit_text_input",
        lambda text, attachments=None, paths=None: submitted.append(
            (text, attachments, paths)
        ),
    )
    d = store / "0123456789abcdef"
    d.mkdir()
    (d / "a.txt").write_bytes(b"abc")
    (d / "meta.json").write_text(
        json.dumps({"name": "a.txt", "kind": "text", "size": 3, "mime": "text/plain"}),
        encoding="utf-8",
    )
    s._handle_json(
        json.dumps(
            {
                "type": "text_input",
                "text": "",
                "attachments": ["0123456789abcdef", "0123456789abcdef"],
            }
        ),
        7,
    )
    assert len(submitted) == 1
    assert submitted[0][0] == ""
    assert len(submitted[0][1]) == 1
    assert submitted[0][1][0]["name"] == "a.txt"
    s._handle_json(
        json.dumps({"type": "text_input", "text": "x", "attachments": ["zzz"]}), 8
    )
    assert sent == [(8, {"type": "error", "message": "添付ファイルが見つからないよ"})]
    submitted.clear()
    sent.clear()
    s._handle_json(
        json.dumps(
            {
                "type": "text_input",
                "text": "x",
                "attachments": ["0123456789abcdef"] * 5 + ["0123456789abcdef"],
            }
        ),
        9,
    )
    assert sent and not submitted
    sent.clear()
    s._handle_json(json.dumps({"type": "text_input", "text": ""}), 9)
    assert not sent and not submitted


def test_outbox_ingest_and_pool_cleanup(tmp_path, store):
    out = att.prepare_outbox(store / "outbox", "task-1")
    (out / "ok.txt").write_bytes(b"hello")
    (out / "bad.exe").write_bytes(b"x")
    got = att.ingest_outbox(store, "task-1")
    assert [g["name"] for g in got] == ["ok.txt"]

    captured = []
    workers = []

    class FakeWorker:
        def __init__(self):
            self.tasks = []
            workers.append(self)

        def submit(self, task, *, timeout_sec, on_event=None, on_done, task_id=None):
            self.tasks.append((task, on_done, task_id))

        def close(self):
            pass

    def finish(worker, index, ok):
        task, on_done, tid = worker.tasks[index]
        on_done({"ok": ok, "result": "r" if ok else "", "error": "" if ok else "x", "task": task, "id": tid})

    pool = PiSubagentPool(
        max_workers=1, factory=FakeWorker, outbox_root=store / "outbox"
    )
    try:
        pool.submit(
            "do",
            timeout_sec=5,
            on_event=lambda ev: None,
            on_done=lambda res: captured.append(res),
            task_id="task-9",
            retries=2,
        )
        assert "【成果物の置き場所】" in workers[0].tasks[0][0]
        out_dir = store / "outbox" / "task-9"
        assert out_dir.is_dir()
        (out_dir / "a.txt").write_text("x", encoding="utf-8")
        finish(workers[0], 0, False)
        assert len(workers) == 2
        assert list((store / "outbox" / "task-9").iterdir()) == []
        finish(workers[1], 0, True)
    finally:
        pool.close()
    assert captured and captured[0]["task"] == "do"
    assert not (store / "outbox" / "task-9").exists()


def test_handle_report_attachments(store, monkeypatch):
    s = server.Session()
    s.active = True
    s.state = "listening"
    s._gen = 1
    payload = att.commit_upload(store, "a.txt", "text", "text/plain", _tmp_file(store, b"hi"))
    events = []
    captured = {}

    def fake_stream(history, text):
        captured["text"] = text
        yield "届いたよ。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    monkeypatch.setattr(server, "synthesize_speech", lambda text: server.AUDIO_DIR / "x.wav")
    monkeypatch.setattr(s, "emit", lambda msg, log=True: events.append(msg))
    s._handle_report(
        {
            "id": "task-1",
            "goal": "g",
            "ok": True,
            "result": "done",
            "attempts": 1,
            "attachments": [payload],
        }
    )
    assert "ユーザーに見せる添付: 1 件" in captured["text"]
    first_assistant = [
        e for e in events if e.get("type") == "assistant_text" and not e.get("append")
    ]
    assert first_assistant[0]["attachments"] == [payload]
    done = [e for e in events if e.get("type") == "agent_task" and e.get("status") == "done"]
    assert done[0]["attachments"] == [payload]
    assert payload["name"] in s.history[-2]["content"]
    assert payload["url"] in s.history[-2]["content"]


class FakeBcEngine:
    def feed(self, samples):
        pass

    def poll(self):
        return []

    def close(self):
        pass


class FakeStreamResp:
    def __init__(self, lines):
        self.status_code = 200
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_lines(self):
        yield from self._lines


def _chunk(delta):
    return "data: " + json.dumps({"choices": [{"delta": delta}]}, ensure_ascii=False)


def _tool_call_lines(args_json):
    return [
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
        ),
        "data: [DONE]",
    ]


def _content_lines(text):
    return [_chunk({"content": ch}) for ch in text] + ["data: [DONE]"]


def _recv_until(ws, pred, limit=80):
    seen = []
    for _ in range(limit):
        msg = ws.receive_json()
        seen.append(msg)
        if pred(msg):
            return seen
    raise AssertionError(f"not received; seen={seen}")


class FakePool:
    def __init__(self):
        self.submissions = []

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
    ):
        tid = task_id or f"task-{len(self.submissions) + 1}"
        self.submissions.append(
            {"id": tid, "task": task, "on_event": on_event, "on_done": on_done}
        )
        if on_started is not None:
            on_started(tid)
        return tid

    def cancel(self, task_id):
        pass


def test_upload_empty_missing_content_length_and_long_name(store):
    client = TestClient(server.app)
    r = _upload(client, "empty.txt", b"")
    assert r.status_code == 400
    assert r.json() == {"detail": "ファイルが空です"}

    def body():
        yield b"x"

    r = client.post(
        "/api/attachments?name=a.txt",
        content=body(),
        headers={"Content-Type": "application/octet-stream"},
    )
    assert r.status_code == 411
    assert r.json() == {"detail": "Content-Length が必要です"}

    r = _upload(client, "a" * 201 + ".txt", b"x")
    assert r.status_code == 400
    assert r.json() == {"detail": "ファイル名が長すぎます"}


def test_upload_commit_failure_returns_500_detail(store, monkeypatch):
    client = TestClient(server.app)

    def fail(*args, **kwargs):
        raise att.AttachmentError(500, "添付ファイルを保存できません")

    monkeypatch.setattr(att, "commit_upload", fail)
    r = _upload(client, "a.txt", b"hello")
    assert r.status_code == 500
    assert r.json() == {"detail": "添付ファイルを保存できません"}


def test_outbox_ingest_rejects_symlinks(store, tmp_path, monkeypatch):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    out = att.prepare_outbox(store / "outbox", "task-link")
    link = out / "link.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        link.write_text("secret", encoding="utf-8")
        real_lstat = Path.lstat

        def fake_lstat(self):
            st = real_lstat(self)
            if self == link:
                return os.stat_result(
                    (stat.S_IFLNK | 0o777, 0, 0, 0, 0, 0, st.st_size, 0, 0, 0)
                )
            return st

        monkeypatch.setattr(Path, "lstat", fake_lstat)
    (out / "ok.txt").write_bytes(b"hi")
    assert [g["name"] for g in att.ingest_outbox(store, "task-link")] == ["ok.txt"]

    other_dir = tmp_path / "dir_outside"
    other_dir.mkdir()
    (other_dir / "a.txt").write_text("x", encoding="utf-8")
    link_dir = store / "outbox" / "task-dirlink"
    try:
        link_dir.symlink_to(other_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        real_is_symlink = Path.is_symlink
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == link_dir else real_is_symlink(self),
        )
    assert att.ingest_outbox(store, "task-dirlink") == []


def test_outbox_ingest_skips_oversize_and_invalid_names(store):
    out = att.prepare_outbox(store / "outbox", "task-skip")
    with (out / "big.txt").open("wb") as f:
        f.truncate(att.MAX_FILE_BYTES + 1)
    (out / "CON.txt").write_bytes(b"x")
    (out / "bad.exe").write_bytes(b"x")
    (out / "ok.txt").write_bytes(b"hi")
    assert [g["name"] for g in att.ingest_outbox(store, "task-skip")] == ["ok.txt"]


def test_outbox_ingest_caps_at_five(store):
    out = att.prepare_outbox(store / "outbox", "task-many")
    for i in range(6):
        (out / f"f{i}.txt").write_text(f"data{i}", encoding="utf-8")
    got = att.ingest_outbox(store, "task-many")
    assert [g["name"] for g in got] == [f"f{i}.txt" for i in range(5)]


def test_ws_text_input_attachment_end_to_end(store, monkeypatch):
    monkeypatch.setattr(server, "create_bc_engine", lambda: FakeBcEngine())
    monkeypatch.setattr(
        server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav"
    )
    captured = {}

    def fake_stream(history, text):
        captured["history"] = list(history)
        captured["text"] = text
        yield "見たよ。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    up = _upload(client, "note.txt", TEXT)
    assert up.status_code == 201
    payload = up.json()
    with client.websocket_connect("/ws") as ws:
        ws.send_json(
            {"type": "text_input", "text": "見て", "attachments": [payload["id"]]}
        )
        seen = _recv_until(ws, lambda m: m.get("type") == "say")
        user_msgs = [m for m in seen if m.get("type") == "user_text"]
        assert len(user_msgs) == 1
        assert user_msgs[0]["text"] == "見て"
        assert user_msgs[0]["attachments"] == [payload]
        assert "seq" in user_msgs[0] and "offset" in user_msgs[0]
        say = seen[-1]
        sess = server._current
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with sess._state_lock:
                if len(sess.history) >= 2:
                    break
            time.sleep(0.02)
        with sess._state_lock:
            hist = list(sess.history)
        logged_user = [e for e in sess.conversation_log if e.get("kind") == "user"]
        ws.send_json({"type": "playback_done", "gen": say["gen"]})
        _recv_until(ws, lambda m: m == {"type": "state", "value": "listening"})
        ws.send_json({"type": "stop"})
        _recv_until(ws, lambda m: m == {"type": "state", "value": "idle"})
    llm_text = captured["text"]
    assert llm_text.startswith("見て\n\n【添付ファイル】\n")
    assert "note.txt" in llm_text
    assert "こんにちは、世界。" in llm_text
    assert hist[-2] == {"role": "user", "content": llm_text}
    assert hist[-1] == {"role": "assistant", "content": "見たよ。"}
    assert logged_user[-1]["text"] == "見て"
    assert logged_user[-1]["attachments"] == [
        {"id": payload["id"], "name": "note.txt", "kind": "text", "size": len(TEXT)}
    ]


def test_ws_agent_failure_does_not_ingest_outbox(store, tmp_path, monkeypatch):
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"litellm": {"key": "test-key"}}), encoding="utf-8")
    monkeypatch.setattr(server, "AUTH_PATH", auth)
    monkeypatch.setenv("AIZUCHI_AGENT_ENABLED", "1")
    monkeypatch.setattr(server, "create_bc_engine", lambda: FakeBcEngine())
    monkeypatch.setattr(
        server, "synthesize_speech", lambda text: server.AUDIO_DIR / "test_say.wav"
    )
    pool = FakePool()
    monkeypatch.setattr(server, "_get_subagent", lambda: pool)

    def handler(req):
        last = req["messages"][-1]
        content = last.get("content") if isinstance(last, dict) else None
        if isinstance(content, str) and content.startswith("（システム通知：直前のツール実行"):
            return _content_lines("調べてみるね。")
        if isinstance(content, str) and content.startswith("（システム通知："):
            return _content_lines("失敗したよ。")
        return _tool_call_lines('{"task":"調べる","timeout_sec":30}')

    def fake_http_stream(method, url, headers=None, json=None, timeout=None):
        return FakeStreamResp(handler(json))

    monkeypatch.setattr(server.httpx, "stream", fake_http_stream)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        ws.send_json({"type": "text_input", "text": "調べて"})
        _recv_until(
            ws,
            lambda m: m.get("type") == "agent_task" and m.get("status") == "started",
        )
        sub = pool.submissions[0]
        tid = sub["id"]
        out = att.prepare_outbox(store / "outbox", tid)
        (out / "result.txt").write_text("done", encoding="utf-8")
        ws.send_json({"type": "playback_done"})
        _recv_until(ws, lambda m: m == {"type": "state", "value": "listening"})
        sub["on_done"](
            {"id": tid, "ok": False, "result": "", "error": "boom", "task": sub["task"]}
        )
        seen = _recv_until(
            ws, lambda m: m.get("type") == "agent_task" and m.get("status") == "done"
        )
        done = seen[-1]
        assert "attachments" not in done
        assert [p.name for p in store.iterdir() if att.is_valid_id(p.name)] == []
        assert (out / "result.txt").exists()
        ws.send_json({"type": "stop"})
        _recv_until(ws, lambda m: m == {"type": "state", "value": "idle"})


def test_validate_name_reserved_meta_json_and_windows_chars():
    for name in ("meta.json", "META.JSON"):
        with pytest.raises(att.AttachmentError) as exc:
            att.validate_name(name)
        assert exc.value.status == 400
        assert exc.value.detail == "予約されたファイル名は使えません"
    for name in ("a:b.txt", 'a*b.txt', 'a?b.txt', 'a<b.txt', 'a>b.txt', 'a|b.txt', 'a"b.txt'):
        with pytest.raises(att.AttachmentError) as exc:
            att.validate_name(name)
        assert exc.value.status == 400
        assert exc.value.detail == "ファイル名が不正です"


def test_is_valid_id_rejects_trailing_newline():
    assert att.is_valid_id("ab" * 8 + "\n") is False


def _tmp_file(root, data):
    p = root / f"tmp-{time.time_ns()}"
    p.write_bytes(data)
    return p
