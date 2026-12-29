import json
import logging
import threading

from aizuchi import task_store as ts
from aizuchi.task_store import TaskStore


def test_create_persists_pending_record(tmp_path):
    path = tmp_path / "agent_tasks.json"
    store = TaskStore(path)
    tid = store.create("東京の天気", "東京の明日の天気を調べて", 120, session_id="s1")
    assert tid == "task-1"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    assert raw["next_seq"] == 1
    rec = raw["tasks"][0]
    assert rec["id"] == "task-1"
    assert rec["goal"] == "東京の天気"
    assert rec["task"] == "東京の明日の天気を調べて"
    assert rec["timeout_sec"] == 120.0
    assert rec["status"] == "pending"
    assert rec["reported"] is False
    assert rec["session_id"] == "s1"
    assert rec["created_at"]
    assert rec["finished_at"] is None


def test_reload_continues_next_seq(tmp_path):
    path = tmp_path / "t.json"
    s1 = TaskStore(path)
    assert s1.create("g", "t", 10) == "task-1"
    s2 = TaskStore(path)
    assert s2.create("g2", "t2", 10) == "task-2"


def test_explicit_task_id_advances_and_overwrites(tmp_path):
    store = TaskStore(tmp_path / "t.json")
    assert store.create("g", "t", 10) == "task-1"
    assert store.create("g-new", "t-new", 10, task_id="task-1") == "task-1"
    items = store.list_all()
    assert len(items) == 1
    assert items[0]["goal"] == "g-new"
    assert store.create("g2", "t2", 10, task_id="task-10") == "task-10"
    assert store.create("g3", "t3", 10) == "task-11"


def test_mark_done_status_branches_and_result_clip(tmp_path):
    store = TaskStore(tmp_path / "t.json")
    ids = [store.create("g", "t", 10) for _ in range(4)]
    long_result = "あ" * 300
    store.mark_done(ids[0], True, long_result, "")
    store.mark_done(ids[1], False, "ignored", "timeout")
    store.mark_done(ids[2], False, "ignored", "cancelled")
    store.mark_done(ids[3], False, "ignored", "boom")
    recs = {r["id"]: r for r in store.list_all()}
    assert recs[ids[0]]["status"] == "done"
    assert len(recs[ids[0]]["result_summary"]) == 200
    assert recs[ids[0]]["result_summary"].endswith("…")
    assert recs[ids[1]]["status"] == "timeout"
    assert recs[ids[2]]["status"] == "cancelled"
    assert recs[ids[3]]["status"] == "failed"
    assert recs[ids[3]]["error"] == "boom"
    for tid in ids[1:]:
        assert recs[tid]["result_summary"] == ""
        assert recs[tid]["finished_at"]


def test_ack_single_and_star(tmp_path):
    store = TaskStore(tmp_path / "t.json")
    a = store.create("g", "t", 10)
    b = store.create("g", "t", 10)
    assert store.ack(a) is True
    assert store.ack(a) is False
    rec_a = store.get(a)
    rec_b = store.get(b)
    assert rec_a is not None and rec_a["reported"] is True
    assert rec_b is not None and rec_b["reported"] is False
    assert store.ack("*") is True
    rec_b = store.get(b)
    assert rec_b is not None and rec_b["reported"] is True
    assert store.ack("*") is False


def test_pending_brief_contents_limit_and_empty(tmp_path):
    store = TaskStore(tmp_path / "t.json")
    assert store.pending_brief() == ""
    p1 = store.create("待ち依頼", "t", 120)
    d1 = store.create("完了依頼", "t", 60)
    store.mark_done(d1, True, "結果本文")
    c1 = store.create("中止依頼", "t", 60)
    store.mark_done(c1, False, "", "cancelled")
    f1 = store.create("失敗依頼", "t", 60)
    store.mark_done(f1, False, "", "boom")
    brief = store.pending_brief()
    assert brief.startswith("【サブエージェント依頼の状況】")
    assert p1 in brief and "保留中(120s)" in brief and "待ち依頼" in brief
    assert "完了(未報告)" in brief and "結果本文" in brief
    assert c1 not in brief and "中止" not in brief
    assert "失敗(未報告)" in brief and "boom" in brief
    assert len(brief.splitlines()) == 4

    for i in range(5):
        store.create(f"extra{i}", "t", 10)
    limited = store.pending_brief(limit=3)
    assert len(limited.splitlines()) == 4

    store.ack("*")
    after = store.pending_brief()
    assert "完了(未報告)" not in after
    assert "待ち依頼" in after


def test_mark_stale_on_startup(tmp_path):
    path = tmp_path / "t.json"
    store = TaskStore(path)
    p = store.create("g", "t", 10)
    d = store.create("g", "t", 10)
    store.mark_done(d, True, "ok")
    assert store.mark_stale_on_startup() == 1
    rec = store.get(p)
    assert rec is not None
    assert rec["status"] == "cancelled"
    assert rec["reported"] is True
    assert rec["error"] == "interrupted"
    assert rec["finished_at"]
    rec_d = store.get(d)
    assert rec_d is not None and rec_d["status"] == "done"
    assert store.mark_stale_on_startup() == 0
    reloaded = TaskStore(path)
    rec_r = reloaded.get(p)
    assert rec_r is not None and rec_r["status"] == "cancelled"


def test_broken_json_recovers_to_empty_store(tmp_path):
    path = tmp_path / "t.json"
    path.write_text("{not json", encoding="utf-8")
    store = TaskStore(path)
    assert store.list_all() == []
    assert store.create("g", "t", 10) == "task-1"
    path.write_text(json.dumps({"version": 1, "next_seq": 5, "tasks": "nope"}), encoding="utf-8")
    store2 = TaskStore(path)
    assert store2.list_all() == []
    assert store2.create("g", "t", 10) == "task-1"


def test_concurrent_creates_do_not_corrupt(tmp_path):
    path = tmp_path / "t.json"
    store = TaskStore(path)
    ids = []
    lock = threading.Lock()

    def worker():
        for i in range(5):
            tid = store.create(f"g{i}", "t", 10)
            with lock:
                ids.append(tid)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5.0)
    assert len(ids) == 40
    assert len(set(ids)) == 40
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert len(raw["tasks"]) == 40
    assert raw["next_seq"] == 40


def test_in_memory_mode_when_path_is_none():
    store = TaskStore(None)
    assert store.path is None
    tid = store.create("g", "t", 10)
    assert tid == "task-1"
    store.mark_done(tid, True, "結果")
    rec = store.get(tid)
    assert rec is not None and rec["status"] == "done"
    assert "結果" in store.pending_brief()
    assert store.ack(tid) is True


def test_default_path_is_none_under_pytest(monkeypatch):
    monkeypatch.delenv("AIZUCHI_AGENT_TASK_STORE", raising=False)
    assert ts._default_path() is None


def test_mark_done_cancelled_not_overwritten_and_reported(tmp_path):
    store = TaskStore(tmp_path / "t.json")
    tid = store.create("中止依頼", "t", 10)
    store.mark_done(tid, False, "", "cancelled")
    rec = store.get(tid)
    assert rec is not None
    assert rec["status"] == "cancelled"
    assert rec["reported"] is True
    assert store.pending_brief() == ""
    store.mark_done(tid, True, "late ok")
    rec = store.get(tid)
    assert rec is not None
    assert rec["status"] == "cancelled"
    assert rec["reported"] is True


def test_trim_never_drops_pending():
    store = TaskStore(None)
    ids = [store.create(f"g{i}", "t", 10) for i in range(55)]
    items = store.list_all()
    assert len(items) == 55
    assert {t["id"] for t in items} == set(ids)
    assert all(t["status"] == "pending" for t in items)


def test_trim_drops_finished_first():
    store = TaskStore(None)
    finished = []
    for i in range(5):
        tid = store.create(f"done{i}", "t", 10)
        store.mark_done(tid, True, "ok")
        store.ack(tid)
        finished.append(tid)
    pending = [store.create(f"p{i}", "t", 10) for i in range(45)]
    store.create("extra", "t", 10)
    items = store.list_all()
    assert len(items) == 50
    remaining = {t["id"] for t in items}
    assert all(tid in remaining for tid in pending)
    assert len(remaining & set(finished)) == 4

    store2 = TaskStore(None)
    done_rep = store2.create("rep", "t", 10)
    store2.mark_done(done_rep, True, "ok")
    store2.ack(done_rep)
    done_unrep = store2.create("unrep", "t", 10)
    store2.mark_done(done_unrep, True, "ok")
    for i in range(48):
        store2.create(f"p{i}", "t", 10)
    store2.create("extra", "t", 10)
    ids = {t["id"] for t in store2.list_all()}
    assert len(ids) == 50
    assert done_rep not in ids
    assert done_unrep in ids


def test_save_failure_logs_warning(tmp_path, monkeypatch, caplog):
    store = TaskStore(tmp_path / "t.json")

    def boom(*args, **kwargs):
        raise OSError("replace failed")

    monkeypatch.setattr(ts.os, "replace", boom)
    with caplog.at_level(logging.WARNING, logger="aizuchi.task_store"):
        store.create("g", "t", 10)
    assert any("task_store save failed" in r.message for r in caplog.records)

def test_mark_status_cancelled_sets_reported(tmp_path):
    store = TaskStore(tmp_path / "t.json")
    tid = store.create("中止依頼", "t", 10)
    store.mark_status(tid, "cancelled")
    rec = store.get(tid)
    assert rec is not None
    assert rec["status"] == "cancelled"
    assert rec["reported"] is True
