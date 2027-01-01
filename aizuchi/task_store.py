"""Persistent state for delegate_task subagent jobs.

Stored as a single JSON file (data/agent_tasks.json, gitignored). All access is
serialized by one lock; writes are atomic (temp file + os.replace).
Under pytest without AIZUCHI_AGENT_TASK_STORE, the store is in-memory only.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = logging.getLogger(__name__)
JST = timezone(timedelta(hours=9))
MAX_TASKS = 50
GOAL_MAX = 120
TASK_MAX = 500
RESULT_MAX = 200
RESULT_FULL_MAX = 2000
PARTIAL_MAX = 4000
ERROR_MAX = 200
BRIEF_LIMIT = 5
_BRIEF_LINE_MAX = 140
SNIPPET_RADIUS = 80
SEARCH_LIMIT = 10


def _now() -> str:
    return datetime.now(JST).isoformat(timespec="seconds")


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _default_path() -> Path | None:
    env = os.environ.get("AIZUCHI_AGENT_TASK_STORE")
    if env:
        return Path(env)
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    return ROOT / "data" / "agent_tasks.json"


def _empty() -> dict:
    return {"version": 1, "next_seq": 0, "tasks": []}


class TaskStore:
    def __init__(self, path: Path | str | None = None):
        self.path: Path | None = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._data = self._load()

    # -- persistence -----------------------------------------------------
    def _load(self) -> dict:
        if self.path is None:
            return _empty()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return _empty()
        if not isinstance(raw, dict) or not isinstance(raw.get("tasks"), list):
            return _empty()
        raw.setdefault("version", 1)
        raw.setdefault("next_seq", 0)
        if not isinstance(raw.get("next_seq"), int):
            raw["next_seq"] = 0
        for t in raw["tasks"]:
            if isinstance(t, dict):
                t.setdefault("attempts", 0)
                t.setdefault("depends_on", "")
                t.setdefault("partial_result", "")
                t.setdefault("result", "")
                t.setdefault("last_event", "")
        return raw

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps(self._data, ensure_ascii=False, indent=1)
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(data)
                saved = False
                for _ in range(5):
                    try:
                        os.replace(tmp, self.path)
                        saved = True
                        break
                    except OSError:
                        continue
                if not saved:
                    LOG.warning("task_store save failed: replace retries exhausted (%s)", self.path)
            finally:
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
        except OSError as exc:
            LOG.warning("task_store save failed: %s (%s)", type(exc).__name__, self.path)

    def _trim(self) -> None:
        tasks = self._data["tasks"]
        # Drop finished+reported, then any finished; never drop pending.
        def drop_rank(t: dict) -> int:
            return 0 if t.get("reported") else 1

        while len(tasks) > MAX_TASKS:
            referenced = {
                str(t.get("depends_on")) for t in tasks if t.get("depends_on")
            }
            candidates = [
                i
                for i, t in enumerate(tasks)
                if t.get("status") != "pending" and str(t.get("id") or "") not in referenced
            ]
            if not candidates:
                return
            idx = min(candidates, key=lambda i: drop_rank(tasks[i]))
            tasks.pop(idx)

    def _find(self, task_id: str) -> dict | None:
        for t in self._data["tasks"]:
            if t.get("id") == task_id:
                return t
        return None

    def _validate_depends_on_locked(self, depends_on: str, task_id: str | None = None) -> str:
        if not depends_on:
            return ""
        dep_id = str(depends_on)
        if self._find(dep_id) is None:
            return f"unknown dependency: {dep_id}"
        seen: set[str] = set()
        cur_id = dep_id
        while cur_id:
            if task_id and cur_id == task_id:
                return f"dependency cycle: {cur_id}"
            if cur_id in seen:
                return f"dependency cycle: {cur_id}"
            seen.add(cur_id)
            cur = self._find(cur_id)
            if cur is None:
                break
            cur_id = str(cur.get("depends_on") or "")
        return ""

    def validate_depends_on(self, depends_on: str, task_id: str | None = None) -> str:
        with self._lock:
            return self._validate_depends_on_locked(depends_on, task_id)

    # -- API -------------------------------------------------------------
    def create(
        self,
        goal: str,
        task: str,
        timeout_sec: float,
        session_id: str = "",
        task_id: str | None = None,
        depends_on: str = "",
    ) -> str:
        with self._lock:
            if task_id:
                tid = str(task_id)
                tail = tid.rsplit("-", 1)[-1]
                if tail.isdigit():
                    self._data["next_seq"] = max(self._data["next_seq"], int(tail))
            else:
                self._data["next_seq"] += 1
                tid = f"task-{self._data['next_seq']}"
            err = self._validate_depends_on_locked(depends_on, tid)
            if err:
                if not task_id:
                    self._data["next_seq"] -= 1
                raise ValueError(err)
            if task_id:
                existing = self._find(tid)
                if existing is not None:
                    self._data["tasks"].remove(existing)
            now = _now()
            self._data["tasks"].append(
                {
                    "id": tid,
                    "session_id": session_id,
                    "goal": _clip(goal or task, GOAL_MAX),
                    "task": _clip(task, TASK_MAX),
                    "timeout_sec": float(timeout_sec),
                    "status": "pending",
                    "result_summary": "",
                    "result": "",
                    "partial_result": "",
                    "attempts": 0,
                    "depends_on": str(depends_on or ""),
                    "last_event": "",
                    "error": "",
                    "reported": False,
                    "created_at": now,
                    "updated_at": now,
                    "finished_at": None,
                }
            )
            self._trim()
            self._save()
            return tid

    def mark_done(
        self,
        task_id: str,
        ok: bool,
        result: str = "",
        error: str = "",
        partial_result: str = "",
        attempts: int | None = None,
    ) -> None:
        if ok:
            status = "done"
        elif error == "timeout":
            status = "timeout"
        elif error == "cancelled":
            status = "cancelled"
        else:
            status = "failed"
        with self._lock:
            t = self._find(task_id)
            if t is None:
                return
            now = _now()
            if t.get("status") == "cancelled":
                t["reported"] = True
                t["updated_at"] = now
                t["finished_at"] = t.get("finished_at") or now
                if attempts is not None:
                    t["attempts"] = int(attempts)
                self._save()
                return
            t["status"] = status
            if status == "cancelled":
                t["reported"] = True
            t["result_summary"] = _clip(result, RESULT_MAX) if ok else ""
            t["result"] = _clip(result, RESULT_FULL_MAX) if ok else ""
            t["partial_result"] = _clip(partial_result, PARTIAL_MAX) if not ok else ""
            t["error"] = _clip(error, ERROR_MAX)
            if attempts is not None:
                t["attempts"] = int(attempts)
            t["last_event"] = _clip(error or ("done" if ok else status), 120)
            t["updated_at"] = now
            t["finished_at"] = now
            self._save()

    def set_attempts(self, task_id: str, attempts: int) -> None:
        with self._lock:
            t = self._find(task_id)
            if t is None:
                return
            t["attempts"] = max(0, int(attempts))
            t["last_event"] = f"retry attempt={t['attempts']}"
            t["updated_at"] = _now()
            self._save()

    def mark_status(self, task_id: str, status: str, error: str = "") -> None:
        with self._lock:
            t = self._find(task_id)
            if t is None:
                return
            t["status"] = status
            if status == "cancelled":
                t["reported"] = True
            if error:
                t["error"] = _clip(error, ERROR_MAX)
            now = _now()
            t["updated_at"] = now
            if status != "pending":
                t["finished_at"] = t.get("finished_at") or now
            self._save()

    def ack(self, task_id: str) -> bool:
        with self._lock:
            changed = False
            if task_id == "*":
                for t in self._data["tasks"]:
                    if not t.get("reported"):
                        t["reported"] = True
                        t["updated_at"] = _now()
                        changed = True
            else:
                t = self._find(task_id)
                if t is not None and not t.get("reported"):
                    t["reported"] = True
                    t["updated_at"] = _now()
                    changed = True
            if changed:
                self._save()
            return changed

    def list_all(self) -> list[dict]:
        with self._lock:
            return [dict(t) for t in self._data["tasks"]]

    def get(self, task_id: str) -> dict | None:
        with self._lock:
            t = self._find(task_id)
            return dict(t) if t else None

    def mark_stale_on_startup(self) -> int:
        with self._lock:
            now = _now()
            count = 0
            changed = False
            for t in self._data["tasks"]:
                if t.get("status") == "pending":
                    t["status"] = "cancelled"
                    t["reported"] = True
                    t["error"] = "interrupted"
                    t["updated_at"] = now
                    t["finished_at"] = now
                    count += 1
                    changed = True
                elif not t.get("reported"):
                    # A previous process finished it with no session left to report to.
                    t["reported"] = True
                    t["updated_at"] = now
                    changed = True
            if changed:
                self._save()
            return count

    def ack_other_sessions(self, current_session_id: str) -> int:
        cur = str(current_session_id or "")
        if not cur:
            return 0
        with self._lock:
            now = _now()
            count = 0
            for t in self._data["tasks"]:
                sid = str(t.get("session_id") or "")
                if not sid or sid == cur:
                    continue
                if t.get("status") == "pending" or t.get("reported"):
                    continue
                t["reported"] = True
                t["updated_at"] = now
                count += 1
            if count:
                self._save()
            return count

    def pending_brief(self, limit: int = BRIEF_LIMIT) -> str:
        with self._lock:
            pending = [t for t in self._data["tasks"] if t.get("status") == "pending"]
            unreported = [
                t
                for t in self._data["tasks"]
                if t.get("status") not in ("pending", "cancelled") and not t.get("reported")
            ]
            items = (pending + unreported)[: max(0, limit)]
            if not items:
                return ""
            lines = ["【サブエージェント依頼の状況】"]
            for t in items:
                st = t.get("status")
                tid = t.get("id", "?")
                goal = t.get("goal") or t.get("task") or ""
                att = t.get("attempts", 0)
                if st == "pending":
                    sec = int(float(t.get("timeout_sec") or 0))
                    line = f"- {tid} 保留中({sec}s) 依頼: {goal} [status={st} attempts={att}]"
                elif st == "done":
                    line = f"- {tid} 完了(未報告) 依頼: {goal} → 結果: {t.get('result_summary', '')} [status={st} attempts={att}]"
                elif st == "timeout":
                    line = f"- {tid} タイムアウト(未報告) 依頼: {goal} [status={st} attempts={att}]"
                else:
                    line = f"- {tid} 失敗(未報告) 依頼: {goal} ({t.get('error', '')}) [status={st} attempts={att}]"
                lines.append(_clip(line, _BRIEF_LINE_MAX))
            return "\n".join(lines)



def _elapsed_s(rec: dict, live: dict | None) -> float:
    if live and live.get("elapsed_s") is not None and live.get("state") in ("running", "retrying"):
        return round(float(live["elapsed_s"]), 1)
    try:
        created = datetime.fromisoformat(str(rec.get("created_at") or ""))
        finished = rec.get("finished_at")
        end = datetime.fromisoformat(str(finished)) if finished else datetime.now(JST)
        return round(max(0.0, (end - created).total_seconds()), 1)
    except (TypeError, ValueError):
        if live and live.get("elapsed_s") is not None:
            return round(float(live["elapsed_s"]), 1)
        return 0.0


def snapshot(
    store: TaskStore | None = None,
    pool=None,
    task_id: str | None = None,
) -> list[dict]:
    store = store or get_task_store()
    live_by_id: dict[str, dict] = {}
    if pool is not None:
        try:
            for item in pool.status():
                if isinstance(item, dict) and item.get("id"):
                    live_by_id[str(item["id"])] = item
        except Exception as exc:  # noqa: BLE001 - status must stay best effort
            LOG.warning("pool status failed: %s", exc)
    records = store.get(task_id) if task_id else store.list_all()
    if isinstance(records, dict):
        records = [records]
    if records is None:
        records = []
    status_map = {"pending": "queued", "timeout": "timed_out", "retrying": "retrying"}
    out: list[dict] = []
    for rec in records:
        tid = str(rec.get("id") or "")
        live = live_by_id.get(tid)
        store_status = str(rec.get("status") or "pending")
        if live and store_status not in ("done", "failed", "cancelled", "timeout"):
            status = str(live.get("state") or "running")
        else:
            status = status_map.get(store_status, store_status)
        live_attempts = int(live.get("attempts") or 0) if live else 0
        attempts = max(int(rec.get("attempts") or 0), live_attempts)
        if attempts == 0 and status in ("running", "retrying"):
            attempts = 1
        last_event = (
            str(live.get("last_event") or "")
            if live
            else str(rec.get("last_event") or "")
        ) or str(rec.get("error") or status)
        result = str(rec.get("result") or rec.get("result_summary") or "")
        partial = str(rec.get("partial_result") or "")
        out.append(
            {
                "id": tid,
                "status": status,
                "attempts": attempts,
                "elapsed_s": _elapsed_s(rec, live),
                "depends_on": str(rec.get("depends_on") or ""),
                "last_event": _clip(last_event, 120),
                "result": result[:200],
                "partial_result": partial[:200],
            }
        )
    return out


def format_status(items: list[dict]) -> str:
    if not items:
        return "タスクはない"
    lines = []
    for it in items:
        parts = [
            f"id={it['id']}",
            f"status={it['status']}",
            f"attempts={it['attempts']}",
            f"elapsed={it['elapsed_s']}s",
            f"depends_on={it['depends_on'] or '-'}",
            f"last_event={_clip(it['last_event'], 120)}",
        ]
        if it["result"]:
            parts.append(f"result={_clip(it['result'], 200)}")
        if it["partial_result"]:
            parts.append(f"partial={_clip(it['partial_result'], 200)}")
        lines.append("- " + " ".join(parts))
    return "\n".join(lines)


def _snippet(text: str, query: str) -> str | None:
    low = text.casefold()
    idx = low.find(query.casefold())
    if idx < 0:
        return None
    start = max(0, idx - SNIPPET_RADIUS)
    end = min(len(text), idx + len(query) + SNIPPET_RADIUS)
    body = " ".join(text[start:end].split())
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{body}{suffix}"


def search(
    query: str,
    store: TaskStore | None = None,
    sessions_dir: Path | str | None = None,
    limit: int = SEARCH_LIMIT,
) -> list[dict]:
    q = str(query or "").strip()
    if not q:
        return []
    store = store or get_task_store()
    hits: list[dict] = []
    for t in store.list_all():
        tid = str(t.get("id") or "")
        at = str(t.get("updated_at") or t.get("created_at") or "")
        fields = (
            ("task", t.get("task", "")),
            ("result", t.get("result") or t.get("result_summary") or ""),
            ("partial", t.get("partial_result", "")),
            ("error", t.get("error", "")),
        )
        for kind, text in fields:
            if not text:
                continue
            snip = _snippet(str(text), q)
            if snip is not None:
                hits.append({"id": tid, "at": at, "kind": kind, "snippet": snip})
                if len(hits) >= limit:
                    return hits
    if sessions_dir is None:
        env = os.environ.get("AIZUCHI_AGENT_SESSIONS_DIR")
        sessions_dir = Path(env) if env else ROOT / "data" / "agent_sessions"
    sdir = Path(sessions_dir)
    if sdir.is_dir():
        for path in sorted(sdir.rglob("*.jsonl")):
            try:
                at = datetime.fromtimestamp(path.stat().st_mtime, JST).isoformat(timespec="seconds")
                fh = path.open("r", encoding="utf-8", errors="replace")
            except OSError:
                continue
            with fh:
                for lineno, line in enumerate(fh, 1):
                    snip = _snippet(line, q)
                    if snip is None:
                        continue
                    hits.append(
                        {"id": f"{path.name}:{lineno}", "at": at, "kind": "session", "snippet": snip}
                    )
                    if len(hits) >= limit:
                        return hits
    return hits


def format_search(hits: list[dict]) -> str:
    if not hits:
        return "該当なし"
    return "\n".join(
        f"- [{h['kind']}] {h['id']} ({h['at']}) {_clip(h['snippet'], 200)}" for h in hits
    )


_store: TaskStore | None = None
_store_lock = threading.Lock()


def get_task_store() -> TaskStore:
    global _store
    with _store_lock:
        if _store is None:
            _store = TaskStore(_default_path())
        return _store


def reset_task_store(path: Path | str | None = None) -> TaskStore:
    """Test helper: replace the process-wide store."""
    global _store
    with _store_lock:
        _store = TaskStore(path if path is not None else _default_path())
        return _store
