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
ERROR_MAX = 200
BRIEF_LIMIT = 5
_BRIEF_LINE_MAX = 140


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
            candidates = [i for i, t in enumerate(tasks) if t.get("status") != "pending"]
            if not candidates:
                return
            idx = min(candidates, key=lambda i: drop_rank(tasks[i]))
            tasks.pop(idx)

    def _find(self, task_id: str) -> dict | None:
        for t in self._data["tasks"]:
            if t.get("id") == task_id:
                return t
        return None

    # -- API -------------------------------------------------------------
    def create(
        self,
        goal: str,
        task: str,
        timeout_sec: float,
        session_id: str = "",
        task_id: str | None = None,
    ) -> str:
        with self._lock:
            if task_id:
                tid = str(task_id)
                tail = tid.rsplit("-", 1)[-1]
                if tail.isdigit():
                    self._data["next_seq"] = max(self._data["next_seq"], int(tail))
                existing = self._find(tid)
                if existing is not None:
                    self._data["tasks"].remove(existing)
            else:
                self._data["next_seq"] += 1
                tid = f"task-{self._data['next_seq']}"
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

    def mark_done(self, task_id: str, ok: bool, result: str = "", error: str = "") -> None:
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
                self._save()
                return
            t["status"] = status
            if status == "cancelled":
                t["reported"] = True
            t["result_summary"] = _clip(result, RESULT_MAX) if ok else ""
            t["error"] = _clip(error, ERROR_MAX)
            t["updated_at"] = now
            t["finished_at"] = now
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
            for t in self._data["tasks"]:
                if t.get("status") == "pending":
                    t["status"] = "cancelled"
                    t["reported"] = True
                    t["error"] = "interrupted"
                    t["updated_at"] = now
                    t["finished_at"] = now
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
                if st == "pending":
                    sec = int(float(t.get("timeout_sec") or 0))
                    line = f"- {tid} 保留中({sec}s) 依頼: {goal}"
                elif st == "done":
                    line = f"- {tid} 完了(未報告) 依頼: {goal} → 結果: {t.get('result_summary', '')}"
                elif st == "timeout":
                    line = f"- {tid} タイムアウト(未報告) 依頼: {goal}"
                else:
                    line = f"- {tid} 失敗(未報告) 依頼: {goal} ({t.get('error', '')})"
                lines.append(_clip(line, _BRIEF_LINE_MAX))
            return "\n".join(lines)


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
