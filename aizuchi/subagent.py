from __future__ import annotations

import collections
import json
import logging
import os
import queue
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path

LOG = logging.getLogger("aizuchi")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SESSIONS_DIR = DATA_DIR / "agent_sessions"
AGENT_DIR = DATA_DIR / "pi-agent"

WORKER_SYSTEM_PROMPT = (
    "あなたは音声会話エージェント「ヘルタ」の裏方サブエージェント。"
    "依頼された調査・検索・PC作業を、MCPツールやファイル・シェルを含む全ツールを使って自分で完結させる。"
    "最後に要点（結果・根拠URL・実行内容・不確実な点）を簡潔な日本語で報告する。質問で返さない。"
    "破壊的・不可逆な操作（削除・上書き・送金・外部投稿など）は実行せず、その旨を報告する。"
)

DEFAULT_SETTINGS = {
    "defaultProvider": "litellm",
    "defaultModel": "General",
    "defaultThinkingLevel": "off",
    "quietStartup": True,
    "httpIdleTimeoutMs": 1800000,
}


def _resolve_cli() -> str:
    explicit = os.environ.get("AIZUCHI_AGENT_CLI")
    if explicit:
        return explicit
    current = Path.home() / ".pi" / "pi-web" / "current.txt"
    try:
        if current.is_file():
            ver = current.read_text(encoding="utf-8").strip()
            cli = (
                Path.home()
                / ".pi"
                / "pi-web"
                / ver
                / "node_modules"
                / "@earendil-works"
                / "pi-coding-agent"
                / "dist"
                / "bundle"
                / "cli.js"
            )
            if ver and cli.is_file():
                return str(cli)
    except Exception:
        pass
    return "pi"


def _split_cmd(cmd: str) -> list[str]:
    if os.name == "nt":
        return [p.strip('"') for p in shlex.split(cmd, posix=False)]
    return shlex.split(cmd)


def build_argv(agent_dir: Path, sessions_dir: Path = SESSIONS_DIR) -> list[str]:
    custom = os.environ.get("AIZUCHI_AGENT_CMD")
    if custom:
        base = _split_cmd(custom)
    else:
        base = [os.environ.get("AIZUCHI_AGENT_NODE") or "node", _resolve_cli()]
    return [
        *base,
        "--mode",
        "rpc",
        "--session-dir",
        str(sessions_dir),
        "--agent-dir",
        str(agent_dir),
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
        "--no-approve",
        "--provider",
        os.environ.get("AIZUCHI_AGENT_PROVIDER") or "litellm",
        "--model",
        os.environ.get("AIZUCHI_AGENT_MODEL") or "General",
        "--thinking",
        os.environ.get("AIZUCHI_AGENT_THINKING") or "off",
        "--system-prompt",
        WORKER_SYSTEM_PROMPT,
    ]


def build_env(agent_dir: Path, sessions_dir: Path = SESSIONS_DIR) -> dict[str, str]:
    env = dict(os.environ)
    env["PI_OFFLINE"] = "1"
    env["PI_CODING_AGENT_DIR"] = str(agent_dir)
    env["PI_CODING_AGENT_SESSION_DIR"] = str(sessions_dir)
    return env


def _extract_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
        return "".join(parts)
    return ""


def _result_text(result) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return _extract_text({"content": content})
    try:
        return json.dumps(result, ensure_ascii=False)
    except Exception:
        return str(result)


def _summarize(value, limit: int = 160) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False)
        except Exception:
            text = str(value)
    return text[:limit]


_AGENT_DIR_LOCK = threading.Lock()


def _atomic_write(path: Path, data: bytes) -> None:
    try:
        if path.is_file() and path.read_bytes() == data:
            return
    except Exception:
        pass
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(data)
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass


class PiSubagent:
    """Single persistent pi RPC process with a FIFO one-at-a-time task queue."""

    def __init__(
        self,
        *,
        argv: list[str] | None = None,
        env: dict[str, str] | None = None,
        spawn=None,
        agent_dir: Path | None = None,
        source_agent_dir: Path | None = None,
        timeout: float | None = None,
    ):
        self.agent_dir = Path(agent_dir) if agent_dir else AGENT_DIR
        self.source_agent_dir = (
            Path(source_agent_dir) if source_agent_dir else Path.home() / ".pi" / "agent"
        )
        self.sessions_dir = SESSIONS_DIR
        self.argv = list(argv) if argv is not None else build_argv(self.agent_dir, self.sessions_dir)
        self.env = dict(env) if env is not None else build_env(self.agent_dir, self.sessions_dir)
        self._spawn = spawn or subprocess.Popen
        try:
            default_timeout = float(os.environ.get("AIZUCHI_AGENT_TIMEOUT_SEC") or 180)
        except ValueError:
            default_timeout = 180.0
        self.timeout = float(timeout) if timeout is not None else default_timeout
        self._cwd = os.environ.get("AIZUCHI_AGENT_CWD") or r"C:\Users\Owner"

        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._proc_lock = threading.RLock()
        self._spawn_lock = threading.Lock()
        self._tasks: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._closing = threading.Event()
        self._proc = None
        self._stdin = None
        self._reader: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._proc_dead = threading.Event()
        self._pending: dict[str, queue.Queue] = {}
        self._id_counter = 0
        self._task_counter = 0
        self._current: dict | None = None
        self._last_assistant_text = ""

    # --- agent dir isolation ---
    def _prepare_agent_dir(self) -> None:
        with _AGENT_DIR_LOCK:
            self.agent_dir.mkdir(parents=True, exist_ok=True)
            settings_path = self.agent_dir / "settings.json"
            existing: dict = {}
            if settings_path.is_file():
                try:
                    loaded = json.loads(settings_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing = loaded
                except Exception:
                    existing = {}
            settings = {**DEFAULT_SETTINGS, **existing}
            _atomic_write(
                settings_path, json.dumps(settings, ensure_ascii=False, indent=2).encode("utf-8")
            )
            for name in ("models.json", "mcp.json"):
                src = self.source_agent_dir / name
                if src.is_file():
                    _atomic_write(self.agent_dir / name, src.read_bytes())
            src_auth = self.source_agent_dir / "auth.json"
            try:
                auth = json.loads(src_auth.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(f"auth source unreadable: {type(exc).__name__}") from None
            if not isinstance(auth, dict) or "litellm" not in auth:
                raise RuntimeError("auth source missing litellm entry")
            _atomic_write(
                self.agent_dir / "auth.json",
                json.dumps({"litellm": auth["litellm"]}, ensure_ascii=False).encode("utf-8"),
            )

    # --- process / RPC plumbing ---
    def _next_id(self) -> str:
        with self._lock:
            self._id_counter += 1
            return f"c{self._id_counter}"

    def _write(self, cmd: dict) -> None:
        with self._write_lock:
            stdin = self._stdin
            if stdin is None:
                raise RuntimeError("subagent stdin unavailable")
            stdin.write(json.dumps(cmd, ensure_ascii=False) + "\n")
            stdin.flush()

    def _rpc_call(self, cmd: dict, timeout: float = 10.0) -> dict | None:
        rid = self._next_id()
        payload = dict(cmd)
        payload["id"] = rid
        waiter: queue.Queue = queue.Queue()
        with self._lock:
            self._pending[rid] = waiter
        try:
            self._write(payload)
            try:
                return waiter.get(timeout=timeout)
            except queue.Empty:
                return None
        finally:
            with self._lock:
                self._pending.pop(rid, None)

    def _ensure_process(self) -> None:
        with self._spawn_lock:
            with self._proc_lock:
                proc = self._proc
                if proc is not None and proc.poll() is None and not self._proc_dead.is_set():
                    return
                old_reader, old_stderr = self._cleanup_process_locked()
            self._join_threads(old_reader, old_stderr)
            with self._proc_lock:
                self._prepare_agent_dir()
                proc = self._spawn(
                    self.argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    cwd=self._cwd,
                    env=self.env,
                )
                self._proc = proc
                self._stdin = proc.stdin
                self._proc_dead.clear()
                self._last_assistant_text = ""
                self._reader = threading.Thread(
                    target=self._reader_loop, args=(proc,), daemon=True
                )
                self._stderr_thread = threading.Thread(
                    target=self._stderr_loop, args=(proc,), daemon=True
                )
                self._reader.start()
                self._stderr_thread.start()

    def _join_threads(self, *threads) -> None:
        for thread in threads:
            if thread is not None and thread is not threading.current_thread() and thread.is_alive():
                thread.join(timeout=1.0)

    def _cleanup_process_locked(self):
        proc = self._proc
        stdin = self._stdin
        reader = self._reader
        stderr_thread = self._stderr_thread
        self._proc = None
        self._stdin = None
        self._reader = None
        self._stderr_thread = None
        if stdin is not None:
            try:
                stdin.close()
            except Exception:
                pass
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
        with self._lock:
            for waiter in list(self._pending.values()):
                try:
                    waiter.put_nowait(None)
                except Exception:
                    pass
            self._pending.clear()
        return reader, stderr_thread

    def _reader_loop(self, proc) -> None:
        try:
            for raw in proc.stdout:
                line = raw.strip("\r\n")
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    self._handle_event(obj, proc)
        except Exception as exc:
            LOG.warning("subagent reader ended: %s", type(exc).__name__)
        finally:
            drain = False
            with self._proc_lock:
                if self._proc is proc:
                    self._proc_dead.set()
                    drain = True
            if drain:
                with self._lock:
                    for waiter in list(self._pending.values()):
                        try:
                            waiter.put_nowait(None)
                        except Exception:
                            pass

    def _stderr_loop(self, proc) -> None:
        try:
            for raw in proc.stderr:
                line = raw.rstrip()
                if line:
                    LOG.info("agent stderr: %s", line[:500])
        except Exception:
            pass

    def _handle_event(self, obj: dict, proc) -> None:
        with self._proc_lock:
            if self._proc is not proc:
                return
        kind = obj.get("type")
        if kind == "response":
            rid = obj.get("id")
            if rid is not None:
                with self._lock:
                    waiter = self._pending.pop(str(rid), None)
                if waiter is not None:
                    waiter.put(obj)
            return
        task = self._current
        if kind == "message_update":
            ev = obj.get("assistantMessageEvent") or {}
            if ev.get("type") == "text_delta" and task is not None:
                delta = str(ev.get("delta") or "")
                if delta:
                    self._emit(task, {"kind": "text", "delta": delta})
            return
        if kind == "message_end":
            msg = obj.get("message") or {}
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                text = _extract_text(msg)
                if text:
                    with self._lock:
                        self._last_assistant_text = text
            return
        if kind == "tool_execution_start":
            if task is not None:
                self._emit(
                    task,
                    {
                        "kind": "tool_start",
                        "name": str(obj.get("toolName") or ""),
                        "args": _summarize(obj.get("args")),
                    },
                )
            return
        if kind == "tool_execution_end":
            duration = obj.get("durationMs")
            if task is not None:
                self._emit(
                    task,
                    {
                        "kind": "tool_end",
                        "name": str(obj.get("toolName") or ""),
                        "ok": not bool(obj.get("isError")),
                        "duration_ms": duration if isinstance(duration, (int, float)) else 0,
                        "summary": _result_text(obj.get("result"))[:200],
                    },
                )
            return
        if kind == "agent_settled":
            if task is not None:
                with self._lock:
                    task["aborted"] = bool(obj.get("aborted"))
                task["settled"].set()

    def _emit(self, task: dict, event: dict) -> None:
        try:
            task["on_event"](event)
        except Exception as exc:
            LOG.warning("subagent on_event failed: %s", type(exc).__name__)

    # --- worker ---
    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker = worker
        worker.start()

    def _worker_loop(self) -> None:
        while not self._closing.is_set():
            try:
                task = self._tasks.get(timeout=0.2)
            except queue.Empty:
                continue
            if task is None:
                break
            self._run_task(task)
        while True:
            try:
                task = self._tasks.get_nowait()
            except queue.Empty:
                break
            if task is not None:
                self._finish(task, False, "", "closed")

    def _run_task(self, task: dict) -> None:
        ok = False
        result = ""
        error = ""
        try:
            self._ensure_process()
            with self._lock:
                self._last_assistant_text = ""
                self._current = task
                task["settled"].clear()
                task["aborted"] = False
            try:
                self._rpc_call({"type": "new_session"}, timeout=10.0)
            except Exception as exc:
                LOG.warning("agent new_session failed: %s", type(exc).__name__)
            resp = self._rpc_call(
                {"type": "prompt", "message": task["task"]}, timeout=min(30.0, self.timeout)
            )
            if resp is None:
                error = "prompt response timeout"
            elif not resp.get("success"):
                error = f"prompt failed: {resp.get('error') or 'unknown'}"
            else:
                data_obj = resp.get("data")
                data = data_obj if isinstance(data_obj, dict) else {}
                disposition = data.get("disposition")
                if disposition in ("failed", "cancelled", "canceled", "handled") or (
                    disposition is not None and disposition not in ("started", "queued")
                ):
                    error = f"prompt {disposition}"
                else:
                    self._emit(task, {"kind": "status", "status": "started"})
            deadline = time.monotonic() + self.timeout
            timed_out = False
            while not error:
                if task["settled"].wait(0.05):
                    break
                if self._proc_dead.is_set():
                    error = "process exited"
                    break
                if self._closing.is_set():
                    error = "closed"
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    error = "timeout"
                    try:
                        self._write({"type": "abort"})
                    except Exception:
                        pass
                    grace = time.monotonic() + 1.5
                    while time.monotonic() < grace and not task["settled"].is_set():
                        if self._proc_dead.is_set():
                            break
                        time.sleep(0.02)
                    break
            if not error:
                if task.get("aborted"):
                    error = "aborted"
                else:
                    text = self._last_assistant_text
                    if not text:
                        resp = self._rpc_call({"type": "get_last_assistant_text"}, timeout=5.0)
                        if resp and resp.get("success"):
                            text = str((resp.get("data") or {}).get("text") or "")
                    # worker は最終テキストで報告する契約。ツール実行のみの空応答も失敗にする。
                    if not text.strip():
                        error = "empty response"
                    else:
                        ok = True
                        result = text
            if timed_out and not task["settled"].is_set():
                with self._proc_lock:
                    old_reader, old_stderr = self._cleanup_process_locked()
                self._join_threads(old_reader, old_stderr)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                self._current = None
        self._finish(task, ok, result, error)

    def _finish(self, task: dict, ok: bool, result: str, error: str) -> None:
        self._emit(task, {"kind": "status", "status": "done" if ok else "failed"})
        try:
            task["on_done"](
                {
                    "ok": ok,
                    "result": result,
                    "error": error,
                    "task": task["task"],
                    "id": task["id"],
                }
            )
        except Exception as exc:
            LOG.warning("subagent on_done failed: %s", type(exc).__name__)

    # --- public API ---
    def submit(self, task: str, *, on_event=None, on_done, task_id: str | None = None) -> str:
        if task_id is not None:
            tid = task_id
        else:
            with self._lock:
                self._task_counter += 1
                tid = f"task-{self._task_counter}"
        item = {
            "id": tid,
            "task": task,
            "on_event": on_event or (lambda event: None),
            "on_done": on_done,
            "settled": threading.Event(),
            "aborted": False,
        }
        with self._lock:
            closed = self._closing.is_set()
            if not closed:
                self._ensure_worker()
                self._tasks.put(item)
        if closed:
            try:
                on_done(
                    {"ok": False, "result": "", "error": "closed", "task": task, "id": tid}
                )
            except Exception as exc:
                LOG.warning("subagent on_done failed: %s", type(exc).__name__)
        return tid

    def prewarm(self) -> None:
        try:
            self._ensure_worker()
            self._ensure_process()
            resp = self._rpc_call({"type": "get_state"}, timeout=30.0)
            if not resp or not resp.get("success"):
                raise RuntimeError("get_state failed")
        except Exception as exc:
            LOG.warning("subagent prewarm failed: %s", type(exc).__name__)

    def close(self) -> None:
        with self._lock:
            if not self._closing.is_set():
                self._closing.set()
                self._tasks.put(None)
        worker = self._worker
        if worker is not None and worker is not threading.current_thread() and worker.is_alive():
            worker.join(timeout=3.0)
        with self._proc_lock:
            proc = self._proc
            stdin = self._stdin
            reader = self._reader
            stderr_thread = self._stderr_thread
            self._proc = None
            self._stdin = None
        if stdin is not None:
            try:
                stdin.close()
            except Exception:
                pass
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        for thread in (reader, stderr_thread):
            if thread is not None and thread is not threading.current_thread() and thread.is_alive():
                thread.join(timeout=1.0)
        with self._lock:
            for waiter in list(self._pending.values()):
                try:
                    waiter.put_nowait(None)
                except Exception:
                    pass
            self._pending.clear()
        self._worker = None



class PiSubagentPool:
    """Fixed-size pool of PiSubagent workers, one task per worker at a time."""

    def __init__(self, max_workers: int | None = None, factory=None):
        if max_workers is None:
            raw = os.environ.get("AIZUCHI_AGENT_CONCURRENCY")
            try:
                max_workers = int(raw) if raw else 2
            except ValueError:
                max_workers = 2
        self.max_workers = max(1, min(4, int(max_workers)))
        self._factory = factory or PiSubagent
        self._lock = threading.Lock()
        self._entries: list[dict] = []
        self._pending: collections.deque = collections.deque()
        self._counter = 0
        self._closed = False

    def _pick_free_locked(self):
        for entry in self._entries:
            if not entry["busy"] and not entry["prewarming"]:
                return entry
        return None

    def _pop_pending_locked(self):
        if self._closed or not self._pending:
            return None
        entry = self._pick_free_locked()
        if entry is None:
            return None
        item = self._pending.popleft()
        entry["busy"] = True
        entry["item"] = item
        return entry, item

    def _clear_entry_locked(self, entry: dict, item: dict) -> None:
        if entry.get("item") is item:
            entry["item"] = None
            entry["busy"] = False

    def submit(self, task: str, *, on_event=None, on_done) -> str:
        with self._lock:
            self._counter += 1
            tid = f"task-{self._counter}"
            item = {
                "id": tid,
                "task": task,
                "on_event": on_event or (lambda event: None),
                "on_done": on_done,
                "notified": False,
            }
            closed_res = None
            dispatch = None
            if self._closed:
                item["notified"] = True
                closed_res = {
                    "ok": False,
                    "result": "",
                    "error": "closed",
                    "task": task,
                    "id": tid,
                }
            else:
                entry = self._pick_free_locked()
                if entry is not None:
                    entry["busy"] = True
                    entry["item"] = item
                    dispatch = (entry, item)
                elif len(self._entries) < self.max_workers:
                    try:
                        worker = self._factory()
                    except Exception as exc:
                        item["notified"] = True
                        closed_res = {
                            "ok": False,
                            "result": "",
                            "error": f"submit failed: {type(exc).__name__}",
                            "task": task,
                            "id": tid,
                        }
                    else:
                        entry = {
                            "worker": worker,
                            "busy": True,
                            "item": item,
                            "prewarmed": False,
                            "prewarming": False,
                        }
                        self._entries.append(entry)
                        dispatch = (entry, item)
                else:
                    self._pending.append(item)
        if closed_res is not None:
            self._call_on_done(item, closed_res)
        elif dispatch is not None:
            self._dispatch(*dispatch)
        return tid

    def _call_on_done(self, item: dict, res: dict) -> None:
        try:
            item["on_done"](res)
        except Exception as exc:
            LOG.warning("pool on_done failed: %s", type(exc).__name__)

    def _dispatch(self, entry: dict, item: dict) -> None:
        worker = entry["worker"]
        while True:
            with self._lock:
                closed_now = self._closed
                closed_item = None
                if closed_now:
                    if not item["notified"]:
                        item["notified"] = True
                        closed_item = item
                    self._clear_entry_locked(entry, item)
            if closed_now:
                if closed_item is not None:
                    self._call_on_done(
                        closed_item,
                        {
                            "ok": False,
                            "result": "",
                            "error": "closed",
                            "task": closed_item["task"],
                            "id": closed_item["id"],
                        },
                    )
                return

            def wrapped(res, item=item, entry=entry):
                self._worker_done(entry, item, res)

            try:
                worker.submit(
                    item["task"],
                    on_event=item["on_event"],
                    on_done=wrapped,
                    task_id=item["id"],
                )
                return
            except Exception as exc:
                failed_res = {
                    "ok": False,
                    "result": "",
                    "error": f"submit failed: {type(exc).__name__}",
                    "task": item["task"],
                    "id": item["id"],
                }
                failed_item = None
                next_pair = None
                with self._lock:
                    if not item["notified"]:
                        item["notified"] = True
                        failed_item = item
                    self._clear_entry_locked(entry, item)
                    next_pair = self._pop_pending_locked()
                if failed_item is not None:
                    self._call_on_done(failed_item, failed_res)
                if next_pair is None:
                    return
                entry, item = next_pair

    def _worker_done(self, entry: dict, item: dict, res) -> None:
        result = dict(res) if isinstance(res, dict) else {}
        result["id"] = item["id"]
        next_pair = None
        with self._lock:
            if item["notified"]:
                return
            item["notified"] = True
            self._clear_entry_locked(entry, item)
            if not self._closed:
                next_pair = self._pop_pending_locked()
        if next_pair is not None:
            self._dispatch(*next_pair)
        self._call_on_done(item, result)

    def prewarm(self) -> None:
        claimed = []
        with self._lock:
            if self._closed:
                return
            while len(self._entries) < self.max_workers:
                try:
                    worker = self._factory()
                except Exception as exc:
                    LOG.warning("pool prewarm spawn failed: %s", type(exc).__name__)
                    break
                self._entries.append(
                    {
                        "worker": worker,
                        "busy": False,
                        "item": None,
                        "prewarmed": False,
                        "prewarming": False,
                    }
                )
            for entry in self._entries:
                if not entry["prewarmed"] and not entry["prewarming"] and not entry["busy"]:
                    entry["prewarming"] = True
                    claimed.append(entry)
        for entry in claimed:
            ok = False
            try:
                entry["worker"].prewarm()
                ok = True
            except Exception as exc:
                LOG.warning("pool prewarm failed: %s", type(exc).__name__)
            pair = None
            with self._lock:
                entry["prewarming"] = False
                if ok:
                    entry["prewarmed"] = True
                if not self._closed and not entry["busy"]:
                    pair = self._pop_pending_locked()
            if pair is not None:
                self._dispatch(*pair)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._pending)
            self._pending.clear()
            entries = list(self._entries)
            closing_items = []
            for item in pending:
                if not item["notified"]:
                    item["notified"] = True
                    closing_items.append(item)
            for entry in entries:
                if entry["busy"]:
                    item = entry.get("item")
                    entry["busy"] = False
                    entry["item"] = None
                    if item is not None and not item["notified"]:
                        item["notified"] = True
                        closing_items.append(item)
        for item in closing_items:
            self._call_on_done(
                item,
                {
                    "ok": False,
                    "result": "",
                    "error": "closed",
                    "task": item["task"],
                    "id": item["id"],
                },
            )
        for entry in entries:
            try:
                entry["worker"].close()
            except Exception as exc:
                LOG.warning("pool close failed: %s", type(exc).__name__)
