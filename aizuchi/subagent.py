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

from aizuchi import attachments as attachments_mod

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
    "ユーザーに見せたい成果物（画像・テキスト・PDF、各25MB以下）を、"
    "タスク本文で指定された出力ディレクトリに保存すれば添付としてユーザーに届く。"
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
        self._items: dict[str, dict] = {}
        self._id_counter = 0
        self._task_counter = 0
        self._current: dict | None = None
        self._last_assistant_text = ""
        self._session_established = False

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
                self._session_established = False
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
        self._session_established = False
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
                    with self._lock:
                        task["partial"] = (str(task.get("partial") or "") + delta)[:4000]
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
        task_timeout = float(task.get("timeout") or self.timeout)
        deadline = time.monotonic() + task_timeout
        ok = False
        result = ""
        error = ""
        timed_out = False
        cancelled = False
        prompt_sent = False
        try:
            self._ensure_process()
            with self._lock:
                self._last_assistant_text = ""
                self._current = task
                task["settled"].clear()
                task["aborted"] = False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                error = "timeout"
            elif task["cancel"].is_set():
                cancelled = True
                error = "cancelled"
            else:
                reuse = os.environ.get("AIZUCHI_AGENT_REUSE_SESSION", "1") != "0"
                if not (reuse and self._session_established):
                    try:
                        resp = self._rpc_call(
                            {"type": "new_session"}, timeout=min(10.0, remaining)
                        )
                    except Exception as exc:
                        LOG.warning("agent new_session failed: %s", type(exc).__name__)
                        resp = None
                    if isinstance(resp, dict) and resp.get("success"):
                        self._session_established = True
                    remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    error = "timeout"
                elif task["cancel"].is_set():
                    cancelled = True
                    error = "cancelled"
                else:
                    prompt_sent = True
                    resp = self._rpc_call(
                        {"type": "prompt", "message": task["task"]},
                        timeout=min(30.0, remaining),
                    )
                    if resp is None:
                        timed_out = True
                        error = "timeout"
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
            while not error:
                if task["cancel"].is_set():
                    cancelled = True
                    error = "cancelled"
                    break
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
                    break
            if task["cancel"].is_set():
                cancelled = True
                error = "cancelled"
            if (timed_out or cancelled) and prompt_sent:
                try:
                    self._write({"type": "abort"})
                except Exception:
                    pass
                grace = time.monotonic() + 1.5
                while time.monotonic() < grace and not task["settled"].is_set():
                    if self._proc_dead.is_set():
                        break
                    time.sleep(0.02)
            if cancelled and prompt_sent and not task["settled"].is_set():
                with self._proc_lock:
                    old_reader, old_stderr = self._cleanup_process_locked()
                self._join_threads(old_reader, old_stderr)
            if not error:
                if task.get("aborted"):
                    error = "aborted"
                else:
                    text = self._last_assistant_text
                    if not text:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            timed_out = True
                            error = "timeout"
                        else:
                            resp = self._rpc_call(
                                {"type": "get_last_assistant_text"},
                                timeout=min(5.0, remaining),
                            )
                            if resp is None:
                                timed_out = True
                                error = "timeout"
                            elif resp.get("success"):
                                text = str((resp.get("data") or {}).get("text") or "")
                    if task["cancel"].is_set():
                        cancelled = True
                        error = "cancelled"
                    if not error:
                        # worker は最終テキストで報告する契約。ツール実行のみの空応答も失敗にする。
                        if not text.strip():
                            error = "empty response"
                        else:
                            ok = True
                            result = text
            if timed_out:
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
        with self._lock:
            if task["cancel"].is_set():
                ok = False
                result = ""
                error = "cancelled"
            task["finished"] = True
            if self._items.get(task["id"]) is task:
                self._items.pop(task["id"], None)
            partial = ""
            if not ok and error != "cancelled":
                partial = str(task.get("partial") or "")[:4000]
        self._emit(task, {"kind": "status", "status": "done" if ok else "failed"})
        payload = {
            "ok": ok,
            "result": result,
            "error": error,
            "task": task["task"],
            "id": task["id"],
        }
        if partial:
            payload["partial_result"] = partial
        try:
            task["on_done"](payload)
        except Exception as exc:
            LOG.warning("subagent on_done failed: %s", type(exc).__name__)

    # --- public API ---
    def submit(
        self,
        task: str,
        *,
        on_event=None,
        on_done,
        task_id: str | None = None,
        timeout_sec: float | None = None,
    ) -> str:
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
            "cancel": threading.Event(),
            "finished": False,
            "aborted": False,
            "partial": "",
            "timeout": float(timeout_sec) if timeout_sec is not None else None,
        }
        with self._lock:
            closed = self._closing.is_set()
            if not closed:
                self._items[tid] = item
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

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            task = self._items.get(str(task_id))
            if task is None or task.get("finished"):
                return False
            ev = task.get("cancel")
            if ev is None or ev.is_set():
                return False
            ev.set()
            return True

    def steer(self, task_id: str, message: str) -> bool:
        with self._lock:
            task = self._items.get(str(task_id))
            if task is None or task.get("finished") or self._current is not task:
                return False
        try:
            self._write({"type": "steer", "message": str(message or "")})
            return True
        except Exception as exc:
            LOG.warning("subagent steer failed: %s", type(exc).__name__)
            return False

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
            self._session_established = False
            self._items.clear()
            for waiter in list(self._pending.values()):
                try:
                    waiter.put_nowait(None)
                except Exception:
                    pass
            self._pending.clear()
        self._worker = None



def _resolve_retries(retries) -> int:
    if retries is None:
        raw = os.environ.get("AIZUCHI_AGENT_RETRIES")
        try:
            retries = int(raw) if raw not in (None, "") else 1
        except (TypeError, ValueError):
            retries = 1
    else:
        try:
            retries = int(retries)
        except (TypeError, ValueError):
            retries = 1
    return max(0, min(3, retries))


def _event_summary(ev) -> str:
    if not isinstance(ev, dict):
        return str(ev)[:120]
    kind = str(ev.get("kind") or "")
    if kind == "text":
        return ("text: " + str(ev.get("delta") or ""))[-120:]
    if kind == "tool_start":
        return f"tool_start: {ev.get('name', '')} {str(ev.get('args') or '')[:80]}"[:120]
    if kind == "tool_end":
        return f"tool_end: {ev.get('name', '')} ok={ev.get('ok', '')}"[:120]
    if kind == "status":
        return f"status: {ev.get('status', '')}"[:120]
    if kind == "retry":
        return f"retry: attempt={ev.get('attempt', '')}/{ev.get('max_attempts', '')}"[:120]
    return (kind + (": " + str(ev.get("message") or "") if ev.get("message") else ""))[:120]


def _inject_dep_result(task: str, dep_id: str, result: str) -> str:
    return f"# 依存タスク {dep_id} の結果\n{str(result or '')[:2000]}\n\n# タスク\n{task}"


class PiSubagentPool:
    """Runs tasks on resident PiSubagent workers, reusing idle ones."""

    def __init__(self, max_workers: int | None = None, factory=None, outbox_root=None):
        if max_workers is None:
            raw = os.environ.get("AIZUCHI_AGENT_CONCURRENCY")
            try:
                max_workers = int(raw) if raw else 5
            except ValueError:
                max_workers = 5
        self.max_workers = max(1, min(5, int(max_workers)))
        self._factory = factory or PiSubagent
        self._outbox_root = Path(outbox_root) if outbox_root is not None else None
        self._lock = threading.Lock()
        self._active: list[dict] = []
        self._pending: collections.deque = collections.deque()
        self._idle: list[dict] = []
        try:
            ttl = float(os.environ.get("AIZUCHI_AGENT_IDLE_TTL_SEC") or 600)
        except ValueError:
            ttl = 600.0
        self._idle_ttl = ttl if ttl > 0 else 0.0
        self._counter = 0
        self._closed = False

    def _fail_res(self, item: dict, error: str, partial_result: str = "") -> dict:
        res = {
            "ok": False,
            "result": "",
            "error": error,
            "task": item["task"],
            "id": item["id"],
            "attempts": int(item.get("attempts") or 0),
        }
        if partial_result:
            res["partial_result"] = partial_result
        return res

    def _call_on_done(self, item: dict, res: dict) -> None:
        try:
            item["on_done"](res)
        except Exception as exc:
            LOG.warning("pool on_done failed: %s", type(exc).__name__)
        finally:
            if self._outbox_root is not None:
                try:
                    attachments_mod.clear_outbox(self._outbox_root, item["id"])
                except Exception as exc:
                    LOG.warning("pool outbox cleanup failed: %s", type(exc).__name__)

    def _emit_item_event(self, item: dict, ev: dict) -> None:
        item["last_event"] = _event_summary(ev)
        try:
            item["on_event"](ev)
        except Exception as exc:
            LOG.warning("pool on_event failed: %s", type(exc).__name__)

    def _close_worker(self, worker) -> None:
        try:
            worker.close()
        except Exception as exc:
            LOG.warning("pool worker close failed: %s", type(exc).__name__)

    def _remove_active_locked(self, entry: dict) -> None:
        try:
            self._active.remove(entry)
        except ValueError:
            pass

    def _call_on_started(self, item: dict) -> None:
        cb = item.get("on_started")
        if cb is None:
            return
        try:
            cb(item["id"])
        except Exception as exc:
            LOG.warning("pool on_started failed: %s", type(exc).__name__)

    def _prune_idle_locked(self, now: float | None = None) -> list:
        if self._idle_ttl <= 0:
            return []
        now = time.monotonic() if now is None else now
        keep, expired = [], []
        for entry in self._idle:
            if now - entry["since"] > self._idle_ttl:
                expired.append(entry["worker"])
            else:
                keep.append(entry)
        self._idle = keep
        return expired

    def _take_idle_locked(self):
        expired = self._prune_idle_locked()
        if not self._idle:
            return None, expired
        return self._idle.pop()["worker"], expired

    def _resolve_dep_locked(self, item: dict):
        dep = item.get("depends_on") or ""
        if not dep:
            return "ready", "", ""
        resolver = item.get("dep_resolver")
        rec = None
        if resolver is not None:
            try:
                rec = resolver(dep)
            except Exception as exc:
                LOG.warning("pool dep_resolver failed: %s", type(exc).__name__)
                rec = None
        if not isinstance(rec, dict):
            return "fail", f"dependency {dep} not found", ""
        status = str(rec.get("status") or "")
        if status == "done":
            result = rec.get("result") or rec.get("result_summary") or ""
            return "ready", str(result), ""
        if status in ("pending", "retrying", "running", "queued", ""):
            return "wait", "", ""
        error = str(rec.get("error") or status or "failed")
        partial = str(rec.get("partial_result") or "")[:4000]
        return "fail", error, partial

    def submit(
        self,
        task: str,
        *,
        timeout_sec: float,
        on_event=None,
        on_done,
        on_started=None,
        task_id: str | None = None,
        retries: int | None = None,
        depends_on: str | None = None,
        dep_resolver=None,
    ) -> str:
        max_attempts = 1 + _resolve_retries(retries)
        with self._lock:
            expired = self._prune_idle_locked()
            if task_id is not None:
                tid = str(task_id)
                tail = tid.rsplit("-", 1)[-1]
                if tail.isdigit():
                    self._counter = max(self._counter, int(tail))
            else:
                self._counter += 1
                tid = f"task-{self._counter}"
            item = {
                "id": tid,
                "task": task,
                "timeout_sec": float(timeout_sec),
                "on_event": on_event or (lambda event: None),
                "on_done": on_done,
                "on_started": on_started,
                "started_called": False,
                "notified": False,
                "cancel_requested": False,
                "cancel_applied": False,
                "attempts": 0,
                "max_attempts": max_attempts,
                "depends_on": str(depends_on or ""),
                "dep_resolver": dep_resolver,
                "dep_ready": False,
                "state": "queued",
                "started_at": None,
                "last_event": "",
                "partial_result": "",
            }
            if self._closed:
                item["notified"] = True
                action = "closed"
            else:
                self._pending.append(item)
                action = "pending"
        for worker in expired:
            self._close_worker(worker)
        if action == "closed":
            self._call_on_done(item, self._fail_res(item, "closed"))
        else:
            self._start_next_pending()
        return tid

    def _start_next_pending(self) -> None:
        while True:
            entry = None
            item = None
            error = ""
            failed_item = None
            failed_res = None
            with self._lock:
                expired = self._prune_idle_locked()
                if self._closed or len(self._active) >= self.max_workers:
                    pass
                elif self._pending:
                    chosen_idx = None
                    chosen_action = None
                    for idx, cand in enumerate(self._pending):
                        if cand.get("notified"):
                            continue
                        dep = cand.get("depends_on") or ""
                        if not dep or cand.get("dep_ready"):
                            chosen_idx = idx
                            chosen_action = ("ready", "", "")
                            break
                        action, text, partial = self._resolve_dep_locked(cand)
                        if action == "wait":
                            continue
                        chosen_idx = idx
                        chosen_action = (action, text, partial)
                        break
                    if chosen_idx is not None:
                        item = self._pending[chosen_idx]
                        del self._pending[chosen_idx]
                        assert chosen_action is not None
                        action, text, partial = chosen_action
                        if action == "fail":
                            item["notified"] = True
                            item["state"] = "failed"
                            err = f"dependency {item['depends_on']} failed: {text}"
                            if partial:
                                err += f": {partial[:500]}"
                            failed_item = item
                            failed_res = self._fail_res(item, err, partial)
                            item = None
                        elif action == "ready" and item.get("depends_on") and not item.get("dep_ready"):
                            if text:
                                item["task"] = _inject_dep_result(item["task"], item["depends_on"], text)
                            item["dep_ready"] = True
                        if item is not None:
                            worker, more = self._take_idle_locked()
                            expired.extend(more)
                            if worker is None:
                                try:
                                    worker = self._factory()
                                except Exception as exc:
                                    item["notified"] = True
                                    item["state"] = "failed"
                                    error = f"submit failed: {type(exc).__name__}"
                            if worker is not None:
                                entry = {"worker": worker, "item": item}
                                self._active.append(entry)
            for worker in expired:
                self._close_worker(worker)
            if failed_item is not None:
                self._call_on_done(failed_item, failed_res or self._fail_res(failed_item, "failed"))
                continue
            if error:
                assert item is not None
                self._call_on_done(item, self._fail_res(item, error))
                continue
            if entry is None:
                return
            assert item is not None
            self._dispatch(entry, item)
            continue

    def _dispatch(self, entry: dict, item: dict) -> None:
        worker = entry["worker"]
        with self._lock:
            closed_now = self._closed
            closed_item = None
            if closed_now:
                if not item["notified"]:
                    item["notified"] = True
                    closed_item = item
                self._remove_active_locked(entry)
            else:
                item["state"] = "running"
                item["attempts"] = int(item.get("attempts") or 0) + 1
                if item.get("started_at") is None:
                    item["started_at"] = time.monotonic()
        if closed_now:
            self._close_worker(worker)
            if closed_item is not None:
                self._call_on_done(closed_item, self._fail_res(closed_item, "closed"))
            return

        def wrapped_event(ev, item=item):
            item["last_event"] = _event_summary(ev)
            try:
                item["on_event"](ev)
            except Exception as exc:
                LOG.warning("pool on_event failed: %s", type(exc).__name__)

        def wrapped(res, item=item, entry=entry):
            self._worker_done(entry, item, res)

        task_text = item["task"]
        if self._outbox_root is not None:
            try:
                outbox = attachments_mod.prepare_outbox(self._outbox_root, item["id"])
                if outbox is not None:
                    task_text = attachments_mod.task_prefix(outbox) + str(task_text)
            except Exception as exc:
                LOG.warning("pool outbox prepare failed: %s", type(exc).__name__)

        try:
            worker.submit(
                task_text,
                on_event=wrapped_event,
                on_done=wrapped,
                task_id=item["id"],
                timeout_sec=item["timeout_sec"],
            )
        except Exception as exc:
            failed_item = None
            with self._lock:
                if not item["notified"]:
                    item["notified"] = True
                    item["state"] = "failed"
                    failed_item = item
                self._remove_active_locked(entry)
            self._close_worker(worker)
            if failed_item is not None:
                self._call_on_done(
                    failed_item, self._fail_res(failed_item, f"submit failed: {type(exc).__name__}")
                )
            self._start_next_pending()
            return

        with self._lock:
            need_cancel = item["cancel_requested"] and not item["cancel_applied"]
            call_started = not item["started_called"]
            item["started_called"] = True
        if need_cancel:
            fn = getattr(worker, "cancel", None)
            if fn is not None:
                try:
                    if fn(item["id"]):
                        with self._lock:
                            item["cancel_applied"] = True
                except Exception as exc:
                    LOG.warning("pool cancel failed: %s", type(exc).__name__)
        if call_started:
            self._call_on_started(item)

    def _worker_done(self, entry: dict, item: dict, res) -> None:
        result = dict(res) if isinstance(res, dict) else {}
        result["id"] = item["id"]
        result["task"] = item["task"]
        result["attempts"] = int(item.get("attempts") or 0)
        worker = entry["worker"]
        to_close = False
        retry_ev = None
        with self._lock:
            if item["notified"]:
                return
            err = str(result.get("error") or "")
            retryable = (
                result.get("ok") is not True
                and not item.get("cancel_requested")
                and not self._closed
                and err != "cancelled"
                and not err.startswith("dependency")
            )
            if retryable and item["attempts"] < item["max_attempts"]:
                item["state"] = "retrying"
                item["last_event"] = f"retry {item['attempts'] + 1}/{item['max_attempts']}"
                self._remove_active_locked(entry)
                self._pending.appendleft(item)
                retry_ev = {
                    "kind": "retry",
                    "attempt": item["attempts"] + 1,
                    "max_attempts": item["max_attempts"],
                }
                action = "retry"
            else:
                item["notified"] = True
                item["state"] = "done" if result.get("ok") is True else "failed"
                self._remove_active_locked(entry)
                if (
                    result.get("ok") is True
                    and not item.get("cancel_requested")
                    and not self._closed
                ):
                    self._idle.append({"worker": worker, "since": time.monotonic()})
                else:
                    to_close = True
                action = "final"
        if action == "retry":
            self._close_worker(worker)
            assert retry_ev is not None
            self._emit_item_event(item, retry_ev)
            self._start_next_pending()
            return
        if to_close:
            self._close_worker(worker)
        self._call_on_done(item, result)
        self._start_next_pending()

    def steer(self, task_id: str, message: str) -> bool:
        tid = str(task_id)
        worker = None
        with self._lock:
            for entry in self._active:
                if entry["item"]["id"] == tid:
                    worker = entry["worker"]
                    break
        if worker is None:
            return False
        fn = getattr(worker, "steer", None)
        if fn is None:
            return False
        try:
            return bool(fn(tid, message))
        except Exception as exc:
            LOG.warning("pool steer failed: %s", type(exc).__name__)
            return False

    def status(self) -> list[dict]:
        now = time.monotonic()
        out: list[dict] = []
        with self._lock:
            for entry in list(self._active):
                item = entry["item"]
                if item.get("notified"):
                    continue
                out.append(self._status_item_locked(item, now))
            for item in list(self._pending):
                if item.get("notified"):
                    continue
                out.append(self._status_item_locked(item, now))
        return out

    def _status_item_locked(self, item: dict, now: float) -> dict:
        started = item.get("started_at")
        state = str(item.get("state") or "queued")
        elapsed = 0.0
        if started is not None:
            elapsed = max(0.0, now - float(started))
        return {
            "id": item["id"],
            "state": state,
            "attempts": int(item.get("attempts") or 0),
            "max_attempts": int(item.get("max_attempts") or 1),
            "elapsed_s": round(elapsed, 1),
            "depends_on": str(item.get("depends_on") or ""),
            "last_event": str(item.get("last_event") or "")[:200],
            "task": item.get("task", ""),
        }

    def cancel(self, task_id: str) -> bool:
        tid = str(task_id)
        pending_item = None
        active_entry = None
        cancel_fn = None
        with self._lock:
            for i, item in enumerate(self._pending):
                if item["id"] == tid:
                    del self._pending[i]
                    if not item["notified"]:
                        item["notified"] = True
                        pending_item = item
                    break
            else:
                for entry in self._active:
                    item = entry["item"]
                    if item["id"] == tid:
                        if item.get("cancel_requested"):
                            return False
                        fn = getattr(entry["worker"], "cancel", None)
                        if fn is None:
                            return False
                        item["cancel_requested"] = True
                        active_entry = entry
                        cancel_fn = fn
                        break
                else:
                    return False
        if pending_item is not None:
            self._call_on_done(
                pending_item,
                {
                    "ok": False,
                    "result": "",
                    "error": "cancelled",
                    "task": pending_item["task"],
                    "id": tid,
                    "attempts": int(pending_item.get("attempts") or 0),
                },
            )
            self._start_next_pending()
            return True
        if active_entry is not None:
            assert cancel_fn is not None
            try:
                ok = bool(cancel_fn(tid))
            except Exception as exc:
                LOG.warning("pool cancel failed: %s", type(exc).__name__)
                ok = False
            if ok:
                with self._lock:
                    active_entry["item"]["cancel_applied"] = True
            return ok
        return False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._pending)
            self._pending.clear()
            active = list(self._active)
            self._active.clear()
            idle = [entry["worker"] for entry in self._idle]
            self._idle = []
            closing_items = []
            for item in pending:
                if not item["notified"]:
                    item["notified"] = True
                    closing_items.append(item)
            for entry in active:
                item = entry["item"]
                if not item["notified"]:
                    item["notified"] = True
                    closing_items.append(item)
        for item in closing_items:
            self._call_on_done(item, self._fail_res(item, "closed"))
        for entry in active:
            self._close_worker(entry["worker"])
        for worker in idle:
            self._close_worker(worker)
