from __future__ import annotations

import json
import logging
import math
import os
import queue
import subprocess
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = logging.getLogger("aizuchi")


def acting_worker_python() -> Path:
    return Path(os.environ.get("ACTING_TAGGER_PYTHON") or ROOT / ".venv-acting" / "Scripts" / "python.exe")


def _env_float(name: str, default: str) -> float:
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) else float(default)


def _ready_timeout() -> float:
    return _env_float("ACTING_READY_TIMEOUT_SEC", "60")


def _tag_timeout() -> float:
    return _env_float("ACTING_TIMEOUT_SEC", "15")


def _cooldown() -> float:
    return _env_float("ACTING_RETRY_COOLDOWN_SEC", "30")


def acting_available() -> bool:
    return acting_worker_python().exists() and (ROOT / "scripts" / "acting_worker.py").is_file()


class ActingTaggerClient:
    """Persistent acting-tag worker subprocess (JSONL over stdin/stdout)."""

    def __init__(
        self,
        python: str | Path | None = None,
        script: str | Path | None = None,
    ):
        self.python = Path(python) if python is not None else None
        self.script = Path(script) if script is not None else ROOT / "scripts" / "acting_worker.py"
        self.proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._ready = False
        self._retry_after = 0.0
        self._closing = threading.Event()
        self._reader_thread: threading.Thread | None = None

    def _reader(self, proc: subprocess.Popen, lines: queue.Queue) -> None:
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                lines.put(line)
        except Exception:
            pass
        finally:
            lines.put(None)

    def _start(self, deadline: float) -> None:
        if self.proc is not None and self.proc.poll() is None and self._ready:
            return
        self._reset_proc()
        python = self.python if self.python is not None else acting_worker_python()
        if not python.exists():
            raise RuntimeError(f"acting worker python not found: {python}")
        if not self.script.is_file():
            raise RuntimeError(f"acting worker script not found: {self.script}")
        lines = queue.Queue()
        proc = subprocess.Popen(
            [str(python), "-u", str(self.script)],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.proc = proc
        self._lines = lines
        self._reader_thread = threading.Thread(target=self._reader, args=(proc, lines), daemon=True)
        self._reader_thread.start()
        while True:
            if self._closing.is_set():
                raise RuntimeError("acting tagger closing")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("acting worker ready timeout")
            try:
                line = lines.get(timeout=min(remaining, 0.25))
            except queue.Empty:
                continue
            if self._closing.is_set():
                raise RuntimeError("acting tagger closing")
            if line is None:
                raise RuntimeError("acting worker exited during startup")
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if "fatal" in obj:
                raise RuntimeError(f"acting worker fatal: {obj['fatal']}")
            if obj.get("ready"):
                self._ready = True
                return

    def _reset_proc(self) -> None:
        proc = self.proc
        thread = self._reader_thread
        self.proc = None
        self._reader_thread = None
        self._ready = False
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        for pipe in (proc.stdin, proc.stdout):
            try:
                if pipe is not None:
                    pipe.close()
            except Exception:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1)

    def _tag_locked(self, text: str, context: str, deadline: float) -> str:
        self._start(deadline)
        assert self.proc is not None and self.proc.stdin is not None
        req_id = uuid.uuid4().hex
        req = {"id": req_id, "text": text, "context": context or None}
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        while True:
            if self._closing.is_set():
                raise RuntimeError("acting tagger closing")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("acting worker timeout")
            try:
                line = self._lines.get(timeout=min(remaining, 0.25))
            except queue.Empty:
                continue
            if self._closing.is_set():
                raise RuntimeError("acting tagger closing")
            if line is None:
                raise RuntimeError("acting worker exited")
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if "fatal" in obj:
                raise RuntimeError(f"acting worker fatal: {obj['fatal']}")
            if obj.get("id") != req_id:
                continue
            if "error" in obj:
                raise RuntimeError(f"acting worker error: {obj['error']}")
            tagged = obj.get("tagged")
            if not isinstance(tagged, str):
                raise RuntimeError("acting worker missing tagged")
            return tagged

    def warmup(self) -> None:
        # Start the worker and wait until ready. Never raises, never tags.
        if self._closing.is_set():
            return
        if not self._lock.acquire(timeout=0.5):
            return
        try:
            if self._closing.is_set():
                return
            try:
                self._start(time.monotonic() + _ready_timeout())
                self._retry_after = 0.0
            except Exception as exc:
                LOG.warning("acting tagger warmup failed: %s", exc)
                self._reset_proc()
                self._retry_after = time.monotonic() + _cooldown()
        finally:
            self._lock.release()

    def tag(self, text: str, context: str = "") -> str | None:
        """Return tagged text, or None on any failure (never raises)."""
        if self._closing.is_set():
            return None
        now = time.monotonic()
        if now < self._retry_after:
            return None
        deadline = now + _tag_timeout()
        if not self._lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            return None
        try:
            if self._closing.is_set():
                return None
            if time.monotonic() < self._retry_after:
                return None
            try:
                tagged = self._tag_locked(text, context, deadline)
                self._retry_after = 0.0
                return tagged
            except Exception as exc:
                LOG.warning("acting tagger failed: %s", exc)
                self._reset_proc()
                self._retry_after = time.monotonic() + _cooldown()
                return None
        finally:
            self._lock.release()

    def close(self) -> None:
        self._closing.set()
        with self._lock:
            self._reset_proc()


_acting_lock = threading.Lock()
_acting_client: ActingTaggerClient | None = None


def get_acting_tagger() -> ActingTaggerClient:
    global _acting_client
    with _acting_lock:
        if _acting_client is None:
            _acting_client = ActingTaggerClient()
        return _acting_client


def close_acting_tagger() -> None:
    global _acting_client
    with _acting_lock:
        client, _acting_client = _acting_client, None
    if client is not None:
        try:
            client.close()
        except Exception:
            pass
