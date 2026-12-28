from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = ROOT / "audio_out"

_SENT_RE = re.compile(r"[^。！？!?\n]+[。！？!?\n]+|[^。！？!?\n]+$")


def split_sentences(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    return [p.strip() for p in _SENT_RE.findall(text) if p.strip()]


class StubTts:
    """Beep WAV backend for plumbing tests."""

    def synth(self, text: str) -> Path:
        import numpy as np
        import soundfile as sf

        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        path = AUDIO_DIR / f"{uuid.uuid4().hex}.wav"
        sr = 16000
        t = np.linspace(0.0, 0.3, int(sr * 0.3), endpoint=False)
        fade = np.minimum(1.0, np.minimum(t / 0.02, (0.3 - t) / 0.02))
        wav = (0.12 * np.sin(2 * np.pi * 660.0 * t) * fade).astype(np.float32)
        sf.write(str(path), wav, sr)
        return path


class IrodoriTts:
    """Persistent Irodori-TTS worker subprocess (JSONL over stdin/stdout)."""

    def __init__(self, python: str | Path | None = None, script: str | Path | None = None):
        self.python = Path(
            python or os.environ.get("IRODORI_PYTHON") or ROOT / "vendor/Irodori-TTS/.venv/Scripts/python.exe"
        )
        self.script = Path(script or ROOT / "scripts/tts_worker.py")
        self.proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._lock = threading.Lock()

    def _reader(self, proc: subprocess.Popen, lines: queue.Queue) -> None:
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                lines.put(line)
        finally:
            lines.put(None)

    def _start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        if not self.python.exists():
            raise RuntimeError(f"TTS worker python not found: {self.python}")
        lines = queue.Queue()
        self._lines = lines
        self.proc = subprocess.Popen(
            [str(self.python), "-u", str(self.script)],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        threading.Thread(target=self._reader, args=(self.proc, lines), daemon=True).start()

    def synth(self, text: str) -> Path:
        with self._lock:
            self._start()
            assert self.proc is not None and self.proc.stdin is not None
            req_id = uuid.uuid4().hex
            self.proc.stdin.write(json.dumps({"id": req_id, "text": text}, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            deadline = time.monotonic() + float(os.environ.get("TTS_TIMEOUT_SEC", "600"))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("TTS worker timeout")
                try:
                    line = self._lines.get(timeout=remaining)
                except queue.Empty:
                    raise RuntimeError("TTS worker timeout")
                if line is None:
                    proc = self.proc
                    self.proc = None
                    if proc is not None:
                        try:
                            proc.wait(timeout=5)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                    raise RuntimeError("TTS worker exited")
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("id") != req_id:
                    continue
                if "error" in obj:
                    raise RuntimeError(f"TTS worker error: {obj['error']}")
                path = Path(obj["path"])
                if not path.exists():
                    raise RuntimeError(f"TTS output missing: {path}")
                return path

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass


def get_tts(backend: str | None = None):
    name = (backend or os.environ.get("TTS_BACKEND") or "irodori").strip().lower()
    if name == "stub":
        return StubTts()
    if name == "irodori":
        return IrodoriTts()
    raise ValueError(f"unknown TTS_BACKEND: {name}")
