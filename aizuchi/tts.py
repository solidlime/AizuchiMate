from __future__ import annotations

import base64
import json
import os
import queue
import re
import shutil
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

    def warmup(self) -> None:
        pass

    def close(self) -> None:
        pass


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
        self._closing = threading.Event()

    def _reader(self, proc: subprocess.Popen, lines: queue.Queue) -> None:
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                lines.put(line)
        finally:
            lines.put(None)

    def _start(self) -> None:
        if self._closing.is_set():
            raise RuntimeError("TTS worker closing")
        if self.proc is not None and self.proc.poll() is None:
            return
        if not self.python.exists():
            raise RuntimeError(f"TTS worker python not found: {self.python}")
        lines = queue.Queue()
        self._lines = lines
        proc = subprocess.Popen(
            [str(self.python), "-u", str(self.script)],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.proc = proc
        if self._closing.is_set():
            self.proc = None
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            raise RuntimeError("TTS worker closing")
        threading.Thread(target=self._reader, args=(proc, lines), daemon=True).start()

    def warmup(self) -> None:
        with self._lock:
            self._start()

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
        self._closing.set()
        proc = self.proc
        self.proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


class SpeechCppTts:
    """Persistent speech.cpp worker subprocess (protocol 3, JSONL over stdin/stdout)."""

    SAMPLE_RATE = 48000

    def __init__(self, cmd: list[str] | None = None):
        self._cmd = cmd or self._default_cmd()
        self.proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._closing = threading.Event()

    @staticmethod
    def _default_cmd() -> list[str]:
        local = Path(os.environ.get("LOCALAPPDATA", ""))
        binary = os.environ.get("SPEECH_CPP_BIN") or shutil.which("speech") or str(
            local / "Programs/speech.cpp/current/speech.exe"
        )
        model = os.environ.get("SPEECH_CPP_MODEL") or "irodori-tts-v5-mf:q8_0"
        device = os.environ.get("SPEECH_CPP_DEVICE") or "gpu"
        seed = os.environ.get("SPEECH_CPP_SEED") or "42"
        voice_name = os.environ.get("SPEECH_CPP_VOICE_NAME") or "herta"
        voice_wav = os.environ.get("SPEECH_CPP_VOICE_WAV") or str(local / "speech.cpp/models/herta.wav")
        return [
            binary,
            "worker",
            model,
            "--add-voice",
            f"{voice_name}={voice_wav}",
            "--voice",
            voice_name,
            "--device",
            device,
            "--seed",
            str(seed),
        ]

    def _reader(self, proc: subprocess.Popen, lines: queue.Queue) -> None:
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                lines.put(line)
        finally:
            lines.put(None)

    def _start(self) -> None:
        if self._closing.is_set():
            raise RuntimeError("TTS worker closing")
        if self.proc is not None and self.proc.poll() is None:
            return
        lines = queue.Queue()
        self._lines = lines
        proc = subprocess.Popen(
            self._cmd,
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.proc = proc
        if self._closing.is_set():
            self._reset_proc()
            raise RuntimeError("TTS worker closing")
        threading.Thread(target=self._reader, args=(proc, lines), daemon=True).start()
        deadline = time.monotonic() + float(os.environ.get("TTS_TIMEOUT_SEC", "600"))
        try:
            if self._closing.is_set():
                raise RuntimeError("TTS worker closing")
            while True:
                if self._closing.is_set():
                    raise RuntimeError("TTS worker closing")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("TTS worker timeout")
                try:
                    line = self._lines.get(timeout=min(remaining, 0.1))
                except queue.Empty:
                    continue
                if line is None:
                    raise RuntimeError("TTS worker exited")
                obj = self._parse(line)
                if obj is None:
                    continue
                kind = obj.get("type")
                if kind == "ready":
                    return
                if kind == "fatal":
                    raise RuntimeError(f"TTS worker fatal: {obj.get('error') or obj}")
        except Exception:
            self._reset_proc()
            raise

    def _reset_proc(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _get_line(self, deadline: float):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("TTS worker timeout")
        try:
            return self._lines.get(timeout=remaining)
        except queue.Empty:
            raise RuntimeError("TTS worker timeout")

    @staticmethod
    def _write_wav(pcm: bytes) -> Path:
        import numpy as np
        import soundfile as sf

        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        path = AUDIO_DIR / f"{uuid.uuid4().hex}.wav"
        data = np.frombuffer(pcm, dtype="<i2")
        sf.write(str(path), data, SpeechCppTts.SAMPLE_RATE, subtype="PCM_16")
        return path

    def warmup(self) -> None:
        with self._lock:
            self._start()

    @staticmethod
    def _parse(line: str):
        line = line.strip()
        if not line:
            return None
        try:
            return json.loads(line)
        except Exception:
            return None

    def synth(self, text: str) -> Path:
        with self._lock:
            self._start()
            assert self.proc is not None and self.proc.stdin is not None
            deadline = time.monotonic() + float(os.environ.get("TTS_TIMEOUT_SEC", "600"))
            try:
                req_id = uuid.uuid4().hex
                self.proc.stdin.write(
                    json.dumps({"type": "synthesize", "id": req_id, "text": text}, ensure_ascii=False) + "\n"
                )
                self.proc.stdin.flush()
                chunks: list[bytes] = []
                while True:
                    line = self._get_line(deadline)
                    if line is None:
                        raise RuntimeError("TTS worker exited")
                    obj = self._parse(line)
                    if obj is None or obj.get("id") != req_id:
                        continue
                    kind = obj.get("type")
                    if kind == "chunk":
                        chunks.append(base64.b64decode(obj.get("pcm", "")))
                    elif kind == "end":
                        if obj.get("stop") not in (None, "complete"):
                            raise RuntimeError(f"TTS worker stopped: {obj.get('stop')}")
                        return self._write_wav(b"".join(chunks))
                    elif kind == "error":
                        raise RuntimeError(f"TTS worker error: {obj.get('error')}")
                    elif kind == "cancelled":
                        raise RuntimeError("TTS worker cancelled")
                    elif kind == "fatal":
                        raise RuntimeError(f"TTS worker fatal: {obj.get('error') or obj}")
                    # progress and unknown event types are ignored
            except Exception:
                self._reset_proc()
                raise

    def close(self) -> None:
        self._closing.set()
        # Terminate without the lock: a synth blocked on a silent worker holds it,
        # and closing its stdout is what unblocks that synth.
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        if self._lock.acquire(timeout=5):
            try:
                self._reset_proc()
            finally:
                self._lock.release()
        else:
            proc = self.proc or proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass


def get_tts(backend: str | None = None):
    name = (backend or os.environ.get("TTS_BACKEND") or "speechcpp").strip().lower()
    if name == "stub":
        return StubTts()
    if name == "irodori":
        return IrodoriTts()
    if name == "speechcpp":
        return SpeechCppTts()
    raise ValueError(f"unknown TTS_BACKEND: {name}")
