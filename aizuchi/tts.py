from __future__ import annotations

import base64
import json
import os
import queue
import re
import shlex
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

    def __init__(
        self,
        python: str | Path | None = None,
        script: str | Path | None = None,
        env: dict[str, str] | None = None,
    ):
        self.python = Path(
            python or os.environ.get("IRODORI_PYTHON") or ROOT / "vendor/Irodori-TTS/.venv/Scripts/python.exe"
        )
        self.script = Path(script or ROOT / "scripts/tts_worker.py")
        self._env = {**os.environ, **env} if env else None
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
            env=self._env,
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
                    self._reset_proc()
                    raise RuntimeError("TTS worker exited")
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if "fatal" in obj:
                    self._reset_proc()
                    raise RuntimeError(f"TTS worker fatal: {obj['fatal']}")
                self._note_worker_line(obj)
                if obj.get("id") != req_id:
                    continue
                if "error" in obj:
                    raise RuntimeError(f"TTS worker error: {obj['error']}")
                path = Path(obj["path"])
                if not path.exists():
                    raise RuntimeError(f"TTS output missing: {path}")
                return path

    def _note_worker_line(self, obj: dict) -> None:
        pass

    def _reset_proc(self) -> None:
        proc = self.proc
        self.proc = None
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


def _default_local_voice_wav() -> str:
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    return str(local / "speech.cpp/models/herta.wav")


def build_speechcpp_cmd(
    binary: str,
    model: str,
    voice_name: str = "herta",
    voice_spec: str | None = None,
    device: str = "gpu",
    seed: str | int = "42",
    subcommand: str = "worker",
) -> list[str]:
    """Build the speech.cpp-protocol worker argv. voice_spec is a wav or voice gguf path."""
    spec = _default_local_voice_wav() if voice_spec is None else voice_spec
    return [
        binary,
        subcommand,
        model,
        "--add-voice",
        f"{voice_name}={spec}",
        "--voice",
        voice_name,
        "--device",
        device,
        "--seed",
        str(seed),
    ]


class SpeechCppTts:
    """Persistent speech.cpp-protocol worker subprocess (JSONL over stdin/stdout)."""

    SAMPLE_RATE = 48000

    def __init__(
        self,
        cmd: list[str] | None = None,
        *,
        model: str | None = None,
        device: str | None = None,
        voice_name: str | None = None,
        voice_spec: str | None = None,
        seed: str | int | None = None,
    ):
        self._cmd = cmd or self._default_cmd(
            model=model, device=device, voice_name=voice_name, voice_spec=voice_spec, seed=seed
        )
        self.proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._closing = threading.Event()

    @classmethod
    def _default_cmd(
        cls,
        *,
        model: str | None = None,
        device: str | None = None,
        voice_name: str | None = None,
        voice_spec: str | None = None,
        seed: str | int | None = None,
    ) -> list[str]:
        local = Path(os.environ.get("LOCALAPPDATA", ""))
        binary = os.environ.get("SPEECH_CPP_BIN") or shutil.which("speech") or str(
            local / "Programs/speech.cpp/current/speech.exe"
        )
        model = model or os.environ.get("SPEECH_CPP_MODEL") or "irodori-tts-v5-mf:q8_0"
        device = device or os.environ.get("SPEECH_CPP_DEVICE") or "gpu"
        if seed is None:
            seed = os.environ.get("SPEECH_CPP_SEED") or "42"
        voice_name = voice_name or os.environ.get("SPEECH_CPP_VOICE_NAME") or "herta"
        voice_spec = voice_spec or os.environ.get("SPEECH_CPP_VOICE_WAV") or _default_local_voice_wav()
        return build_speechcpp_cmd(binary, model, voice_name, voice_spec, device, seed)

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
        try:
            if proc.poll() is None:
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

    def _write_wav(self, pcm: bytes) -> Path:
        import numpy as np
        import soundfile as sf

        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        path = AUDIO_DIR / f"{uuid.uuid4().hex}.wav"
        data = np.frombuffer(pcm, dtype="<i2")
        sf.write(str(path), data, int(self.SAMPLE_RATE), subtype="PCM_16")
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


_CPU_PLACEHOLDERS = ("{binary}", "{model}", "{voice_name}", "{voice_spec}")


def _irodori_cpu_template_argv(template: str, values: dict[str, str]) -> list[str]:
    raw = template.strip()
    if raw.startswith("["):
        tokens = [str(t) for t in json.loads(raw)]
    elif os.name == "nt":
        tokens = [t.strip('"') for t in shlex.split(raw, posix=False)]
    else:
        tokens = shlex.split(raw)
    out = []
    for token in tokens:
        for key, val in values.items():
            token = token.replace("{" + key + "}", val)
        out.append(token)
    return out


class IrodoriCpuTts(SpeechCppTts):
    """irodori-cpu worker (same protocol 4 as speech.cpp; binary may be overridden via IRODORI_CPU_CMD)."""

    SAMPLE_RATE = 48000

    def __init__(
        self,
        cmd: list[str] | None = None,
        *,
        model: str | None = None,
        device: str | None = None,
        voice_name: str | None = None,
        voice_spec: str | None = None,
        seed: str | int | None = None,
    ):
        if not cmd:
            self.SAMPLE_RATE = int(os.environ.get("IRODORI_CPU_SAMPLE_RATE") or self.SAMPLE_RATE)
            cmd = self._cpu_cmd(
                model=model, device=device, voice_name=voice_name, voice_spec=voice_spec, seed=seed
            )
        super().__init__(cmd=cmd)

    @staticmethod
    def _cpu_cmd(
        *,
        model: str | None = None,
        device: str | None = None,
        voice_name: str | None = None,
        voice_spec: str | None = None,
        seed: str | int | None = None,
    ) -> list[str]:
        model = model or os.environ.get("IRODORI_CPU_MODEL") or "irodori-tts-v5-mf"
        voice_name = voice_name or os.environ.get("IRODORI_CPU_VOICE_NAME") or "herta"
        voice_spec = (
            voice_spec
            or os.environ.get("IRODORI_CPU_VOICE_SPEC")
            or os.environ.get("SPEECH_CPP_VOICE_WAV")
            or _default_local_voice_wav()
        )
        binary = os.environ.get("IRODORI_CPU_BIN") or shutil.which("irodori-cpu") or ""
        template = os.environ.get("IRODORI_CPU_CMD")
        if template:
            if not binary and "{binary}" in template:
                raise RuntimeError(
                    "irodori-cpu binary not found: set IRODORI_CPU_BIN, install irodori-cpu on PATH, or drop {binary} from IRODORI_CPU_CMD"
                )
            return _irodori_cpu_template_argv(
                template,
                {"binary": binary, "model": model, "voice_name": voice_name, "voice_spec": voice_spec},
            )
        if not binary:
            raise RuntimeError(
                "irodori-cpu binary not found: set IRODORI_CPU_BIN, install irodori-cpu on PATH, or set IRODORI_CPU_CMD"
            )
        device = device or os.environ.get("IRODORI_CPU_DEVICE") or "gpu"
        if seed is None:
            seed = os.environ.get("IRODORI_CPU_SEED") or "42"
        return build_speechcpp_cmd(binary, model, voice_name, voice_spec, device, seed)


def _chibi_root() -> Path:
    return ROOT / "vendor" / "chibi-tts"


def _chibi_python() -> Path:
    return Path(os.environ.get("CHIBI_TTS_PYTHON") or ROOT / ".venv-chibi/Scripts/python.exe")


def _chibi_dirs() -> tuple[Path, Path]:
    root = _chibi_root()
    model_dir = Path(os.environ.get("CHIBI_TTS_MODEL_DIR") or root / "chibi-tts-small")
    yomi_dir = Path(os.environ.get("CHIBI_TTS_YOMI_DIR") or root / "chibi-yomi-base")
    return model_dir, yomi_dir


class ChibiTts(IrodoriTts):
    """Persistent chibi-tts worker (JSONL id/text -> path, same protocol as IrodoriTts)."""

    SAMPLE_RATE = 24000

    def __init__(
        self,
        python: str | Path | None = None,
        script: str | Path | None = None,
        model_dir: str | Path | None = None,
        yomi_dir: str | Path | None = None,
        voice: str | None = None,
    ):
        default_model, default_yomi = _chibi_dirs()
        env = {
            "CHIBI_TTS_MODEL_DIR": str(model_dir or default_model),
            "CHIBI_TTS_YOMI_DIR": str(yomi_dir or default_yomi),
            "CHIBI_TTS_VOICE": str(voice or os.environ.get("CHIBI_TTS_VOICE") or "yamato"),
        }
        super().__init__(
            python=python or _chibi_python(),
            script=script or ROOT / "scripts/chibi_tts_worker.py",
            env=env,
        )
        self._ready = False

    def _note_worker_line(self, obj: dict) -> None:
        if obj.get("ready") or obj.get("type") == "ready":
            self._ready = True

    def _start(self) -> None:
        before = self.proc
        super()._start()
        if self.proc is not before:
            self._ready = False

    def warmup(self) -> None:
        with self._lock:
            self._start()
            if self._ready:
                return
            deadline = time.monotonic() + float(os.environ.get("TTS_TIMEOUT_SEC", "600"))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._reset_proc()
                    raise RuntimeError("TTS worker timeout")
                try:
                    line = self._lines.get(timeout=remaining)
                except queue.Empty:
                    self._reset_proc()
                    raise RuntimeError("TTS worker timeout")
                if line is None:
                    self._reset_proc()
                    raise RuntimeError("TTS worker exited")
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if "fatal" in obj:
                    self._reset_proc()
                    raise RuntimeError(f"TTS worker fatal: {obj['fatal']}")
                if obj.get("ready") or obj.get("type") == "ready":
                    self._ready = True
                    return


def _bin_available(path_str: str) -> bool:
    if not path_str:
        return False
    return Path(path_str).exists() or shutil.which(path_str) is not None


def list_tts_backends() -> list[dict]:
    """Lightweight availability check for each selectable backend (no process spawn)."""
    items = []

    local = Path(os.environ.get("LOCALAPPDATA", ""))
    speech_bin = os.environ.get("SPEECH_CPP_BIN") or shutil.which("speech") or str(
        local / "Programs/speech.cpp/current/speech.exe"
    )
    speech_ok = _bin_available(speech_bin)
    items.append(
        {
            "id": "irodori-v5",
            "label": "Irodori v5 (speech.cpp GPU)",
            "available": speech_ok,
            "reason": "" if speech_ok else f"speech.cpp binary not found: {speech_bin}",
            "detail": {
                "binary": speech_bin,
                "model": os.environ.get("SPEECH_CPP_MODEL") or "irodori-tts-v5-mf:q8_0",
                "device": os.environ.get("SPEECH_CPP_DEVICE") or "gpu",
            },
        }
    )

    cpu_template = os.environ.get("IRODORI_CPU_CMD") or ""
    cpu_bin = os.environ.get("IRODORI_CPU_BIN") or shutil.which("irodori-cpu") or ""
    template_needs_bin = "{binary}" in cpu_template if cpu_template else False
    cpu_bin_ok = _bin_available(cpu_bin)
    cpu_ok = (bool(cpu_template) and (not template_needs_bin or cpu_bin_ok)) or cpu_bin_ok
    items.append(
        {
            "id": "irodori-cpu",
            "label": "irodori-cpu (v5-Small-MF)",
            "available": cpu_ok,
            "reason": ""
            if cpu_ok
            else "irodori-cpu binary not found: set IRODORI_CPU_BIN or IRODORI_CPU_CMD",
            "detail": {
                "binary": cpu_bin,
                "model": os.environ.get("IRODORI_CPU_MODEL") or "irodori-tts-v5-mf",
                "cmd_template": cpu_template,
            },
        }
    )

    chibi_py = _chibi_python()
    model_dir, yomi_dir = _chibi_dirs()
    missing = []
    if not chibi_py.exists():
        missing.append(f"python not found: {chibi_py}")
    if not model_dir.is_dir():
        missing.append(f"model dir not found: {model_dir}")
    if not yomi_dir.is_dir():
        missing.append(f"yomi dir not found: {yomi_dir}")
    items.append(
        {
            "id": "chibi-tts",
            "label": "chibi-tts",
            "available": not missing,
            "reason": "; ".join(missing),
            "detail": {
                "python": str(chibi_py),
                "model_dir": str(model_dir),
                "yomi_dir": str(yomi_dir),
                "voice": os.environ.get("CHIBI_TTS_VOICE") or "yamato",
            },
        }
    )

    items.append({"id": "stub", "label": "Stub (beep)", "available": True, "reason": "", "detail": {}})
    return items


def get_tts(backend: str | None = None, *, voice: dict | None = None):
    name = (backend or os.environ.get("TTS_BACKEND") or "irodori-v5").strip().lower()
    if name == "speechcpp":
        name = "irodori-v5"
    voice_name = voice_spec = None
    if isinstance(voice, dict):
        vid = voice.get("id") or voice.get("voice_name")
        vpath = voice.get("path") or voice.get("voice_spec")
        if vid and vpath:
            voice_name, voice_spec = str(vid), str(vpath)
    if name == "stub":
        return StubTts()
    if name == "irodori":
        return IrodoriTts()
    if name == "irodori-v5":
        return SpeechCppTts(voice_name=voice_name, voice_spec=voice_spec)
    if name == "irodori-cpu":
        return IrodoriCpuTts(voice_name=voice_name, voice_spec=voice_spec)
    if name == "chibi-tts":
        return ChibiTts()
    raise ValueError(f"unknown TTS_BACKEND: {name}")
