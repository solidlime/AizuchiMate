import queue
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from aizuchi.tts import IrodoriTts


def test_reader_puts_none_into_its_own_queue_not_new_one():
    tts = IrodoriTts.__new__(IrodoriTts)
    old_q = queue.Queue()
    new_q = queue.Queue()
    tts._lines = new_q
    proc = SimpleNamespace(stdout=iter(["hello\n"]))
    tts._reader(proc, old_q)  # type: ignore[arg-type]
    assert old_q.get_nowait() == "hello\n"
    assert old_q.get_nowait() is None
    assert new_q.empty()


def test_dead_worker_restarts_and_second_synth_succeeds(tmp_path, monkeypatch):
    state = tmp_path / "started"
    script = tmp_path / "stub_worker.py"
    worker_lines = [
        "import json, sys",
        "from pathlib import Path",
        f"state = Path({str(state)!r})",
        "first = not state.exists()",
        "state.write_text('1')",
        "for line in sys.stdin:",
        "    req = json.loads(line)",
        "    if first:",
        "        sys.exit(1)",
        "    out = state.parent / (req['id'] + '.wav')",
        "    out.write_bytes(b'RIFFxxxx')",
        "    print(json.dumps({'id': req['id'], 'path': str(out)}), flush=True)",
    ]
    script.write_text(chr(10).join(worker_lines) + chr(10), encoding="utf-8")
    monkeypatch.setenv("TTS_TIMEOUT_SEC", "5")
    tts = IrodoriTts(python=sys.executable, script=script)
    try:
        with pytest.raises(RuntimeError, match="TTS worker exited"):
            tts.synth("一度目")
        out = tts.synth("二度目")
        assert out.exists()
        assert out.parent == tmp_path
    finally:
        tts.close()


def _write_speechcpp_stub(path: Path, mode: str = "ok") -> Path:
    script = path / f"speech_worker_{mode}.py"
    lines = [
        "import base64, json, struct, sys",
        f"MODE = {mode!r}",
        "print(json.dumps({'type': 'ready', 'protocol': 3, 'version': 'stub'}), flush=True)",
        "for line in sys.stdin:",
        "    req = json.loads(line)",
        "    if req.get('type') != 'synthesize':",
        "        continue",
        "    rid = req['id']",
        "    if MODE == 'error':",
        "        print(json.dumps({'type': 'error', 'id': rid, 'error': {'message': 'boom'}}), flush=True)",
        "        continue",
        "    samples = struct.pack('<4h', 100, -200, 300, -400)",
        "    for seq in range(2):",
        "        part = base64.b64encode(samples[seq * 4:(seq + 1) * 4]).decode()",
        "        print(json.dumps({'type': 'chunk', 'id': rid, 'seq': seq, 'pcm': part}), flush=True)",
        "    print(json.dumps({'type': 'progress', 'id': rid, 'percent': 100}), flush=True)",
        "    print(json.dumps({'type': 'end', 'id': rid, 'seed': 42, 'samples': 4, 'stop': 'complete'}), flush=True)",
    ]
    script.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    return script


def test_speechcpp_synth_writes_wav_from_chunks(tmp_path, monkeypatch):
    import soundfile as sf

    from aizuchi.tts import SpeechCppTts
    import aizuchi.tts as tts_mod

    monkeypatch.setattr(tts_mod, "AUDIO_DIR", tmp_path / "audio_out")
    script = _write_speechcpp_stub(tmp_path, "ok")
    monkeypatch.setenv("TTS_TIMEOUT_SEC", "5")
    tts = SpeechCppTts(cmd=[sys.executable, "-u", str(script)])
    try:
        out = tts.synth("うん。")
        assert out.exists()
        assert out.parent == tmp_path / "audio_out"
        data, sr = sf.read(str(out), dtype="int16")
        assert sr == 48000
        assert data.shape == (4,)
        assert data.tolist() == [100, -200, 300, -400]
        out2 = tts.synth("うん、はい。")
        assert out2.exists()
        data2, sr2 = sf.read(str(out2), dtype="int16")
        assert sr2 == 48000 and data2.tolist() == [100, -200, 300, -400]
    finally:
        tts.close()


def test_speechcpp_error_response_raises(tmp_path, monkeypatch):
    from aizuchi.tts import SpeechCppTts

    script = _write_speechcpp_stub(tmp_path, "error")
    monkeypatch.setenv("TTS_TIMEOUT_SEC", "5")
    tts = SpeechCppTts(cmd=[sys.executable, "-u", str(script)])
    try:
        with pytest.raises(RuntimeError, match="TTS worker error"):
            tts.synth("だめ")
    finally:
        tts.close()


def test_speechcpp_dead_worker_restarts_and_second_synth_succeeds(tmp_path, monkeypatch):
    import aizuchi.tts as tts_mod
    from aizuchi.tts import SpeechCppTts

    monkeypatch.setattr(tts_mod, "AUDIO_DIR", tmp_path / "audio_out")
    state = tmp_path / "started"
    script = tmp_path / "stub_speech_dead.py"
    lines = [
        "import base64, json, struct, sys",
        "from pathlib import Path",
        f"state = Path({str(state)!r})",
        "first = not state.exists()",
        "state.write_text('1')",
        "print(json.dumps({'type': 'ready', 'protocol': 3, 'version': 'stub'}), flush=True)",
        "for line in sys.stdin:",
        "    req = json.loads(line)",
        "    if first:",
        "        sys.exit(1)",
        "    rid = req['id']",
        "    part = base64.b64encode(struct.pack('<2h', 1, 2)).decode()",
        "    print(json.dumps({'type': 'chunk', 'id': rid, 'seq': 0, 'pcm': part}), flush=True)",
        "    print(json.dumps({'type': 'end', 'id': rid, 'samples': 2, 'stop': 'complete'}), flush=True)",
    ]
    script.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    monkeypatch.setenv("TTS_TIMEOUT_SEC", "5")
    tts = SpeechCppTts(cmd=[sys.executable, "-u", str(script)])
    try:
        with pytest.raises(RuntimeError, match="TTS worker exited"):
            tts.synth("一度目")
        out = tts.synth("二度目")
        assert out.exists()
    finally:
        tts.close()


def test_speechcpp_close_unblocks_when_worker_is_silent(tmp_path, monkeypatch):
    import threading
    import time

    from aizuchi.tts import SpeechCppTts

    marker = tmp_path / "request_received"
    script = tmp_path / "stub_speech_silent.py"
    lines = [
        "import json, sys, time",
        "from pathlib import Path",
        "print(json.dumps({'type': 'ready', 'protocol': 3, 'version': 'stub'}), flush=True)",
        "for line in sys.stdin:",
        f"    Path({str(marker)!r}).write_text('1')",
        "    time.sleep(30)",
    ]
    script.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    monkeypatch.setenv("TTS_TIMEOUT_SEC", "120")
    tts = SpeechCppTts(cmd=[sys.executable, "-u", str(script)])
    err: list[BaseException] = []

    def call() -> None:
        try:
            tts.synth("沈黙")
        except BaseException as exc:  # noqa: BLE001
            err.append(exc)

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert marker.exists(), "synth request was not sent"

    t0 = time.monotonic()
    tts.close()
    dt = time.monotonic() - t0
    assert dt < 5.0
    thread.join(timeout=5)
    assert err and "exited" in str(err[0])


def test_speechcpp_warmup_aborts_and_kills_spawned_proc_when_closing(monkeypatch):
    import threading
    import time

    import aizuchi.tts as tts_mod
    from aizuchi.tts import SpeechCppTts

    class FakeProc:
        def __init__(self):
            self.returncode = None
            self.terminated = False
            self.killed = False
            self.stdin = None
            self.stdout = self
            self._release = threading.Event()

        def __iter__(self):
            return self

        def __next__(self):
            self._release.wait(5)
            raise StopIteration

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = 0
            self._release.set()

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            self.killed = True
            self.returncode = -9
            self._release.set()

    fake_proc = FakeProc()
    monkeypatch.setattr(tts_mod.subprocess, "Popen", lambda *a, **k: fake_proc)
    tts = SpeechCppTts(cmd=["fake"])
    err: list[BaseException] = []

    def call() -> None:
        try:
            tts.warmup()
        except BaseException as exc:  # noqa: BLE001
            err.append(exc)

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    deadline = time.monotonic() + 2
    while tts.proc is not fake_proc and time.monotonic() < deadline:
        time.sleep(0.01)
    assert tts.proc is fake_proc
    tts._closing.set()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert err and "closing" in str(err[0])
    assert fake_proc.terminated or fake_proc.killed
    assert tts.proc is None


def test_build_speechcpp_cmd_voice_spec_gguf(tmp_path):
    from aizuchi.tts import build_speechcpp_cmd

    wav = tmp_path / "herta.wav"
    cmd = build_speechcpp_cmd(
        binary="speech",
        model="irodori-tts-v5-mf:q8_0",
        voice_name="herta",
        voice_spec=str(wav),
        device="gpu",
        seed="42",
    )
    assert cmd == [
        "speech",
        "worker",
        "irodori-tts-v5-mf:q8_0",
        "--add-voice",
        f"herta={wav}",
        "--voice",
        "herta",
        "--device",
        "gpu",
        "--seed",
        "42",
    ]
    gguf = build_speechcpp_cmd(
        binary="speech",
        model="m",
        voice_name="v",
        voice_spec="v.gguf",
        device="cpu",
        seed=7,
    )
    assert "v=v.gguf" in gguf
    assert gguf[gguf.index("--device") + 1] == "cpu"
    assert gguf[gguf.index("--seed") + 1] == "7"


def test_speechcpp_overrides_model_device_voice(monkeypatch):
    from aizuchi.tts import SpeechCppTts

    monkeypatch.setenv("SPEECH_CPP_BIN", "/bin/speech")
    monkeypatch.setenv("SPEECH_CPP_MODEL", "env-model")
    monkeypatch.setenv("SPEECH_CPP_VOICE_NAME", "envvoice")
    monkeypatch.setenv("SPEECH_CPP_VOICE_WAV", "/env/voice.wav")
    monkeypatch.setenv("SPEECH_CPP_DEVICE", "gpu")
    monkeypatch.setenv("SPEECH_CPP_SEED", "1")
    default_cmd = SpeechCppTts()._cmd
    assert default_cmd[:3] == ["/bin/speech", "worker", "env-model"]
    assert "envvoice=/env/voice.wav" in default_cmd
    assert default_cmd[default_cmd.index("--seed") + 1] == "1"

    custom = SpeechCppTts(
        model="other-model",
        device="cpu",
        voice_name="herta2",
        voice_spec="C:/models/herta.gguf",
        seed=99,
    )
    cmd = custom._cmd
    assert cmd[:3] == ["/bin/speech", "worker", "other-model"]
    assert "herta2=C:/models/herta.gguf" in cmd
    assert cmd[cmd.index("--voice") + 1] == "herta2"
    assert cmd[cmd.index("--device") + 1] == "cpu"
    assert cmd[cmd.index("--seed") + 1] == "99"


def test_get_tts_resolves_new_ids_and_aliases(monkeypatch, tmp_path):
    from aizuchi.tts import (
        ChibiTts,
        IrodoriCpuTts,
        IrodoriTts,
        SpeechCppTts,
        StubTts,
        get_tts,
    )

    monkeypatch.setenv("SPEECH_CPP_BIN", "/bin/speech")
    monkeypatch.setenv("IRODORI_CPU_CMD", "irodori-cpu worker {model} --add-voice {voice_name}={voice_spec} --voice {voice_name}")
    assert isinstance(get_tts("stub"), StubTts)
    assert isinstance(get_tts("irodori"), IrodoriTts)
    assert isinstance(get_tts("irodori-v5"), SpeechCppTts)
    assert isinstance(get_tts("speechcpp"), SpeechCppTts)
    assert isinstance(get_tts("irodori-cpu"), IrodoriCpuTts)
    assert isinstance(get_tts("chibi-tts"), ChibiTts)
    monkeypatch.setenv("TTS_BACKEND", "irodori-v5")
    assert isinstance(get_tts(), SpeechCppTts)
    monkeypatch.setenv("TTS_BACKEND", "irodori-cpu")
    assert isinstance(get_tts(), IrodoriCpuTts)
    with pytest.raises(ValueError):
        get_tts("nope")


def test_irodori_cpu_cmd_defaults_and_env(monkeypatch):
    import aizuchi.tts as tts_mod
    from aizuchi.tts import IrodoriCpuTts

    monkeypatch.setattr(tts_mod.shutil, "which", lambda name: "/usr/bin/irodori-cpu" if name == "irodori-cpu" else None)
    for key in ("IRODORI_CPU_BIN", "IRODORI_CPU_MODEL", "IRODORI_CPU_CMD", "IRODORI_CPU_VOICE_SPEC", "IRODORI_CPU_VOICE_NAME", "IRODORI_CPU_SAMPLE_RATE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SPEECH_CPP_VOICE_WAV", "/voices/herta.wav")
    tts = IrodoriCpuTts()
    assert tts._cmd[0] == "/usr/bin/irodori-cpu"
    assert tts._cmd[1:3] == ["worker", "irodori-tts-v5-mf"]
    assert "herta=/voices/herta.wav" in tts._cmd
    assert tts._cmd[tts._cmd.index("--voice") + 1] == "herta"
    assert tts.SAMPLE_RATE == 48000

    monkeypatch.setenv("IRODORI_CPU_MODEL", "custom/model")
    monkeypatch.setenv("IRODORI_CPU_SAMPLE_RATE", "44100")
    tts2 = IrodoriCpuTts()
    assert tts2._cmd[2] == "custom/model"
    assert tts2.SAMPLE_RATE == 44100


def test_irodori_cpu_cmd_template_json_and_spaces(monkeypatch):
    from aizuchi.tts import IrodoriCpuTts

    monkeypatch.setenv(
        "IRODORI_CPU_CMD",
        '["wsl", "irodori-cpu", "worker", "{model}", "--add-voice", "{voice_name}={voice_spec}", "--voice", "{voice_name}"]',
    )
    monkeypatch.delenv("IRODORI_CPU_MODEL", raising=False)
    tts = IrodoriCpuTts()
    assert tts._cmd[:3] == ["wsl", "irodori-cpu", "worker"]
    assert tts._cmd[3] == "irodori-tts-v5-mf"
    assert f"herta={tts._cmd[5].split('=', 1)[1]}" == tts._cmd[5]

    monkeypatch.setenv(
        "IRODORI_CPU_CMD",
        "irodori-cpu worker {model} --add-voice {voice_name}={voice_spec} --voice {voice_name}",
    )
    tts2 = IrodoriCpuTts()
    assert tts2._cmd[0] == "irodori-cpu"
    assert tts2._cmd[2] == "irodori-tts-v5-mf"


def test_irodori_cpu_unavailable_raises(monkeypatch):
    import aizuchi.tts as tts_mod
    from aizuchi.tts import IrodoriCpuTts

    monkeypatch.delenv("IRODORI_CPU_BIN", raising=False)
    monkeypatch.delenv("IRODORI_CPU_CMD", raising=False)
    monkeypatch.setattr(tts_mod.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="irodori-cpu"):
        IrodoriCpuTts()


def _write_chibi_worker(path: Path, mode: str = "ok") -> Path:
    script = path / f"chibi_worker_{mode}.py"
    lines = [
        "import json, sys, wave",
        "from pathlib import Path",
        f"MODE = {mode!r}",
        "def emit(o):",
        "    print(json.dumps(o), flush=True)",
        "if MODE == 'fatal':",
        "    emit({'fatal': 'chibi_tts missing: no module'})",
        "    sys.exit(2)",
        "emit({'ready': True})",
        "for line in sys.stdin:",
        "    line = line.strip()",
        "    if not line:",
        "        continue",
        "    req = json.loads(line)",
        "    rid = req['id']",
        "    if MODE == 'error':",
        "        emit({'id': rid, 'error': 'boom'})",
        "        continue",
        "    out = Path(__file__).parent / (rid + '.wav')",
        "    with wave.open(str(out), 'wb') as w:",
        "        w.setnchannels(1)",
        "        w.setsampwidth(2)",
        "        w.setframerate(24000)",
        "        w.writeframes(b'\\x00\\x00' * 4)",
        "    emit({'id': rid, 'path': str(out)})",
    ]
    script.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    return script


def test_chibi_tts_warmup_and_synth(tmp_path, monkeypatch):
    from aizuchi.tts import ChibiTts

    script = _write_chibi_worker(tmp_path, "ok")
    monkeypatch.setenv("TTS_TIMEOUT_SEC", "5")
    tts = ChibiTts(python=sys.executable, script=script)
    try:
        tts.warmup()
        out = tts.synth("こんにちは")
        assert out.exists()
        assert ChibiTts.SAMPLE_RATE == 24000
    finally:
        tts.close()


def test_chibi_tts_fatal_and_error_raise(tmp_path, monkeypatch):
    from aizuchi.tts import ChibiTts

    monkeypatch.setenv("TTS_TIMEOUT_SEC", "5")
    fatal_script = _write_chibi_worker(tmp_path, "fatal")
    tts = ChibiTts(python=sys.executable, script=fatal_script)
    try:
        with pytest.raises(RuntimeError, match="fatal"):
            tts.warmup()
    finally:
        tts.close()

    err_script = _write_chibi_worker(tmp_path, "error")
    tts2 = ChibiTts(python=sys.executable, script=err_script)
    try:
        tts2.warmup()
        with pytest.raises(RuntimeError, match="TTS worker error"):
            tts2.synth("だめ")
    finally:
        tts2.close()


def test_chibi_tts_missing_python_raises(tmp_path):
    from aizuchi.tts import ChibiTts

    tts = ChibiTts(python=tmp_path / "nope" / "python.exe", script=tmp_path / "w.py")
    with pytest.raises(RuntimeError, match="python not found"):
        tts.warmup()


def test_chibi_worker_script_imports_without_chibi_tts_and_reports_fatal(tmp_path):
    import subprocess

    script = Path(__file__).resolve().parent.parent / "scripts" / "chibi_tts_worker.py"
    assert script.exists()
    env = dict(**__import__("os").environ)
    env["CHIBI_TTS_MODEL_DIR"] = str(tmp_path / "no-model")
    env["CHIBI_TTS_YOMI_DIR"] = str(tmp_path / "no-yomi")
    env["CHIBI_TTS_VOICE"] = "yamato"
    proc = subprocess.run(
        [sys.executable, "-u", str(script)],
        input="",
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        env=env,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"no protocol output; stderr={proc.stderr[-500:]}"
    import json

    first = json.loads(lines[0])
    assert "fatal" in first and first["fatal"]


def test_list_tts_backends_available_and_reason(tmp_path, monkeypatch):
    import aizuchi.tts as tts_mod
    from aizuchi.tts import list_tts_backends

    monkeypatch.setenv("SPEECH_CPP_BIN", str(tmp_path / "speech.exe"))
    monkeypatch.setenv("IRODORI_CPU_BIN", str(tmp_path / "irodori-cpu.exe"))
    monkeypatch.delenv("IRODORI_CPU_CMD", raising=False)
    monkeypatch.setenv("CHIBI_TTS_PYTHON", str(tmp_path / "py.exe"))
    monkeypatch.setenv("CHIBI_TTS_MODEL_DIR", str(tmp_path / "model"))
    monkeypatch.setenv("CHIBI_TTS_YOMI_DIR", str(tmp_path / "yomi"))

    items = {b["id"]: b for b in list_tts_backends()}
    assert set(items) == {"irodori-v5", "irodori-cpu", "chibi-tts", "stub"}
    assert items["stub"]["available"] is True
    assert items["irodori-v5"]["available"] is False
    assert "speech" in items["irodori-v5"]["reason"]
    assert items["irodori-cpu"]["available"] is False
    assert "irodori-cpu" in items["irodori-cpu"]["reason"]
    assert items["chibi-tts"]["available"] is False
    assert "python" in items["chibi-tts"]["reason"]

    (tmp_path / "speech.exe").write_text("x")
    (tmp_path / "irodori-cpu.exe").write_text("x")
    (tmp_path / "py.exe").write_text("x")
    (tmp_path / "model").mkdir()
    (tmp_path / "yomi").mkdir()
    items2 = {b["id"]: b for b in list_tts_backends()}
    for bid in ("irodori-v5", "irodori-cpu", "chibi-tts", "stub"):
        assert items2[bid]["available"] is True, items2[bid]
        assert items2[bid]["reason"] == ""
        assert isinstance(items2[bid]["detail"], dict)
    assert isinstance(items2["irodori-v5"]["label"], str) and items2["irodori-v5"]["label"]

    monkeypatch.setenv("IRODORI_CPU_CMD", "wsl irodori-cpu worker {model}")
    items3 = {b["id"]: b for b in list_tts_backends()}
    assert items3["irodori-cpu"]["available"] is True


def test_chibi_tts_synth_consumes_ready_line_without_warmup(tmp_path, monkeypatch):
    from aizuchi.tts import ChibiTts

    script = _write_chibi_worker(tmp_path, "ok")
    monkeypatch.setenv("TTS_TIMEOUT_SEC", "5")
    tts = ChibiTts(python=sys.executable, script=script)
    try:
        assert tts._ready is False
        out = tts.synth("こんにちは")
        assert out.exists()
        assert tts._ready is True
    finally:
        tts.close()


def test_irodori_cpu_template_preserves_quoted_windows_path(monkeypatch):
    import aizuchi.tts as tts_mod

    cmd = tts_mod._irodori_cpu_template_argv(
        r'"C:\Program Files\irodori\irodori-cpu.exe" worker {model}',
        {"model": "m1"},
    )
    assert cmd == [r"C:\Program Files\irodori\irodori-cpu.exe", "worker", "m1"]


def test_list_tts_backends_cpu_template_with_binary_placeholder(tmp_path, monkeypatch):
    from aizuchi.tts import list_tts_backends

    monkeypatch.setenv("IRODORI_CPU_CMD", "{binary} worker {model}")
    monkeypatch.setenv("IRODORI_CPU_BIN", str(tmp_path / "missing.exe"))
    monkeypatch.setattr("aizuchi.tts.shutil.which", lambda name: None)
    cpu = next(x for x in list_tts_backends() if x["id"] == "irodori-cpu")
    assert cpu["available"] is False
    exe = tmp_path / "irodori-cpu.exe"
    exe.write_bytes(b"x")
    monkeypatch.setenv("IRODORI_CPU_BIN", str(exe))
    cpu2 = next(x for x in list_tts_backends() if x["id"] == "irodori-cpu")
    assert cpu2["available"] is True
