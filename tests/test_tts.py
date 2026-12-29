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
