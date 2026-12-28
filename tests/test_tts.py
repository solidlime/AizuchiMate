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
    tts._reader(proc, old_q)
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
