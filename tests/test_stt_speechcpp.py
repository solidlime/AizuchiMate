from types import SimpleNamespace
import sys
import threading
import time

import numpy as np
import pytest

import server
from aizuchi import stt

FAKE_WORKER = r'''
import base64, json, sys, time
from pathlib import Path
mode, state, logp = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
logp.parent.mkdir(parents=True, exist_ok=True)
def log(obj):
    with logp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
log({"event": "start"})
if mode == "slow_ready":
    time.sleep(1.0)
if mode == "fatal":
    print(json.dumps({"type": "fatal", "error": {"code": "model_file", "message": "no model"}}), flush=True)
    sys.exit(1)
print(json.dumps({"type": "ready", "protocol": 4, "model": {"task": "recognition"}}), flush=True)
if mode == "blockwrite":
    time.sleep(30)
    sys.exit(0)
audio = {}
first = not state.exists()
if first:
    state.write_text("1")
for line in sys.stdin:
    req = json.loads(line)
    t = req.get("type")
    rid = req.get("id")
    if t == "chunk":
        audio[rid] = base64.b64decode(req.get("pcm", ""))
        log({"event": "chunk", "id": rid, "seq": req.get("seq"), "bytes": len(audio[rid])})
        continue
    if t != "transcribe":
        continue
    log({"event": "transcribe", "id": rid, "sample_rate": req.get("sample_rate")})
    if mode == "crash_once" and first:
        sys.exit(1)
    if mode == "badline":
        print("not json at all", flush=True)
        continue
    if mode == "error":
        print(json.dumps({"type": "error", "id": rid, "error": {"code": "boom", "message": "boom"}}), flush=True)
        continue
    if mode == "cancel":
        print(json.dumps({"type": "cancelled", "id": rid}), flush=True)
        continue
    if mode == "fatal_mid":
        print(json.dumps({"type": "fatal", "error": {"code": "boom", "message": "mid fatal"}}), flush=True)
        continue
    if mode == "stop":
        print(json.dumps({"type": "end", "id": rid, "text": "partial", "stop": "length"}), flush=True)
        continue
    if mode == "timeout":
        time.sleep(5)
        continue
    if mode == "hang":
        time.sleep(30)
        continue
    if mode == "sleep":
        time.sleep(0.15)
    if mode == "stale":
        print(json.dumps({"type": "end", "id": "stale-" + str(rid), "text": "stale", "stop": "complete"}), flush=True)
    if mode == "empty":
        print(json.dumps({"type": "end", "id": rid, "text": "", "stop": "complete"}), flush=True)
        log({"event": "end", "id": rid})
        continue
    if mode == "echo":
        text = "n=%d" % (len(audio.get(rid, b"")) // 2)
    elif mode == "halluc":
        text = "チャンネル登録よろしくお願いします"
    else:
        text = "こんにちは"
    print(json.dumps({"type": "progress", "id": rid, "done": 0.5}), flush=True)
    print(json.dumps({"type": "end", "id": rid, "text": text, "stop": "complete"}), flush=True)
    log({"event": "end", "id": rid})
'''


def _make_worker(tmp_path, mode):
    script = tmp_path / "fake_asr.py"
    if not script.exists():
        script.write_text(FAKE_WORKER, encoding="utf-8")
    state = tmp_path / f"{mode}.state"
    log = tmp_path / f"{mode}.log"
    cmd = [sys.executable, "-u", str(script), mode, str(state), str(log)]
    return cmd, log


def _read_log(path):
    import json

    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _starts(log):
    return sum(1 for e in _read_log(log) if e["event"] == "start")


def _wait_for(predicate, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture(autouse=True)
def fresh_worker(monkeypatch):
    monkeypatch.delenv("STT_BACKEND", raising=False)
    monkeypatch.delenv("STT_MODEL", raising=False)
    monkeypatch.delenv("STT_DEVICE", raising=False)
    monkeypatch.delenv("SPEECH_ASR_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("SPEECH_STT_STARTUP_FAIL_THRESHOLD", raising=False)
    monkeypatch.delenv("SPEECH_STT_STARTUP_COOLDOWN_SEC", raising=False)
    monkeypatch.setattr(stt, "_speech_stt_fail_count", 0)
    monkeypatch.setattr(stt, "_speech_stt_open_until", 0.0)
    yield
    stt.close_stt()


def _use_cmd(monkeypatch, cmd):
    monkeypatch.setattr(stt, "_speechcpp_cmd", lambda: list(cmd))


def test_default_model_and_backend_constant():
    assert stt.SPEECH_ASR_DEFAULT_MODEL == "haas-ja-v1.5:q8_0"
    assert stt.DEFAULT_STT_BACKEND == "speechcpp"


def test_cmd_default_and_overrides(monkeypatch):
    monkeypatch.delenv("STT_MODEL", raising=False)
    monkeypatch.delenv("STT_DEVICE", raising=False)
    monkeypatch.delenv("SPEECH_CPP_BIN", raising=False)
    cmd = stt._speechcpp_cmd()
    assert cmd[1:4] == ["worker", "haas-ja-v1.5:q8_0", "--threads"]
    assert cmd[4] == "2"
    assert "--device" not in cmd
    monkeypatch.setenv("STT_MODEL", "custom:q8_0")
    monkeypatch.setenv("STT_DEVICE", "cpu")
    monkeypatch.setenv("STT_THREADS", "4")
    cmd = stt._speechcpp_cmd()
    assert cmd[1:4] == ["worker", "custom:q8_0", "--device"]
    assert cmd[4:8] == ["cpu", "--threads", "4", "--no-warmup"]
    monkeypatch.setenv("STT_THREADS", "0")
    assert "--threads" not in stt._speechcpp_cmd()


def test_worker_protocol_roundtrip_and_reuse(tmp_path, monkeypatch):
    cmd, log = _make_worker(tmp_path, "echo")
    _use_cmd(monkeypatch, cmd)
    out = stt.transcribe(np.full(200, 0.5, dtype=np.float32))
    assert out == "n=200"
    assert out.dropped_reason is None
    out2 = stt.transcribe(np.full(40, -0.5, dtype=np.float32))
    assert out2 == "n=40"
    events = _read_log(log)
    assert [e["event"] for e in events] == [
        "start", "chunk", "transcribe", "end", "chunk", "transcribe", "end",
    ]
    assert events[1]["seq"] == 0 and events[1]["bytes"] == 400
    assert events[2]["sample_rate"] == 16000
    assert sum(1 for e in events if e["event"] == "start") == 1


def test_worker_hallucination_dropped(tmp_path, monkeypatch):
    cmd, _ = _make_worker(tmp_path, "halluc")
    _use_cmd(monkeypatch, cmd)
    out = stt.transcribe(np.zeros(160, dtype=np.float32))
    assert out == ""
    assert out.dropped_reason == "hallucination"
    assert out.dropped_text == "チャンネル登録よろしくお願いします"


def test_worker_error_response_raises_without_restart(tmp_path):
    cmd, log = _make_worker(tmp_path, "error")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    try:
        with pytest.raises(RuntimeError, match="STT worker error: boom"):
            worker.transcribe(np.zeros(16, dtype=np.float32))
    finally:
        worker.close()
    assert _starts(log) == 1


def test_worker_timeout_shares_budget_and_raises(tmp_path, monkeypatch):
    cmd, log = _make_worker(tmp_path, "timeout")
    monkeypatch.setenv("SPEECH_ASR_TIMEOUT_SEC", "0.35")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    t0 = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="timeout"):
            worker.transcribe(np.zeros(16, dtype=np.float32))
    finally:
        worker.close()
    assert time.monotonic() - t0 < 2.0
    assert _starts(log) == 1


def test_worker_crash_restarts_once_and_succeeds(tmp_path, monkeypatch):
    cmd, log = _make_worker(tmp_path, "crash_once")
    _use_cmd(monkeypatch, cmd)
    out = stt.transcribe(np.zeros(16, dtype=np.float32))
    assert out == "こんにちは"
    assert _starts(log) == 2


def test_worker_non_json_stdout_is_protocol_error(tmp_path):
    cmd, log = _make_worker(tmp_path, "badline")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    try:
        with pytest.raises(RuntimeError, match="protocol error"):
            worker.transcribe(np.zeros(16, dtype=np.float32))
    finally:
        worker.close()
    assert _starts(log) == 2


def test_worker_fatal_start_raises(tmp_path):
    cmd, log = _make_worker(tmp_path, "fatal")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    try:
        with pytest.raises(RuntimeError, match="no model"):
            worker.transcribe(np.zeros(16, dtype=np.float32))
    finally:
        worker.close()
    assert _starts(log) == 2


def test_worker_end_stop_non_complete_raises_immediately(tmp_path):
    cmd, log = _make_worker(tmp_path, "stop")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    try:
        with pytest.raises(RuntimeError, match="STT worker stopped: length"):
            worker.transcribe(np.zeros(16, dtype=np.float32))
    finally:
        worker.close()
    assert _starts(log) == 1


def test_worker_cancelled_restarts_once_then_raises(tmp_path):
    cmd, log = _make_worker(tmp_path, "cancel")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    try:
        with pytest.raises(RuntimeError, match="cancelled"):
            worker.transcribe(np.zeros(16, dtype=np.float32))
    finally:
        worker.close()
    assert _starts(log) == 2


def test_worker_fatal_without_id_is_retryable(tmp_path):
    cmd, log = _make_worker(tmp_path, "fatal_mid")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    try:
        with pytest.raises(RuntimeError, match="mid fatal"):
            worker.transcribe(np.zeros(16, dtype=np.float32))
    finally:
        worker.close()
    assert _starts(log) == 2


def test_worker_stale_response_ignored(tmp_path):
    cmd, _ = _make_worker(tmp_path, "stale")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    try:
        assert worker.transcribe(np.zeros(16, dtype=np.float32)) == "こんにちは"
    finally:
        worker.close()


def test_worker_empty_text(tmp_path):
    cmd, _ = _make_worker(tmp_path, "empty")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    try:
        assert worker.transcribe(np.zeros(16, dtype=np.float32)) == ""
    finally:
        worker.close()


def test_empty_text_result_has_no_drop_reason(tmp_path, monkeypatch):
    cmd, _ = _make_worker(tmp_path, "empty")
    _use_cmd(monkeypatch, cmd)
    out = stt.transcribe(np.zeros(16, dtype=np.float32))
    assert out == ""
    assert out.dropped_reason is None


def test_worker_write_timeout_kills_and_falls_back(tmp_path, monkeypatch):
    cmd, log = _make_worker(tmp_path, "blockwrite")
    _use_cmd(monkeypatch, cmd)
    monkeypatch.setenv("SPEECH_ASR_TIMEOUT_SEC", "0.8")
    monkeypatch.setattr(stt, "transcribe_faster_whisper", lambda audio: stt.SttResult("fb"))
    t0 = time.monotonic()
    out = stt.transcribe(np.zeros(2_000_000, dtype=np.float32))
    assert out == "fb"
    assert time.monotonic() - t0 < 4.0
    assert _starts(log) == 1
    assert stt._speech_stt_worker is not None
    assert stt._speech_stt_worker.proc is None


def test_worker_concurrent_calls_are_serialized(tmp_path):
    cmd, log = _make_worker(tmp_path, "sleep")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    results: dict[int, str] = {}

    def call(n: int) -> None:
        results[n] = worker.transcribe(np.zeros(n, dtype=np.float32))

    try:
        t1 = threading.Thread(target=call, args=(100,))
        t2 = threading.Thread(target=call, args=(50,))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
    finally:
        worker.close()
    assert results == {100: "こんにちは", 50: "こんにちは"}
    events = [e["event"] for e in _read_log(log)]
    assert events == [
        "start", "chunk", "transcribe", "end", "chunk", "transcribe", "end",
    ]


def test_close_during_transcribe_reaps_worker(tmp_path):
    cmd, log = _make_worker(tmp_path, "hang")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    errors = []

    def call():
        try:
            worker.transcribe(np.zeros(16, dtype=np.float32))
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=call)
    thread.start()
    assert _wait_for(lambda: any(e["event"] == "transcribe" for e in _read_log(log)))
    proc = worker.proc
    assert proc is not None
    t0 = time.monotonic()
    worker.close()
    assert time.monotonic() - t0 < 5.0
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert errors
    assert proc.poll() is not None
    assert worker.proc is None


def test_close_during_slow_start_leaves_no_process(tmp_path):
    cmd, log = _make_worker(tmp_path, "slow_ready")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    errors = []

    def start():
        try:
            worker.start()
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=start)
    thread.start()
    assert _wait_for(lambda: worker.proc is not None and _starts(log) == 1)
    proc = worker.proc
    worker.close()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert errors
    assert proc is not None
    assert proc.poll() is not None
    assert worker.proc is None


def test_close_racing_popen_assignment_reaps_process(tmp_path, monkeypatch):
    cmd, _ = _make_worker(tmp_path, "ok")
    worker = stt._SpeechCppSttWorker(cmd=cmd)
    real_popen = stt.subprocess.Popen
    holder = []

    def popen_then_close(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        holder.append(proc)
        worker._closed = True
        return proc

    monkeypatch.setattr(stt.subprocess, "Popen", popen_then_close)
    with pytest.raises(RuntimeError, match="closed"):
        worker.start()
    assert holder and holder[0].poll() is not None
    assert worker.proc is None


def test_get_worker_replaces_and_closes_old_on_cmd_change(tmp_path, monkeypatch):
    cmd1, _ = _make_worker(tmp_path, "ok")
    cmd2, _ = _make_worker(tmp_path, "echo")
    _use_cmd(monkeypatch, cmd1)
    w1 = stt._get_speechcpp_worker()
    w1.start()
    old_proc = w1.proc
    assert old_proc is not None and old_proc.poll() is None
    _use_cmd(monkeypatch, cmd2)
    w2 = stt._get_speechcpp_worker()
    assert w2 is not w1
    assert stt._speech_stt_worker is w2
    assert w1._closed is True
    assert old_proc.poll() is not None


def test_startup_failure_circuit_breaker_skips_speechcpp(tmp_path, monkeypatch):
    cmd, log = _make_worker(tmp_path, "fatal")
    _use_cmd(monkeypatch, cmd)
    monkeypatch.setenv("SPEECH_STT_STARTUP_FAIL_THRESHOLD", "1")
    monkeypatch.setenv("SPEECH_STT_STARTUP_COOLDOWN_SEC", "60")
    fallback = []
    monkeypatch.setattr(
        stt, "transcribe_faster_whisper", lambda audio: fallback.append(1) or stt.SttResult("fb")
    )
    assert stt.transcribe(np.zeros(16, dtype=np.float32)) == "fb"
    starts = _starts(log)
    assert starts == 2
    assert stt._speech_stt_circuit_open()
    assert stt.transcribe(np.zeros(16, dtype=np.float32)) == "fb"
    assert _starts(log) == starts
    assert len(fallback) == 2


def test_success_resets_startup_failure_circuit(tmp_path, monkeypatch):
    fatal_cmd, _ = _make_worker(tmp_path, "fatal")
    ok_cmd, _ = _make_worker(tmp_path, "ok")
    _use_cmd(monkeypatch, fatal_cmd)
    monkeypatch.setenv("SPEECH_STT_STARTUP_FAIL_THRESHOLD", "2")
    monkeypatch.setenv("SPEECH_STT_STARTUP_COOLDOWN_SEC", "60")
    monkeypatch.setattr(stt, "transcribe_faster_whisper", lambda audio: stt.SttResult("fb"))
    assert stt.transcribe(np.zeros(16, dtype=np.float32)) == "fb"
    assert stt._speech_stt_fail_count == 1
    _use_cmd(monkeypatch, ok_cmd)
    assert stt.transcribe(np.zeros(16, dtype=np.float32)) == "こんにちは"
    assert stt._speech_stt_fail_count == 0
    _use_cmd(monkeypatch, fatal_cmd)
    assert stt.transcribe(np.zeros(16, dtype=np.float32)) == "fb"
    assert stt._speech_stt_fail_count == 1
    assert not stt._speech_stt_circuit_open()


def test_default_backend_falls_back_to_faster_whisper(monkeypatch):
    monkeypatch.delenv("STT_BACKEND", raising=False)

    def boom():
        raise RuntimeError("worker down")

    monkeypatch.setattr(stt, "_get_speechcpp_worker", boom)
    monkeypatch.setattr(stt, "transcribe_faster_whisper", lambda audio: stt.SttResult("fallback"))
    assert stt.transcribe(np.zeros(160, dtype=np.float32)) == "fallback"


def test_speechcpp_does_not_import_faster_whisper(tmp_path, monkeypatch):
    cmd, _ = _make_worker(tmp_path, "ok")
    _use_cmd(monkeypatch, cmd)
    monkeypatch.setenv("STT_BACKEND", "speechcpp")
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    assert stt.transcribe(np.zeros(160, dtype=np.float32)) == "こんにちは"


def test_unknown_backend_raises(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "nope")
    with pytest.raises(ValueError, match="unknown STT_BACKEND"):
        stt.transcribe(np.zeros(160, dtype=np.float32))


def test_faster_whisper_resets_attempts_after_exhaustion(monkeypatch):
    monkeypatch.setattr(stt, "_STT_ATTEMPTS", [("a", "cpu", "int8")])
    monkeypatch.setattr(stt, "_stt_model", None)
    monkeypatch.setattr(stt, "_stt_idx", 0)
    loads = []

    def fail_load():
        loads.append(1)
        raise RuntimeError("no model")

    monkeypatch.setattr(stt, "_load_stt", fail_load)
    with pytest.raises(RuntimeError, match="STT unavailable"):
        stt.transcribe_faster_whisper(np.zeros(16, dtype=np.float32))
    assert stt._stt_idx == 0
    assert stt._stt_model is None
    seg = SimpleNamespace(text="ok", no_speech_prob=0.0, avg_logprob=0.0, compression_ratio=1.0)
    fake_model = SimpleNamespace(transcribe=lambda audio, **kw: ([seg], None))
    monkeypatch.setattr(stt, "_load_stt", lambda: fake_model)
    assert stt.transcribe_faster_whisper(np.zeros(16, dtype=np.float32)) == "ok"
    assert len(loads) == 1


def test_speech_timeout_rounds_non_positive_and_non_finite(monkeypatch):
    for raw, expected in [("0", 30.0), ("-5", 30.0), ("nan", 30.0), ("inf", 30.0), ("2.5", 2.5)]:
        monkeypatch.setenv("SPEECH_ASR_TIMEOUT_SEC", raw)
        assert stt._speech_timeout() == expected


def test_zero_timeout_falls_back_without_assert(monkeypatch):
    worker = stt._SpeechCppSttWorker(cmd=["unused"])
    monkeypatch.setattr(stt, "_speech_timeout", lambda: 0.0)
    with pytest.raises(RuntimeError, match="timeout"):
        worker.transcribe(np.zeros(16, dtype=np.float32))
    assert worker.proc is None
    monkeypatch.setattr(stt, "_get_speechcpp_worker", lambda: worker)
    monkeypatch.setattr(stt, "transcribe_faster_whisper", lambda audio: stt.SttResult("fb"))
    monkeypatch.setenv("STT_BACKEND", "speechcpp")
    assert stt.transcribe(np.zeros(16, dtype=np.float32)) == "fb"


def test_preload_starts_worker_only_for_speechcpp(monkeypatch):
    started = []
    fake = SimpleNamespace(start=lambda: started.append(1))
    monkeypatch.setattr(stt, "_get_speechcpp_worker", lambda: fake)
    monkeypatch.delenv("STT_BACKEND", raising=False)
    stt.preload_stt()
    assert started == [1]
    monkeypatch.setenv("STT_BACKEND", "faster-whisper")
    stt.preload_stt()
    assert started == [1]


def test_preload_skips_when_circuit_open(monkeypatch):
    started = []
    fake = SimpleNamespace(start=lambda: started.append(1))
    monkeypatch.setattr(stt, "_get_speechcpp_worker", lambda: fake)
    monkeypatch.setattr(stt, "_speech_stt_open_until", time.monotonic() + 60)
    stt.preload_stt()
    assert started == []


def test_server_startup_preload_hook(monkeypatch):
    calls = []
    monkeypatch.setattr(server, "preload_stt", lambda: calls.append(1))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("AIZUCHI_STT_PRELOAD", raising=False)
    server._preload_stt()
    assert calls == [1]
    monkeypatch.setenv("AIZUCHI_STT_PRELOAD", "0")
    server._preload_stt()
    assert calls == [1]


def test_server_startup_preload_skipped_under_pytest(monkeypatch):
    calls = []
    monkeypatch.setattr(server, "preload_stt", lambda: calls.append(1))
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/test_x.py::test_y")
    monkeypatch.delenv("AIZUCHI_STT_PRELOAD", raising=False)
    server._preload_stt()
    assert calls == []


def test_server_shutdown_closes_stt_worker(monkeypatch):
    calls = []
    monkeypatch.setattr(server, "close_stt", lambda: calls.append(1))
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    monkeypatch.setattr(server, "_tts", None)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    server._shutdown_workers()
    assert calls == [1]


def test_server_reexports():
    assert server.SttResult is stt.SttResult
    assert server.transcribe is stt.transcribe


def test_transcribe_partial_does_not_start_worker(tmp_path, monkeypatch):
    cmd, log = _make_worker(tmp_path, "echo")
    _use_cmd(monkeypatch, cmd)
    assert stt.transcribe_partial(np.full(200, 0.5, dtype=np.float32)) == ""
    assert _starts(log) == 0
    assert stt.transcribe(np.full(20, 0.1, dtype=np.float32)) == "n=20"
    assert stt.transcribe_partial(np.full(64, 0.5, dtype=np.float32)) == "n=64"
    assert _starts(log) == 1


def test_transcribe_partial_busy_lock_returns_empty_without_restart(tmp_path, monkeypatch):
    cmd, log = _make_worker(tmp_path, "echo")
    _use_cmd(monkeypatch, cmd)
    assert stt.transcribe(np.full(20, 0.1, dtype=np.float32)) == "n=20"
    worker = stt._speech_stt_worker
    assert worker is not None
    assert worker._lock.acquire(blocking=False)
    try:
        assert stt.transcribe_partial(np.full(64, 0.5, dtype=np.float32)) == ""
    finally:
        worker._lock.release()
    assert _starts(log) == 1
    assert stt.transcribe_partial(np.full(32, 0.5, dtype=np.float32)) == "n=32"


def test_transcribe_partial_timeout_has_no_side_effects(tmp_path, monkeypatch):
    cmd, log = _make_worker(tmp_path, "timeout")
    _use_cmd(monkeypatch, cmd)
    stt.preload_stt()
    assert _wait_for(lambda: _starts(log) == 1)
    t0 = time.monotonic()
    assert stt.transcribe_partial(np.full(64, 0.5, dtype=np.float32), timeout_sec=0.05) == ""
    assert time.monotonic() - t0 < 2.0
    assert _starts(log) == 1
    assert stt._speech_stt_fail_count == 0
    assert stt._speech_stt_open_until == 0.0
    assert stt._speech_stt_worker is not None and stt._speech_stt_worker.proc is not None


def test_transcribe_partial_disabled_for_faster_whisper_and_open_circuit(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "faster-whisper")
    assert stt.transcribe_partial(np.zeros(320, dtype=np.float32)) == ""
    monkeypatch.setenv("STT_BACKEND", "speechcpp")
    monkeypatch.setattr(stt, "_speech_stt_open_until", time.monotonic() + 60.0)
    assert stt.transcribe_partial(np.zeros(320, dtype=np.float32)) == ""
