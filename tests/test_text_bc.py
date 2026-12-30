import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from aizuchi import text_bc


def _model_files_present():
    d = text_bc.DEFAULT_MODEL_DIR
    return all((d / name).is_file() for name in ("aizuchi.int8.onnx", "tokenizer.json", "labels.json"))


def test_normalize_text_nfkc_and_strip_punct():
    assert text_bc.normalize_text("ＡＢＣ　１２３、。！？") == "ABC123"
    assert text_bc.normalize_text("「そう」・(ね)… ") == "そうね"
    assert text_bc.normalize_text("") == ""


def test_text_bc_clip_covers_all_labels():
    d = text_bc.DEFAULT_MODEL_DIR
    labels_path = d / "labels.json"
    if labels_path.is_file():
        classes = json.loads(labels_path.read_text(encoding="utf-8"))["classes"]
    else:
        classes = ["none", "flow", "ack", "work", "think", "check", "understand", "agree", "empathy", "cheer", "surprise", "correct", "hold"]
    assert set(text_bc.TEXT_BC_CLIP) == set(classes)
    expected = {
        "none": None, "flow": "C1", "ack": "C4", "work": "C11", "think": "C7",
        "check": "C16", "understand": "C9", "agree": "C12", "empathy": "C10",
        "cheer": "C13", "surprise": "C14", "correct": "C15", "hold": "C1",
    }
    assert text_bc.TEXT_BC_CLIP == expected
    valid = {f"C{i}" for i in range(1, 17)}
    for cls, clip in text_bc.TEXT_BC_CLIP.items():
        if cls == "none":
            assert clip is None
        else:
            assert clip in valid


def _result(cls="empathy", prob=0.9, complete: float | None = 0.8):
    return {"class": cls, "prob": prob, "complete": complete, "scores": {cls: prob}}


def test_resolve_text_bc_branches():
    r = text_bc.resolve_text_bc("C7", None)
    assert r["code"] is None and r["source"] == "acoustic_suppress"
    r = text_bc.resolve_text_bc("C1", None)
    assert r["code"] == "C1" and r["source"] == "acoustic"

    r = text_bc.resolve_text_bc("C7", _result("none", 0.9))
    assert r["code"] is None and r["source"] == "text_suppress"

    r = text_bc.resolve_text_bc("C7", _result("empathy", 0.9))
    assert r["code"] == "C10" and r["source"] == "text"
    assert r["class"] == "empathy" and r["prob"] == pytest.approx(0.9)

    r = text_bc.resolve_text_bc("C7", _result("empathy", 0.29))
    assert r["code"] == "C1" and r["source"] == "lowconf"
    assert r["class"] == "empathy" and r["prob"] == pytest.approx(0.29)

    r = text_bc.resolve_text_bc("C7", _result("none", 0.29))
    assert r["code"] == "C1" and r["source"] == "lowconf"


def test_resolve_text_bc_default_min_conf_0_30(monkeypatch):
    monkeypatch.delenv("BC_TEXT_MIN_CONF", raising=False)
    r = text_bc.resolve_text_bc("C7", _result("empathy", 0.29, complete=0.5))
    assert r["code"] == "C1" and r["source"] == "lowconf"
    r = text_bc.resolve_text_bc("C7", _result("empathy", 0.30, complete=0.5))
    assert r["code"] == "C10" and r["source"] == "text"


def test_resolve_text_bc_complete_suppresses(monkeypatch):
    monkeypatch.delenv("BC_TEXT_MIN_CONF", raising=False)
    monkeypatch.delenv("BC_TEXT_COMPLETE_MAX", raising=False)
    r = text_bc.resolve_text_bc("C7", _result("empathy", 0.9, complete=0.95))
    assert r["code"] is None and r["source"] == "text_complete"
    assert r["class"] == "empathy" and r["prob"] == pytest.approx(0.9)
    assert r["complete"] == pytest.approx(0.95)

    r = text_bc.resolve_text_bc("C7", _result("empathy", 0.29, complete=0.96))
    assert r["code"] is None and r["source"] == "text_complete"

    r = text_bc.resolve_text_bc("C7", _result("empathy", 0.9, complete=0.92))
    assert r["code"] == "C10" and r["source"] == "text"

    r = text_bc.resolve_text_bc("C7", _result("empathy", 0.9, complete=0.94))
    assert r["code"] == "C10" and r["source"] == "text"

    r = text_bc.resolve_text_bc("C7", _result("empathy", 0.9, complete=None))
    assert r["code"] == "C10" and r["source"] == "text"


def test_resolve_text_bc_complete_max_env(monkeypatch):
    monkeypatch.setenv("BC_TEXT_MIN_CONF", "0.5")
    monkeypatch.setenv("BC_TEXT_COMPLETE_MAX", "0.95")
    r = text_bc.resolve_text_bc("C7", _result("empathy", 0.9, complete=0.94))
    assert r["code"] == "C10" and r["source"] == "text"
    r = text_bc.resolve_text_bc("C7", _result("empathy", 0.9, complete=0.95))
    assert r["code"] is None and r["source"] == "text_complete"


def test_resolve_text_bc_min_conf_env(monkeypatch):
    monkeypatch.setenv("BC_TEXT_MIN_CONF", "0.95")
    r = text_bc.resolve_text_bc("C7", _result("empathy", 0.9))
    assert r["code"] == "C1" and r["source"] == "lowconf"
    r = text_bc.resolve_text_bc("C1", _result("empathy", 0.96))
    assert r["code"] == "C10" and r["source"] == "text"


def test_resolve_text_bc_mid_utterance_suppresses_reply_classes(monkeypatch):
    monkeypatch.delenv("BC_TEXT_MID_COMPLETE", raising=False)
    for cls in sorted(text_bc.MID_REPLY_CLASSES):
        r = text_bc.resolve_text_bc("C7", _result(cls, 0.9, complete=0.49))
        assert r["code"] is None and r["source"] == "text_mid_suppress"
        r = text_bc.resolve_text_bc("C7", _result(cls, 0.9, complete=None))
        assert r["code"] is None and r["source"] == "text_mid_suppress"
        r = text_bc.resolve_text_bc("C7", _result(cls, 0.9, complete=0.50))
        assert r["source"] == "text" and r["code"] == text_bc.TEXT_BC_CLIP[cls]
        r = text_bc.resolve_text_bc("C7", _result(cls, 0.9, complete=0.60))
        assert r["source"] == "text" and r["code"] == text_bc.TEXT_BC_CLIP[cls]
        r = text_bc.resolve_text_bc("C7", _result(cls, 0.9, complete=0.95))
        assert r["code"] is None and r["source"] == "text_complete"


def test_resolve_text_bc_mid_utterance_allows_non_reply_classes(monkeypatch):
    monkeypatch.delenv("BC_TEXT_MID_COMPLETE", raising=False)
    for cls in sorted(text_bc.MID_ALLOWED_CLASSES):
        r = text_bc.resolve_text_bc("C7", _result(cls, 0.9, complete=0.2))
        assert r["source"] == "text"
        assert r["code"] == text_bc.TEXT_BC_CLIP[cls]


def test_resolve_text_bc_mid_complete_env(monkeypatch):
    monkeypatch.setenv("BC_TEXT_MID_COMPLETE", "0.7")
    r = text_bc.resolve_text_bc("C7", _result("work", 0.9, complete=0.75))
    assert r["source"] == "text" and r["code"] == "C11"
    r = text_bc.resolve_text_bc("C7", _result("work", 0.9, complete=0.69))
    assert r["source"] == "text_mid_suppress" and r["code"] is None


def test_resolve_text_bc_unknown_class_uses_acoustic_allowlist():
    for code in ('C4', 'C7'):
        r = text_bc.resolve_text_bc(code, _result('mystery', 0.99, 0.8))
        assert r['code'] is None and r['source'] == 'acoustic_suppress'
        assert r['class'] == 'mystery' and r['prob'] == pytest.approx(0.99)
    r = text_bc.resolve_text_bc('C1', _result('mystery', 0.99, 0.8))
    assert r['code'] == 'C1' and r['source'] == 'acoustic'


def test_acoustic_suppression_codes():
    for code in sorted(text_bc.ACOUSTIC_ALLOWED_CODES):
        r = text_bc.resolve_text_bc(code, None)
        assert r["code"] == code and r["source"] == "acoustic"
    for code in ("C4", "C7", "C9", "C10", "C11", "C12", "C13", "C14", "C15", "C16"):
        r = text_bc.resolve_text_bc(code, None)
        assert r["code"] is None and r["source"] == "acoustic_suppress"


def test_usable_partial_text_min_chars(monkeypatch):
    monkeypatch.delenv("BC_TEXT_MIN_CHARS", raising=False)
    assert text_bc.usable_partial_text(None) is None
    assert text_bc.usable_partial_text("うーん") is None
    assert text_bc.usable_partial_text("うーん。") is None
    assert text_bc.usable_partial_text("今日の予定") == "今日の予定"
    assert text_bc.usable_partial_text("あいうえ", min_chars=5) is None
    monkeypatch.setenv("BC_TEXT_MIN_CHARS", "2")
    assert text_bc.usable_partial_text("うーん") == "うーん"


def test_partial_audio_buffer_push_snapshot_clear():
    buf = text_bc.PartialAudioBuffer(max_sec=1.0)
    assert buf.snapshot().size == 0
    buf.push(np.ones(160, dtype=np.float32))
    buf.push(np.full(160, 2.0, dtype=np.float32))
    snap = buf.snapshot()
    assert snap.size == 320
    assert snap.dtype == np.float32
    assert snap[0] == pytest.approx(1.0) and snap[-1] == pytest.approx(2.0)
    buf.clear()
    assert buf.snapshot().size == 0


def test_partial_audio_buffer_trims_oldest_beyond_max():
    buf = text_bc.PartialAudioBuffer(max_sec=0.02)  # 320 samples @16k
    buf.push(np.ones(160, dtype=np.float32))
    buf.push(np.full(160, 2.0, dtype=np.float32))
    buf.push(np.full(160, 3.0, dtype=np.float32))
    snap = buf.snapshot()
    assert snap.size == 320
    # oldest chunk (all ones) dropped, newest two remain
    assert snap[:160].tolist() == pytest.approx([2.0] * 160)
    assert snap[160:].tolist() == pytest.approx([3.0] * 160)
    # partial trim of a single oversized frame
    buf.clear()
    buf.push(np.arange(480, dtype=np.float32))
    snap = buf.snapshot()
    assert snap.size == 320
    assert snap[0] == pytest.approx(160.0)


def test_partial_audio_buffer_revision_tracks_changes():
    buf = text_bc.PartialAudioBuffer(max_sec=1.0)
    r0 = buf.revision
    buf.push(np.ones(160, dtype=np.float32))
    r1 = buf.revision
    assert r1 > r0
    buf.snapshot()
    assert buf.revision == r1
    buf.push(np.ones(0, dtype=np.float32))
    assert buf.revision == r1
    buf.clear()
    assert buf.revision > r1


def test_partial_audio_buffer_env_window(monkeypatch):
    monkeypatch.delenv("BC_TEXT_PARTIAL_WINDOW_SEC", raising=False)
    assert text_bc.PartialAudioBuffer()._max_samples == 3 * 16000
    monkeypatch.setenv("BC_TEXT_PARTIAL_WINDOW_SEC", "0.01")
    buf = text_bc.PartialAudioBuffer()
    buf.push(np.ones(320, dtype=np.float32))
    assert buf.snapshot().size == 160


def _stop_thread(thread, stop):
    stop.set()
    thread.join(timeout=2.0)
    assert not thread.is_alive()


def test_partial_stt_loop_skips_when_not_listening():
    buf = text_bc.PartialAudioBuffer()
    buf.push(np.ones(8000, dtype=np.float32))
    calls = []
    stop = threading.Event()
    t = threading.Thread(
        target=text_bc.partial_stt_loop,
        kwargs=dict(
            buffer=buf,
            stop_event=stop,
            is_listening=lambda: False,
            transcribe_fn=lambda a: calls.append(a) or "テキスト",
            on_text=lambda text, ts, epoch: calls.append(text),
            interval=0.005,
        ),
        daemon=True,
    )
    t.start()
    time.sleep(0.05)
    _stop_thread(t, stop)
    assert calls == []


def test_partial_stt_loop_transcribes_and_reports():
    buf = text_bc.PartialAudioBuffer()
    buf.push(np.ones(8000, dtype=np.float32))
    got = []
    done = threading.Event()

    def on_text(text, ts, epoch):
        got.append((text, ts, epoch))
        done.set()

    stop = threading.Event()
    t = threading.Thread(
        target=text_bc.partial_stt_loop,
        kwargs=dict(
            buffer=buf,
            stop_event=stop,
            is_listening=lambda: True,
            transcribe_fn=lambda a: "今日の予定",
            on_text=on_text,
            interval=0.005,
        ),
        daemon=True,
    )
    t.start()
    assert done.wait(1.0)
    _stop_thread(t, stop)
    assert got and got[0][0] == "今日の予定"
    assert isinstance(got[0][1], float)
    assert got[0][2] == 0


def test_partial_stt_loop_skips_without_new_audio():
    buf = text_bc.PartialAudioBuffer()
    buf.push(np.ones(8000, dtype=np.float32))
    calls = []
    first = threading.Event()
    second = threading.Event()

    def transcribe(audio):
        calls.append(audio.size)
        if len(calls) == 1:
            first.set()
        else:
            second.set()
        return "テキスト"

    stop = threading.Event()
    t = threading.Thread(
        target=text_bc.partial_stt_loop,
        kwargs=dict(
            buffer=buf,
            stop_event=stop,
            is_listening=lambda: True,
            transcribe_fn=transcribe,
            on_text=lambda text, ts, epoch: None,
            interval=0.005,
        ),
        daemon=True,
    )
    t.start()
    assert first.wait(1.0)
    time.sleep(0.05)
    assert len(calls) == 1
    buf.push(np.ones(1600, dtype=np.float32))
    assert second.wait(1.0)
    _stop_thread(t, stop)
    assert len(calls) == 2


def test_partial_stt_loop_short_buffer_and_empty_text_ignored():
    buf = text_bc.PartialAudioBuffer()
    buf.push(np.ones(100, dtype=np.float32))
    calls = []
    stop = threading.Event()
    t = threading.Thread(
        target=text_bc.partial_stt_loop,
        kwargs=dict(
            buffer=buf,
            stop_event=stop,
            is_listening=lambda: True,
            transcribe_fn=lambda a: calls.append(a) or "x",
            on_text=lambda text, ts, epoch: calls.append(text),
            interval=0.005,
        ),
        daemon=True,
    )
    t.start()
    time.sleep(0.05)
    _stop_thread(t, stop)
    assert calls == []

    buf2 = text_bc.PartialAudioBuffer()
    buf2.push(np.ones(8000, dtype=np.float32))
    got = []
    stop2 = threading.Event()
    t2 = threading.Thread(
        target=text_bc.partial_stt_loop,
        kwargs=dict(
            buffer=buf2,
            stop_event=stop2,
            is_listening=lambda: True,
            transcribe_fn=lambda a: "",
            on_text=lambda text, ts, epoch: got.append(text),
            interval=0.005,
        ),
        daemon=True,
    )
    t2.start()
    time.sleep(0.05)
    _stop_thread(t2, stop2)
    assert got == []


def test_partial_stt_loop_survives_exceptions():
    buf = text_bc.PartialAudioBuffer()
    buf.push(np.ones(8000, dtype=np.float32))
    attempts = []

    def boom(audio):
        attempts.append(1)
        buf.push(np.ones(160, dtype=np.float32))
        raise RuntimeError("stt failed")

    stop = threading.Event()
    t = threading.Thread(
        target=text_bc.partial_stt_loop,
        kwargs=dict(
            buffer=buf,
            stop_event=stop,
            is_listening=lambda: True,
            transcribe_fn=boom,
            on_text=lambda text, ts, epoch: None,
            interval=0.005,
        ),
        daemon=True,
    )
    t.start()
    time.sleep(0.06)
    assert t.is_alive()
    assert len(attempts) >= 2
    _stop_thread(t, stop)


def test_get_text_bc_model_none_when_missing(monkeypatch, tmp_path):
    monkeypatch.delenv("BC_TEXT", raising=False)
    monkeypatch.setenv("BC_TEXT_MODEL_DIR", str(tmp_path))
    assert text_bc.get_text_bc_model() is None


def test_get_text_bc_model_none_when_disabled(monkeypatch):
    monkeypatch.setenv("BC_TEXT", "0")
    assert text_bc.get_text_bc_model() is None


@pytest.mark.skipif(not _model_files_present(), reason="modernbert_aizuchi model not present")
def test_text_bc_model_smoke():
    model = text_bc.TextBcModel()
    r1 = model.classify("今日の予定を確認して", prev="明日の会議について話すね")
    r2 = model.classify("今日の予定を確認して", prev="明日の会議について話すね")
    assert r1["class"] in model.classes
    assert 0.0 <= r1["prob"] <= 1.0
    assert 0.0 <= r1["complete"] <= 1.0
    assert set(r1["scores"]) == set(model.classes)
    assert sum(r1["scores"].values()) == pytest.approx(1.0, abs=1e-4)
    assert r1["class"] == r2["class"]
    assert r1["prob"] == pytest.approx(r2["prob"])
    r3 = model.classify("うん、そうだね")
    assert r3["class"] in model.classes


def test_env_float_guarded_invalid_values(monkeypatch):
    cases = [
        ("BC_TEXT_MIN_CONF", "abc", 0.5, 0.0, 1.0),
        ("BC_TEXT_MIN_CONF", "nan", 0.5, 0.0, 1.0),
        ("BC_TEXT_MIN_CONF", "inf", 0.5, 0.0, 1.0),
        ("BC_TEXT_MIN_CONF", "1.5", 0.5, 0.0, 1.0),
        ("BC_TEXT_MIN_CONF", "-0.1", 0.5, 0.0, 1.0),
        ("BC_TEXT_COMPLETE_MAX", "abc", 0.9, 0.0, 1.0),
        ("BC_TEXT_COMPLETE_MAX", "nan", 0.9, 0.0, 1.0),
        ("BC_TEXT_COMPLETE_MAX", "inf", 0.9, 0.0, 1.0),
        ("BC_TEXT_COMPLETE_MAX", "1.5", 0.9, 0.0, 1.0),
        ("BC_TEXT_COMPLETE_MAX", "-0.1", 0.9, 0.0, 1.0),
    ]
    for name, raw, default, lo, hi in cases:
        monkeypatch.setenv(name, raw)
        assert text_bc.env_float_guarded(name, default, min_value=lo, max_value=hi) == default
        monkeypatch.delenv(name)
    monkeypatch.setenv("BC_TEXT_PARTIAL_INTERVAL_SEC", "0")
    assert text_bc.env_float_guarded(
        "BC_TEXT_PARTIAL_INTERVAL_SEC", 0.5, min_value=0.0, exclusive_min=True
    ) == 0.5
    monkeypatch.setenv("BC_TEXT_PARTIAL_INTERVAL_SEC", "nan")
    assert text_bc.env_float_guarded(
        "BC_TEXT_PARTIAL_INTERVAL_SEC", 0.5, min_value=0.0, exclusive_min=True
    ) == 0.5
    monkeypatch.setenv("BC_TEXT_PARTIAL_WINDOW_SEC", "-1")
    assert text_bc.env_float_guarded(
        "BC_TEXT_PARTIAL_WINDOW_SEC", 3.0, min_value=0.0, exclusive_min=True
    ) == 3.0
    monkeypatch.setenv("BC_TEXT_MAX_AGE_SEC", "-0.5")
    assert text_bc.env_float_guarded("BC_TEXT_MAX_AGE_SEC", 2.5, min_value=0.0) == 2.5
    monkeypatch.setenv("BC_TEXT_MAX_AGE_SEC", "inf")
    assert text_bc.env_float_guarded("BC_TEXT_MAX_AGE_SEC", 2.5, min_value=0.0) == 2.5


def test_resolve_text_bc_survives_bad_env(monkeypatch):
    for raw in ("abc", "nan", "inf", "-1", "2"):
        monkeypatch.setenv("BC_TEXT_MIN_CONF", raw)
        r = text_bc.resolve_text_bc("C7", _result("empathy", 0.9))
        assert r["code"] == "C10" and r["source"] == "text"
        r = text_bc.resolve_text_bc("C7", _result("empathy", 0.29))
        assert r["code"] == "C1" and r["source"] == "lowconf"
        assert text_bc.resolve_text_bc("C7", None)["code"] is None
        assert text_bc.resolve_text_bc("C1", None)["code"] == "C1"


def test_partial_buffer_survives_bad_window_env(monkeypatch):
    for raw in ("abc", "nan", "inf", "0", "-3"):
        monkeypatch.setenv("BC_TEXT_PARTIAL_WINDOW_SEC", raw)
        buf = text_bc.PartialAudioBuffer()
        assert buf._max_samples == 3 * 16000


def test_partial_stt_loop_bad_interval_env_defaults_without_busy_loop(monkeypatch):
    monkeypatch.setenv("BC_TEXT_PARTIAL_INTERVAL_SEC", "nan")
    buf = text_bc.PartialAudioBuffer()
    buf.push(np.ones(8000, dtype=np.float32))
    calls = []
    stop = threading.Event()
    t = threading.Thread(
        target=text_bc.partial_stt_loop,
        args=(
            buf, stop, lambda: True, lambda a: calls.append(a) or "x",
            lambda text, ts, epoch: calls.append(text),
        ),
        daemon=True,
    )
    t.start()
    time.sleep(0.05)
    assert calls == []
    stop.set()
    t.join(1.0)
    assert not t.is_alive()
    assert calls == []


def test_partial_stt_loop_stops_on_stop_event():
    buf = text_bc.PartialAudioBuffer()
    stop = threading.Event()
    stop.set()
    called = []
    text_bc.partial_stt_loop(
        buf, stop, lambda: called.append(1) or True, lambda a: "x",
        lambda text, ts, epoch: called.append(text), interval=0.001,
    )
    assert called == []


def test_partial_stt_loop_epoch_passed_and_stop_skips_callback():
    buf = text_bc.PartialAudioBuffer()
    buf.push(np.ones(8000, dtype=np.float32))
    stop = threading.Event()
    got = []

    def transcribe(audio):
        stop.set()
        return "古い結果"

    text_bc.partial_stt_loop(
        buf, stop, lambda: True, transcribe,
        lambda text, ts, epoch: got.append((text, epoch)),
        interval=0.001, get_epoch=lambda: 7,
    )
    assert got == []


@pytest.mark.skipif(not _model_files_present(), reason="modernbert_aizuchi model not present")
def test_text_bc_model_long_input_truncated():
    model = text_bc.TextBcModel()
    long_prev = "前の発話です。" * 200
    long_text = "今の文字起こしです。" * 200
    r = model.classify(long_text, prev=long_prev)
    assert r["class"] in model.classes
    enc = model._tokenizer.encode(
        text_bc.normalize_text(long_prev), text_bc.normalize_text(long_text)
    )
    assert len(enc.ids) <= model.max_len
    enc2 = model._tokenizer.encode(text_bc.normalize_text(long_text))
    assert len(enc2.ids) <= model.max_len


def test_partial_thread_enabled_gating(monkeypatch):
    import server

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("BC_TEXT", raising=False)
    monkeypatch.delenv("STT_BACKEND", raising=False)
    monkeypatch.setattr(server, "model_files_present", lambda *a, **k: True)
    assert server.Session._partial_thread_enabled(None) is True
    monkeypatch.setenv("BC_TEXT", "0")
    assert server.Session._partial_thread_enabled(None) is False
    monkeypatch.setenv("BC_TEXT", "1")
    monkeypatch.setenv("STT_BACKEND", "faster-whisper")
    assert server.Session._partial_thread_enabled(None) is False
    monkeypatch.setenv("STT_BACKEND", "speechcpp")
    monkeypatch.setattr(server, "model_files_present", lambda *a, **k: False)
    assert server.Session._partial_thread_enabled(None) is False
    monkeypatch.setattr(server, "model_files_present", lambda *a, **k: True)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/test_text_bc.py::x (call)")
    assert server.Session._partial_thread_enabled(None) is False
