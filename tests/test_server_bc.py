import asyncio
import json
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import server
from aizuchi.audio import float32_to_pcm16

BC_INFO = {
    "should_backchannel": True,
    "predicted_code": "C1",
    "short_name_ja": "うん",
    "pragmatic_role_ja": "了解",
    "p_bc": 0.8,
}


class FakeBcEngine:
    def __init__(self):
        self.feeds = []
        self._infos = []
        self.infos_by_feed = {}
        self.every: int | None = None
        self._count = 0
        self.resets = 0
        self.closed = False

    def reset(self):
        self.resets += 1
        self.feeds.clear()
        self._infos.clear()
        self._count = 0

    def feed(self, samples):
        self._count += 1
        self.feeds.append(np.asarray(samples, dtype=np.float32).copy())
        if self.every and self._count % self.every == 0:
            self._infos.append(dict(BC_INFO))
        for info in self.infos_by_feed.get(self._count, []):
            self._infos.append(dict(info))

    def poll(self):
        out = list(self._infos)
        self._infos.clear()
        return out

    def close(self):
        self.closed = True


def _setup(monkeypatch, tmp_path, engine=None):
    engine = engine or FakeBcEngine()
    monkeypatch.setattr(server, "create_bc_engine", lambda: engine)
    monkeypatch.setattr(server, "CLIPS_DIR", tmp_path)
    for i in range(1, 17):
        (tmp_path / f"C{i}.wav").write_bytes(b"RIFFxxxx")
    monkeypatch.setenv("AIZUCHI_NOUS_JSON", str(tmp_path / "no-nous.json"))
    monkeypatch.setattr(server, "SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(server, "transcribe", lambda audio: "こんにちは")
    monkeypatch.setattr(server, "generate_reply", lambda history, text: "やあ。")
    say_wav = tmp_path / "say.wav"
    say_wav.write_bytes(b"RIFFxxxx")
    monkeypatch.setattr(server, "synthesize_speech", lambda text: say_wav)
    monkeypatch.setenv("VAD_SILENCE_SEC", "5")
    monkeypatch.setenv("BC_MIN_SPEECH_SEC", "0")
    return engine


def _start(ws):
    ws.send_json({"type": "start"})
    assert ws.receive_json() == {"type": "state", "value": "listening"}


def _drain_until_idle(ws, timeout=0):
    msgs = []
    ws.send_json({"type": "stop"})
    while True:
        msg = ws.receive_json()
        msgs.append(msg)
        if msg.get("type") == "state" and msg.get("value") == "idle":
            return msgs


def _loud():
    return float32_to_pcm16(np.full(640, 0.2, dtype=np.float32))


def _zero():
    return float32_to_pcm16(np.zeros(640, dtype=np.float32))


def _reach_speaking(ws):
    _start(ws)
    for _ in range(3):
        ws.send_bytes(_loud())
    for _ in range(3):
        ws.send_bytes(_zero())
    while True:
        msg = ws.receive_json()
        if msg.get("type") == "say":
            return msg


def test_bc_emits_while_listening_and_user_speaking(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.every = 1
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    bcs = [m for m in msgs if m.get("type") == "bc"]
    assert len(bcs) == 1
    assert bcs[0]["code"] == "C1"
    assert bcs[0]["clip"] == "/clips/C1.wav"


def test_bc_min_speech_sec_suppresses_early_emit(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("BC_MIN_SPEECH_SEC", "1.0")
    engine.every = 1
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        time.sleep(0.2)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]


def test_bc_min_speech_sec_allows_after_threshold(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("BC_MIN_SPEECH_SEC", "1.0")
    engine.every = 1
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        time.sleep(1.1)
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    bcs = [m for m in msgs if m.get("type") == "bc"]
    assert len(bcs) == 1 and bcs[0]["code"] == "C1"


def test_bc_cooldown_suppresses_second_within_1_2s(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.every = 1
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        first = ws.receive_json()
        assert first["type"] == "bc"
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]


def test_bc_gate_uses_audio_timeline_when_analysis_is_delayed(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {2: [dict(BC_INFO)]}
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        orig_feed = engine.feed
        slept = {"done": False}

        def slow_feed(samples):
            if not slept["done"]:
                slept["done"] = True
                time.sleep(0.8)
            orig_feed(samples)

        engine.feed = slow_feed
        ws.send_bytes(_zero())
        ws.send_bytes(_loud())
        time.sleep(1.0)
        msgs = _drain_until_idle(ws)
    assert [m for m in msgs if m.get("type") == "bc"]


def test_partial_buffer_push_only_during_speech(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
        assert sess is not None
        sess._partial_enabled = True
        r0 = sess._partial_buf.revision
        for _ in range(3):
            ws.send_bytes(_zero())
        time.sleep(0.1)
        assert sess._partial_buf.revision == r0
        assert sess._partial_buf.snapshot().size == 0
        ws.send_bytes(_loud())
        ws.send_bytes(_loud())
        time.sleep(0.1)
        assert sess._partial_buf.revision > r0
        _drain_until_idle(ws)


def test_speaking_feeds_zero_and_no_bc(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(float32_to_pcm16(np.zeros(640, dtype=np.float32)))
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "say":
                break
        assert msg["text"] == "やあ。"
        engine.feeds.clear()
        engine.every = 1
        ws.send_bytes(_loud())
        time.sleep(0.2)
        msgs = _drain_until_idle(ws)
    assert engine.feeds and all(not np.any(f) for f in engine.feeds)
    assert not [m for m in msgs if m.get("type") == "bc"]


def test_stop_start_generation_blocks_old_turn_emits(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    entered = threading.Event()
    release = threading.Event()

    def slow_transcribe(audio):
        entered.set()
        release.wait(3.0)
        return "古い発話"

    monkeypatch.setattr(server, "transcribe", slow_transcribe)
    monkeypatch.setattr(server, "generate_reply", lambda history, text: "古い返答")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(float32_to_pcm16(np.zeros(640, dtype=np.float32)))
        while True:
            msg = ws.receive_json()
            if msg == {"type": "state", "value": "thinking"}:
                break
        assert entered.wait(2.0)
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "state", "value": "idle"}
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        release.set()
        time.sleep(0.3)
        msgs = _drain_until_idle(ws)
    bad = [m for m in msgs if m.get("type") in ("user_text", "assistant_text", "say") or (m.get("type") == "state" and m.get("value") == "speaking")]
    assert bad == []


def test_analysis_continues_after_interpret_exception(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO)], 3: [dict(BC_INFO)]}
    orig = server.interpret_to_bc
    calls = {"n": 0}

    def flaky(info):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return orig(info)

    monkeypatch.setattr(server, "interpret_to_bc", flaky)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        for _ in range(3):
            ws.send_bytes(_loud())
            time.sleep(0.05)
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert calls["n"] >= 2
    assert [m for m in msgs if m.get("type") == "bc"]


def test_bad_origin_rejected_before_engine_load(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)

    def boom():
        raise AssertionError("engine must not load")

    monkeypatch.setattr(server, "create_bc_engine", boom)
    client = TestClient(server.app)
    with pytest.raises(Exception):
        with client.websocket_connect("/ws", headers={"origin": "http://evil.example"}) as ws:
            ws.receive_json()


def test_new_connection_shares_session_without_evicting(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws1:
        _start(ws1)
        with client.websocket_connect("/ws") as ws2:
            ws2.send_json({"type": "start"})
            # 旧クライアントは切断されず、マイク所有権の移動だけが通知される
            assert ws1.receive_json() == {"type": "capture_revoked"}
            # 両方接続したまま、共有状態が両方へ配信される
            ws2.send_json({"type": "stop"})
            assert ws1.receive_json() == {"type": "state", "value": "idle"}
            assert ws2.receive_json() == {"type": "state", "value": "idle"}


def test_out_of_range_bc_code_skipped(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    bad = dict(BC_INFO, predicted_code="C17")
    engine.infos_by_feed = {1: [bad]}
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]


def test_new_session_starts_after_old_cleanup(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    events = []

    class OrderEngine(FakeBcEngine):
        def __init__(self, idx):
            super().__init__()
            self.idx = idx

        def close(self):
            events.append(f"close_start_{self.idx}")
            time.sleep(0.1)
            events.append(f"close_end_{self.idx}")

    engines = []

    def make_engine():
        idx = len(engines)
        events.append(f"create_{idx}")
        engine = OrderEngine(idx)
        engines.append(engine)
        return engine

    monkeypatch.setattr(server, "create_bc_engine", make_engine)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws1:
        _start(ws1)
    with client.websocket_connect("/ws") as ws2:
        _start(ws2)
        assert events == ["create_0", "close_start_0", "close_end_0", "create_1"]


def _send_turn(ws):
    for _ in range(3):
        ws.send_bytes(_loud())
    for _ in range(3):
        ws.send_bytes(_zero())


def test_slow_reply_has_no_filler_and_logs_jsonl(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("THINK_FILLER_PROB", "1")

    def slow_reply(history, text):
        time.sleep(0.4)
        return "やあ。"

    monkeypatch.setattr(server, "generate_reply", slow_reply)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _send_turn(ws)
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg.get("type") == "say":
                break
        seen += _drain_until_idle(ws)
    assert not [m for m in seen if m.get("type") == "filler"]

    files = list((tmp_path / "sessions").glob("*.jsonl"))
    assert len(files) == 1
    lines = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]
    types = [r["type"] for r in lines]
    assert "filler" not in types
    ui = types.index("user_text")
    si = types.index("say")
    assert ui < si
    for r in lines:
        for key in ("ts", "t_ms", "session_id", "turn_id", "type"):
            assert key in r
    assert len({r["session_id"] for r in lines}) == 1
    assert files[0].stem == lines[0]["session_id"]
    assert lines[ui]["text"] == "こんにちは"
    assert lines[si]["text"] == "やあ。"
    assert lines[si]["timings"]["total_ms"] >= 0
    assert [r["t_ms"] for r in lines] == sorted(r["t_ms"] for r in lines)
    assert lines[ui]["turn_id"] == 1


def test_session_log_failure_does_not_break_conversation(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    blocked = tmp_path / "blocked"
    blocked.write_text("not a dir", encoding="utf-8")
    monkeypatch.setattr(server, "SESSIONS_DIR", blocked)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _send_turn(ws)
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg.get("type") == "say":
                break
        seen += _drain_until_idle(ws)
    assert [m for m in seen if m.get("type") == "say"][0]["text"] == "やあ。"


def test_bargein_during_speaking_flushes_and_processes_new_turn(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("BARGEIN_DEADTIME_SEC", "0")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _reach_speaking(ws)
        for _ in range(11):
            ws.send_bytes(_loud())
        msgs = []
        flush_idx = listen_idx = None
        while flush_idx is None or listen_idx is None:
            m = ws.receive_json()
            msgs.append(m)
            if m.get("type") == "flush" and flush_idx is None:
                flush_idx = len(msgs) - 1
            elif m == {"type": "state", "value": "listening"} and flush_idx is not None and listen_idx is None:
                listen_idx = len(msgs) - 1
        assert flush_idx < listen_idx
        for _ in range(3):
            ws.send_bytes(_zero())
        while True:
            m = ws.receive_json()
            msgs.append(m)
            if m.get("type") == "user_text":
                break
        assert m["text"] == "こんにちは"
        msgs += _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "error"]


def test_short_noise_during_speaking_does_not_barge_in(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _reach_speaking(ws)
        for _ in range(5):
            ws.send_bytes(_loud())
        ws.send_bytes(_zero())
        time.sleep(0.2)
        msgs = _drain_until_idle(ws)
    assert not [
        m for m in msgs if m.get("type") == "flush" and not m.get("silent")
    ]
    assert not [m for m in msgs if m == {"type": "state", "value": "listening"}]


def test_bargein_during_thinking_does_not_interrupt_old_reply(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    entered = threading.Event()
    release = threading.Event()

    def slow_transcribe(audio):
        entered.set()
        release.wait(3.0)
        return "古い発話"

    monkeypatch.setattr(server, "transcribe", slow_transcribe)
    monkeypatch.setattr(server, "generate_reply", lambda history, text: "古い返答")
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        while True:
            msg = ws.receive_json()
            if msg == {"type": "state", "value": "thinking"}:
                break
        assert entered.wait(2.0)
        for _ in range(11):
            ws.send_bytes(_loud())
        time.sleep(0.2)
        release.set()
        msgs = []
        while True:
            m = ws.receive_json()
            msgs.append(m)
            if m.get("type") == "say":
                break
        msgs += _drain_until_idle(ws)
    assert not [
        m for m in msgs if m.get("type") == "flush" and not m.get("silent")
    ]
    assert not [m for m in msgs if m == {"type": "state", "value": "listening"}]
    assert [m for m in msgs if m.get("type") == "assistant_text" and m.get("text") == "古い返答"]
    assert [m for m in msgs if m.get("type") == "say"]


def test_origin_allowed_localhost_any_port_host_match_and_external(monkeypatch):
    monkeypatch.delenv("AIZUCHI_ALLOWED_ORIGINS", raising=False)
    assert server._origin_allowed(None, "127.0.0.1:8765")
    assert server._origin_allowed("http://localhost:9999", "127.0.0.1:8765")
    assert server._origin_allowed("http://127.0.0.1:8765", "127.0.0.1:8765")
    assert server._origin_allowed("http://[::1]:8765", "127.0.0.1:8765")
    assert server._origin_allowed("http://example.test:9000", "example.test:9000")
    assert not server._origin_allowed("http://evil.example", "127.0.0.1:8765")


def test_origin_allowed_env_override(monkeypatch):
    monkeypatch.setenv("AIZUCHI_ALLOWED_ORIGINS", "http://custom.example:1234, https://other.example")
    assert server._origin_allowed("http://custom.example:1234", "127.0.0.1:8765")
    assert server._origin_allowed("https://other.example", "127.0.0.1:8765")
    assert not server._origin_allowed("http://localhost:8765", "127.0.0.1:8765")
    assert not server._origin_allowed("http://evil.example", "127.0.0.1:8765")


def test_deadtime_after_bargein_blocks_vad_until_expires(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("BARGEIN_DEADTIME_SEC", "0.5")
    calls = []

    def rec(audio):
        calls.append(time.monotonic())
        return "こんにちは"

    monkeypatch.setattr(server, "transcribe", rec)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _reach_speaking(ws)
        for _ in range(11):
            ws.send_bytes(_loud())
        msgs = []
        flush_idx = listen_idx = None
        while flush_idx is None or listen_idx is None:
            m = ws.receive_json()
            msgs.append(m)
            if m.get("type") == "flush" and flush_idx is None:
                flush_idx = len(msgs) - 1
            elif m == {"type": "state", "value": "listening"} and flush_idx is not None and listen_idx is None:
                listen_idx = len(msgs) - 1
        engine.feeds.clear()
        calls.clear()
        # deadtime frames: loud + silence that would complete a turn if VAD ran
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        time.sleep(0.2)
        assert calls == []
        assert engine.feeds
        assert all(not np.any(f) for f in engine.feeds)
        time.sleep(0.4)
        t_send = time.monotonic()
        _send_turn(ws)
        while True:
            m = ws.receive_json()
            msgs.append(m)
            if m.get("type") == "user_text":
                break
        assert len(calls) == 1
        assert calls[0] >= t_send
        msgs += _drain_until_idle(ws)
    assert [m for m in msgs if m.get("type") == "user_text"][0]["text"] == "こんにちは"


def test_playback_start_sets_reference_and_uses_aec_output(monkeypatch, tmp_path):
    import wave

    _setup(monkeypatch, tmp_path)
    wav_path = tmp_path / "C1.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(float32_to_pcm16(np.full(16000, 0.2, dtype=np.float32)))
    refs = []
    processed = []

    class FakeAec:
        ready = True
        suppress_detection = False

        def start_reference(self, samples):
            refs.append(np.asarray(samples, dtype=np.float32).copy())

        def stop_reference(self):
            pass

        def process(self, frame):
            processed.append(frame.size)
            return np.zeros(len(frame), dtype=np.float32)

    monkeypatch.setattr(server, "EchoCanceller", FakeAec)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_json({"type": "playback_start", "url": "/clips/C1.wav", "kind": "bc"})
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        time.sleep(0.2)
        msgs = _drain_until_idle(ws)
    assert len(refs) == 1
    assert refs[0].size == 16000
    assert np.any(refs[0])
    assert processed
    assert not [
        m
        for m in msgs
        if m.get("type") in ("user_text", "stt_dropped")
        or m == {"type": "state", "value": "thinking"}
    ]


def test_turn_loop_emits_stt_dropped_and_user_text_fields(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    dropped = server.SttResult(
        "",
        no_speech_prob=0.9,
        avg_logprob=-0.3,
        dropped_reason="no_speech",
        dropped_text="ご視聴ありがとうございました",
    )
    kept = server.SttResult("こんにちは", no_speech_prob=0.1, avg_logprob=-0.2)
    results = [dropped, kept]
    monkeypatch.setattr(server, "transcribe", lambda audio: results.pop(0))
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _send_turn(ws)
        seen = []
        while True:
            m = ws.receive_json()
            seen.append(m)
            if m.get("type") == "stt_dropped":
                break
        assert m["reason"] == "no_speech"
        assert m["text"] == "ご視聴ありがとうございました"
        assert m["no_speech_prob"] == pytest.approx(0.9)
        assert m["avg_logprob"] == pytest.approx(-0.3)
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        assert not [x for x in seen if x.get("type") == "user_text"]
        _send_turn(ws)
        while True:
            m = ws.receive_json()
            seen.append(m)
            if m.get("type") == "user_text":
                break
        assert m["text"] == "こんにちは"
        assert m["no_speech_prob"] == pytest.approx(0.1)
        assert m["avg_logprob"] == pytest.approx(-0.2)
        _drain_until_idle(ws)


def test_deadtime_uses_frame_timestamp_not_processing_time(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("BARGEIN_DEADTIME_SEC", "0.4")
    calls = []

    def rec(audio):
        calls.append(audio)
        return "こんにちは"

    monkeypatch.setattr(server, "transcribe", rec)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _reach_speaking(ws)
        for _ in range(11):
            ws.send_bytes(_loud())
        msgs = []
        flush_idx = listen_idx = None
        while flush_idx is None or listen_idx is None:
            m = ws.receive_json()
            msgs.append(m)
            if m.get("type") == "flush" and flush_idx is None:
                flush_idx = len(msgs) - 1
            elif m == {"type": "state", "value": "listening"} and flush_idx is not None and listen_idx is None:
                listen_idx = len(msgs) - 1
        calls.clear()
        orig_feed = engine.feed
        slept = {"done": False}

        def slow_feed(samples):
            if not slept["done"]:
                slept["done"] = True
                time.sleep(0.8)
            orig_feed(samples)

        engine.feed = slow_feed
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        time.sleep(1.0)
        assert calls == []
        msgs += _drain_until_idle(ws)
    assert not [
        m
        for m in msgs
        if m == {"type": "state", "value": "thinking"} or m.get("type") in ("user_text", "stt_dropped")
    ]


def test_bc_poll_dropped_during_deadtime(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("BARGEIN_DEADTIME_SEC", "0.5")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _reach_speaking(ws)
        for _ in range(11):
            ws.send_bytes(_loud())
        msgs = []
        flush_idx = listen_idx = None
        while flush_idx is None or listen_idx is None:
            m = ws.receive_json()
            msgs.append(m)
            if m.get("type") == "flush" and flush_idx is None:
                flush_idx = len(msgs) - 1
            elif m == {"type": "state", "value": "listening"} and flush_idx is not None and listen_idx is None:
                listen_idx = len(msgs) - 1
        engine.feeds.clear()
        engine.every = 1
        ws.send_bytes(_loud())
        time.sleep(0.2)
        msgs += _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]


def test_aec_warmup_suppresses_vad(monkeypatch, tmp_path):
    import wave

    _setup(monkeypatch, tmp_path)
    wav_path = tmp_path / "C1.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(float32_to_pcm16(np.full(32000, 0.2, dtype=np.float32)))
    calls = []
    monkeypatch.setattr(server, "transcribe", lambda audio: calls.append(audio) or "こんにちは")
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_json({"type": "playback_start", "url": "/clips/C1.wav", "kind": "say"})
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        time.sleep(0.2)
        assert calls == []
        msgs = _drain_until_idle(ws)
    assert not [
        m
        for m in msgs
        if m == {"type": "state", "value": "thinking"} or m.get("type") in ("user_text", "stt_dropped")
    ]


def test_bc_codes_extended_to_c16_and_clips_exist():
    assert server.VALID_BC_CODES == {f"C{i}" for i in range(1, 17)}
    assert set(server.BC_TEXTS) == server.VALID_BC_CODES
    assert server.CLIP_RE.match("C16.wav") and server.CLIP_RE.match("C9.wav")
    assert not server.CLIP_RE.match("C0.wav") and not server.CLIP_RE.match("C17.wav")
    expected = {
        "C2": "ふうん。", "C4": "ああ。", "C9": "なるほど。", "C10": "そっか。",
        "C11": "任せて。", "C12": "たしかに。", "C13": "おー。",
        "C14": "え、そうなんだ。", "C15": "あ、そうだった。", "C16": "えっと。",
    }
    for code, text in expected.items():
        assert server.BC_TEXTS[code] == text
        assert (server.ROOT / "clips" / f"{code}.wav").is_file()
    assert server.BC_TEXTS["C7"] == "そうだね。"


def test_clip_route_accepts_c9_to_c16(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "CLIPS_DIR", tmp_path)
    for i in range(9, 17):
        (tmp_path / f"C{i}.wav").write_bytes(b"RIFFxxxx")
    client = TestClient(server.app)
    assert client.get("/clips/C16.wav").status_code == 200
    assert client.get("/clips/C17.wav").status_code == 404
    assert client.get("/clips/C0.wav").status_code == 404


def test_bc_cooldown_default_0_7(monkeypatch, tmp_path):
    captured = {}
    orig = server.BcGate

    class SpyGate(orig):
        def __init__(self, *args, **kwargs):
            captured["cooldown_sec"] = kwargs.get("cooldown_sec")
            captured["speech_window_sec"] = kwargs.get("speech_window_sec")
            captured["min_speech_sec"] = kwargs.get("min_speech_sec")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(server, "BcGate", SpyGate)
    monkeypatch.delenv("BC_COOLDOWN_SEC", raising=False)
    monkeypatch.delenv("BC_SPEECH_WINDOW_SEC", raising=False)
    _setup(monkeypatch, tmp_path)
    monkeypatch.delenv("BC_MIN_SPEECH_SEC", raising=False)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _drain_until_idle(ws)
    assert captured["cooldown_sec"] == pytest.approx(0.7)
    assert captured["speech_window_sec"] == pytest.approx(0.8)
    assert captured["min_speech_sec"] == pytest.approx(1.0)


def test_bc_timing_threshold_default_0_25(monkeypatch):
    monkeypatch.delenv("BC_TIMING_THRESHOLD", raising=False)
    captured = {}

    class SpyEngine:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(server, "MaaiBcEngine", SpyEngine)
    server._ORIGINAL_CREATE_BC_ENGINE()
    assert captured["timing_threshold"] == pytest.approx(0.25)


def test_bc_same_code_cooldown_default_2_0(monkeypatch, tmp_path):
    captured = {}
    orig = server.env_float_guarded

    def spy(name, default, *args, **kwargs):
        if name == "BC_SAME_CODE_COOLDOWN_SEC":
            captured["default"] = default
        return orig(name, default, *args, **kwargs)

    monkeypatch.setattr(server, "env_float_guarded", spy)
    monkeypatch.delenv("BC_SAME_CODE_COOLDOWN_SEC", raising=False)
    _setup(monkeypatch, tmp_path)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _drain_until_idle(ws)
    assert captured["default"] == pytest.approx(2.0)


def test_bc_env_nan_values_fall_back_to_defaults(monkeypatch, tmp_path):
    captured = {}
    orig = server.BcGate

    class SpyGate(orig):
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(server, "BcGate", SpyGate)
    monkeypatch.setenv("BC_COOLDOWN_SEC", "nan")
    monkeypatch.setenv("BC_SPEECH_WINDOW_SEC", "nan")
    monkeypatch.setenv("BC_MIN_SPEECH_SEC", "nan")
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("BC_MIN_SPEECH_SEC", "nan")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _drain_until_idle(ws)
    assert captured["cooldown_sec"] == pytest.approx(0.7)
    assert captured["speech_window_sec"] == pytest.approx(0.8)
    assert captured["min_speech_sec"] == pytest.approx(1.0)


def test_bc_pending_ts_cleared_on_state_reset(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("BC_MIN_SPEECH_SEC", "0")
    engine.every = None
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        for _ in range(3):
            ws.send_bytes(_loud())
        time.sleep(0.15)
        ws.send_json({"type": "stop"})
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "state" and msg.get("value") == "idle":
                break
        _start(ws)
        engine.every = 1
        ws.send_bytes(_loud())
        msg = ws.receive_json()
        assert msg.get("type") == "bc"
        assert msg.get("code") == "C1"


def test_server_has_no_subagent_prewarm_at_startup():
    assert not hasattr(server, "_preload_subagent")


def test_bc_texts_sync_with_make_bc_clips():
    import importlib.util

    path = server.ROOT / "scripts" / "make_bc_clips.py"
    spec = importlib.util.spec_from_file_location("make_bc_clips", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.CLIPS == server.BC_TEXTS


def test_bargein_after_bounded_aec_warmup_without_echo(monkeypatch, tmp_path):
    import wave

    engine = _setup(monkeypatch, tmp_path)
    wav_path = tmp_path / "C1.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(float32_to_pcm16(np.full(32000, 0.2, dtype=np.float32)))
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _reach_speaking(ws)
        ws.send_json({"type": "playback_start", "url": "/clips/C1.wav", "kind": "say"})
        for _ in range(server.EchoCanceller.SUPPRESS_MAX_FRAMES):
            ws.send_bytes(_zero())
        for _ in range(11):
            ws.send_bytes(_loud())
        flush = False
        while not flush:
            msg = ws.receive_json()
            if msg.get("type") == "flush":
                flush = True
        _drain_until_idle(ws)
    assert flush



class FakeSignalEngine(FakeBcEngine):
    def __init__(self):
        super().__init__()
        self._signals = []
        self.signal_every: int | None = None
        self._scount = 0
        self.vap = {"p_now": [0.1, 0.2], "p_future": [0.3, 0.4], "vad": [0.5, 0.6]}

    def feed(self, samples):
        super().feed(samples)
        self._scount += 1
        if self.signal_every and self._scount % self.signal_every == 0:
            vap = {k: list(v) for k, v in self.vap.items()}
            self._signals.append(
                {
                    "vap": vap,
                    "nod": {"p_bc": 0.7, "p_nod_short": 0.8, "p_nod_long": 0.9, "p_nod_long_p": 0.0},
                }
            )

    def poll_signals(self):
        out = list(self._signals)
        self._signals.clear()
        return out


def test_signals_event_emitted_and_logged(monkeypatch, tmp_path):
    engine = FakeSignalEngine()
    engine.signal_every = 1
    _setup(monkeypatch, tmp_path, engine)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    sigs = [m for m in msgs if m.get("type") == "signals"]
    assert len(sigs) == 1
    assert sigs[0]["vap"]["p_now"] == [0.1, 0.2]
    assert sigs[0]["nod"]["p_bc"] == 0.7
    files = list((tmp_path / "sessions").glob("*.jsonl"))
    assert files
    logged = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]
    assert any(r.get("type") == "signals" for r in logged)


def test_signals_event_throttled(monkeypatch, tmp_path):
    engine = FakeSignalEngine()
    engine.signal_every = 1
    _setup(monkeypatch, tmp_path, engine)
    monkeypatch.setenv("VAP_NOD_EVENT_INTERVAL_SEC", "10")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        time.sleep(0.1)
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    sigs = [m for m in msgs if m.get("type") == "signals"]
    assert len(sigs) == 1


def test_signals_dropped_during_deadtime(monkeypatch, tmp_path):
    engine = FakeSignalEngine()
    engine.signal_every = 1
    _setup(monkeypatch, tmp_path, engine)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("BARGEIN_DEADTIME_SEC", "0.5")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _reach_speaking(ws)
        for _ in range(11):
            ws.send_bytes(_loud())
        msgs = []
        flush_idx = listen_idx = None
        while flush_idx is None or listen_idx is None:
            m = ws.receive_json()
            msgs.append(m)
            if m.get("type") == "flush" and flush_idx is None:
                flush_idx = len(msgs) - 1
            elif m == {"type": "state", "value": "listening"} and flush_idx is not None and listen_idx is None:
                listen_idx = len(msgs) - 1
        engine._signals.clear()
        ws.send_bytes(_loud())
        time.sleep(0.2)
        msgs += _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "signals"]


def test_signals_not_emitted_when_not_listening(monkeypatch, tmp_path):
    engine = FakeSignalEngine()
    _setup(monkeypatch, tmp_path, engine)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _reach_speaking(ws)  # now state == "speaking"
        engine.signal_every = 1
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "signals"]


class FakeTextBcModel:
    def __init__(self, results):
        self.results = list(results) if isinstance(results, list) else [results]
        self.calls = []
        self._idx = 0

    def classify(self, text, prev=None):
        self.calls.append((text, prev))
        if len(self.results) == 1:
            r = self.results[0]
        else:
            r = self.results[min(self._idx, len(self.results) - 1)]
            self._idx += 1
        return dict(r)


def _set_session_partial(text, age=0.0, prev=None):
    sess = server._current
    assert sess is not None
    with sess._state_lock:
        sess._partial_text = text
        sess._partial_ts = time.monotonic() - age
        if prev is not None:
            sess.history = [{"role": "assistant", "content": prev}]


def test_text_bc_replaces_acoustic_code_with_empathy(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "empathy", "prob": 0.9, "complete": 0.7512, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
        assert sess is not None
        assert sess._partial_thread is None  # pytest guard
        _set_session_partial("今日の予定を確認して", prev="明日の会議について話すね")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C10"
        assert bc["text"] == server.BC_TEXTS["C10"]
        assert bc["clip"] == "/clips/C10.wav"
        assert bc["bc_source"] == "text"
        assert bc["name"] == "empathy" and bc["role"] == "empathy"
        assert bc["p_bc"] == pytest.approx(0.9)
        assert bc["acoustic_code"] == "C7"
        assert bc["acoustic_name"] == BC_INFO["short_name_ja"]
        assert bc["acoustic_role"] == BC_INFO["pragmatic_role_ja"]
        assert bc["acoustic_p_bc"] == pytest.approx(BC_INFO["p_bc"])
        assert bc["text_class"] == "empathy"
        assert bc["text_prob"] == pytest.approx(0.9)
        assert bc["text_complete"] == pytest.approx(0.7512)
        _drain_until_idle(ws)
    assert model.calls == [("今日の予定を確認して", "明日の会議について話すね")]


def test_text_bc_none_suppresses_without_consuming_cooldown(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {
        1: [dict(BC_INFO, predicted_code="C7"), dict(BC_INFO, predicted_code="C7")]
    }
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel(
        [
            {"class": "none", "prob": 0.9, "complete": 0.9, "scores": {}},
            {"class": "empathy", "prob": 0.95, "complete": 0.8, "scores": {}},
        ]
    )
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("いや、そうじゃない")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C10"
        assert bc["bc_source"] == "text"
        msgs = _drain_until_idle(ws)
    bcs = [m for m in msgs if m.get("type") == "bc"]
    assert bcs == []
    assert len(model.calls) == 2


def test_text_bc_low_confidence_returns_c1(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "empathy", "prob": 0.29, "complete": 0.2, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C1"
        assert bc["text"] == server.BC_TEXTS["C1"]
        assert bc["bc_source"] == "lowconf"
        assert bc["name"] == BC_INFO["short_name_ja"]
        assert bc["role"] == BC_INFO["pragmatic_role_ja"]
        assert bc["p_bc"] == pytest.approx(BC_INFO["p_bc"])
        assert bc["acoustic_code"] == "C7"
        assert bc["acoustic_name"] == BC_INFO["short_name_ja"]
        assert bc["acoustic_role"] == BC_INFO["pragmatic_role_ja"]
        assert bc["acoustic_p_bc"] == pytest.approx(BC_INFO["p_bc"])
        assert bc["text_class"] == "empathy"
        assert bc["text_prob"] == pytest.approx(0.29)
        _drain_until_idle(ws)


def test_text_bc_short_partial_skips_model(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "think", "prob": 0.9, "complete": 0.8, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("うーん。")
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]
    assert model.calls == []


def test_text_bc_short_partial_allows_acoustic_c1(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C1")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "think", "prob": 0.9, "complete": 0.8, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("うーん。")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C1" and bc["bc_source"] == "acoustic"
        assert bc["acoustic_code"] == "C1"
        assert bc["acoustic_name"] == BC_INFO["short_name_ja"]
        assert "text_class" not in bc
        _drain_until_idle(ws)
    assert model.calls == []


def test_text_bc_missing_partial_text_falls_back_to_acoustic(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C1")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "empathy", "prob": 0.9, "complete": 0.9, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C1"
        assert bc["bc_source"] == "acoustic"
        assert bc["acoustic_code"] == "C1"
        assert bc["acoustic_name"] == BC_INFO["short_name_ja"]
        assert bc["acoustic_role"] == BC_INFO["pragmatic_role_ja"]
        assert bc["acoustic_p_bc"] == pytest.approx(BC_INFO["p_bc"])
        assert bc["text"] == server.BC_TEXTS["C1"]
        assert "text_class" not in bc
        _drain_until_idle(ws)
    assert model.calls == []


def test_text_bc_missing_partial_suppresses_acoustic_c7(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]


def test_text_bc_stale_partial_text_falls_back_to_acoustic(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C1")]}
    monkeypatch.setenv("BC_TEXT", "1")
    monkeypatch.setenv("BC_TEXT_MAX_AGE_SEC", "2.5")
    model = FakeTextBcModel({"class": "empathy", "prob": 0.9, "complete": 0.9, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("古い部分テキスト", age=10.0)
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C1"
        assert bc["bc_source"] == "acoustic"
        assert bc["acoustic_code"] == "C1"
        assert bc["acoustic_name"] == BC_INFO["short_name_ja"]
        assert "text_class" not in bc
        _drain_until_idle(ws)
    assert model.calls == []


def test_text_bc_classify_exception_falls_back_to_acoustic(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C1")]}

    class BoomModel:
        def classify(self, text, prev=None):
            raise RuntimeError("boom")

    monkeypatch.setenv("BC_TEXT", "1")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: BoomModel())
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C1"
        assert bc["bc_source"] == "acoustic"
        assert bc["acoustic_code"] == "C1"
        assert "text_class" not in bc
        _drain_until_idle(ws)


def test_session_clear_partial_resets_buffer_and_text(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
        assert sess is not None
        sess._partial_buf.push(np.ones(160, dtype=np.float32))
        epoch = sess._partial_epoch
        sess._set_partial_text("テキスト", time.monotonic(), epoch)
        assert sess._partial_text == "テキスト"
        sess._set_partial_text("古い", time.monotonic(), epoch - 1)
        assert sess._partial_text == "テキスト"
        sess._clear_partial()
        assert sess._partial_epoch == epoch + 1
        assert sess._partial_buf.snapshot().size == 0
        with sess._state_lock:
            assert sess._partial_text is None
            assert sess._partial_ts is None
        sess._set_partial_text("遅延到着", time.monotonic(), epoch)
        assert sess._partial_text is None
        _drain_until_idle(ws)


def test_text_bc_emit_skipped_when_replacement_clip_missing(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    (tmp_path / "C10.wav").unlink()
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "empathy", "prob": 0.9, "complete": 0.8, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]


def test_text_bc_model_missing_falls_back_to_acoustic(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C1")]}
    monkeypatch.setenv("BC_TEXT", "1")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C1"
        assert bc["bc_source"] == "acoustic"
        assert bc["acoustic_code"] == "C1"
        _drain_until_idle(ws)


def test_text_bc_unknown_class_with_disallowed_acoustic_code_suppresses(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "mystery", "prob": 0.99, "complete": 0.8, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]


def test_text_bc_complete_suppresses_without_consuming_cooldown(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {
        1: [dict(BC_INFO, predicted_code="C7"), dict(BC_INFO, predicted_code="C7")]
    }
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel(
        [
            {"class": "empathy", "prob": 0.95, "complete": 0.95, "scores": {}},
            {"class": "empathy", "prob": 0.95, "complete": 0.8, "scores": {}},
        ]
    )
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C10"
        assert bc["text_complete"] == pytest.approx(0.8)
        _drain_until_idle(ws)
    assert len(model.calls) == 2


def test_text_bc_suppress_keeps_existing_cooldown(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {
        1: [dict(BC_INFO, predicted_code="C7"), dict(BC_INFO, predicted_code="C7")]
    }
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel(
        [
            {"class": "empathy", "prob": 0.95, "complete": 0.8, "scores": {}},
            {"class": "none", "prob": 0.95, "complete": 0.9, "scores": {}},
        ]
    )
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc" and bc["code"] == "C10"
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert [m for m in msgs if m.get("type") == "bc"] == []
    assert len(model.calls) == 1


def test_text_bc_last_assistant_prev_used(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "empathy", "prob": 0.9, "complete": 0.8, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
        assert sess is not None
        with sess._state_lock:
            sess.history = [
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "前の発話1"},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "直前の発話2"},
            ]
        _set_session_partial("今の文字起こし")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc" and bc["code"] == "C10"
        _drain_until_idle(ws)
    assert model.calls == [("今の文字起こし", "直前の発話2")]


def test_fresh_partial_text_none_when_not_listening(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
        assert sess is not None
        sess._set_partial_text("テキスト", time.monotonic(), sess._partial_epoch)
        assert sess._fresh_partial_text(time.monotonic()) == "テキスト"
        with sess._state_lock:
            sess.state = "speaking"
        assert sess._fresh_partial_text(time.monotonic()) is None
        _drain_until_idle(ws)


def test_partial_epoch_race_discards_stale_transcription(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    sess = server.Session()
    with sess._state_lock:
        sess.state = "listening"
        sess.active = True
    sess._partial_buf.push(np.ones(8000, dtype=np.float32))
    entered = threading.Event()
    release = threading.Event()

    def fake_transcribe(audio):
        entered.set()
        release.wait(2.0)
        return "古い部分テキスト"

    stop = threading.Event()
    t = threading.Thread(
        target=server.partial_stt_loop,
        kwargs={
            "buffer": sess._partial_buf,
            "stop_event": stop,
            "is_listening": lambda: sess.active and sess.get_state() == "listening",
            "transcribe_fn": fake_transcribe,
            "on_text": sess._set_partial_text,
            "get_epoch": lambda: sess._partial_epoch,
            "interval": 0.001,
        },
        daemon=True,
    )
    t.start()
    assert entered.wait(1.0)
    sess._clear_partial()
    release.set()
    stop.set()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert sess._fresh_partial_text(time.monotonic()) is None
    with sess._state_lock:
        assert sess._partial_text is None


def test_production_engine_shared_across_sessions_without_close(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    created = []

    def make_engine():
        created.append(1)
        return engine

    monkeypatch.setattr(server, "create_bc_engine", make_engine)
    monkeypatch.setattr(server, "_ORIGINAL_CREATE_BC_ENGINE", make_engine)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws1:
        _start(ws1)
    assert engine.resets == 0
    with client.websocket_connect("/ws") as ws2:
        _start(ws2)
    assert len(created) == 1
    assert engine.resets == 1
    assert engine.closed is False


def test_preload_workers_idempotent_bc_then_tts(monkeypatch):
    calls = []

    class FakeEngine:
        pass

    class FakeTts:
        def warmup(self):
            calls.append("tts")

    monkeypatch.setattr(server, "_preload_started", False)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    monkeypatch.delenv("AIZUCHI_MAAI_PRELOAD", raising=False)
    monkeypatch.delenv("AIZUCHI_TTS_PRELOAD", raising=False)
    monkeypatch.setattr(server, "create_bc_engine", lambda: (calls.append("bc"), FakeEngine())[1])
    monkeypatch.setattr(server, "get_tts", lambda backend=None: FakeTts())
    monkeypatch.setattr(server, "_tts", None)
    server.preload_workers()
    server.preload_workers()
    assert calls == ["bc", "tts"]
    assert server._shared_bc_engine is not None
    assert server._shared_bc_engine_fresh is True
    assert server._shared_bc_owner is None
    assert server._shared_bc_loading is False


def test_preload_workers_swallows_errors(monkeypatch):
    monkeypatch.setattr(server, "_preload_started", False)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    monkeypatch.setattr(server, "_tts", None)
    monkeypatch.delenv("AIZUCHI_MAAI_PRELOAD", raising=False)
    monkeypatch.delenv("AIZUCHI_TTS_PRELOAD", raising=False)

    def bc_boom():
        raise RuntimeError("bc boom")

    def tts_boom(backend=None):
        raise RuntimeError("tts boom")

    monkeypatch.setattr(server, "create_bc_engine", bc_boom)
    monkeypatch.setattr(server, "get_tts", tts_boom)
    server.preload_workers()
    assert server._shared_bc_engine is None
    assert server._shared_bc_loading is False
    assert server._tts is None


def test_preload_models_hook_skips_under_pytest(monkeypatch):
    calls = []
    monkeypatch.setattr(server, "preload_workers", lambda: calls.append(1))
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/test_server_bc.py::test_x")
    server._preload_models()
    assert calls == []


def test_reset_failure_falls_back_to_fresh_engine(monkeypatch):
    engine1, engine2 = FakeBcEngine(), FakeBcEngine()
    engines = iter([engine1, engine2])

    def make_engine():
        return next(engines)

    monkeypatch.setattr(server, "create_bc_engine", make_engine)
    monkeypatch.setattr(server, "_ORIGINAL_CREATE_BC_ENGINE", make_engine)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    owner1, owner2 = object(), object()
    eng, owns = server._acquire_bc_engine(owner1)
    assert eng is engine1 and owns is False
    assert server._shared_bc_owner is owner1
    server._release_bc_engine(engine1, True, owner1)
    assert server._shared_bc_owner is None

    def fail_reset():
        raise RuntimeError("reset failed")

    engine1.reset = fail_reset
    eng2, owns2 = server._acquire_bc_engine(owner2)
    assert eng2 is engine2 and owns2 is False
    assert engine1.closed is True
    assert server._shared_bc_engine is engine2
    assert server._shared_bc_owner is owner2


def test_unhealthy_session_detaches_shared_engine(monkeypatch):
    engine1, engine2 = FakeBcEngine(), FakeBcEngine()

    class AliveThread:
        def __init__(self):
            self.release = threading.Event()
            self.dead = False

        def join(self, timeout=None):
            if timeout is not None:
                return
            self.release.wait(1.0)
            self.dead = True

        def is_alive(self):
            return not self.dead

    monkeypatch.setattr(server, "create_bc_engine", lambda: engine2)
    monkeypatch.setattr(server, "_ORIGINAL_CREATE_BC_ENGINE", server.create_bc_engine)
    monkeypatch.setattr(server, "_shared_bc_engine", engine1)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    sess = server.Session()
    monkeypatch.setattr(server, "_shared_bc_owner", sess)
    setattr(sess, "engine", engine1)
    sess._owns_engine = False
    alive = AliveThread()
    setattr(sess, "analysis_thread", alive)
    asyncio.run(sess.close())
    assert server._shared_bc_engine is None
    assert server._shared_bc_owner is None
    assert engine1.closed is False
    assert engine1.resets == 0
    alive.release.set()
    deadline = time.monotonic() + 2.0
    while not engine1.closed and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine1.closed is True
    eng, owns = server._acquire_bc_engine(object())
    assert eng is engine2 and owns is False
    assert server._shared_bc_engine is engine2


def test_preload_workers_skips_when_shutting_down(monkeypatch):
    calls = []
    ev = threading.Event()
    ev.set()
    monkeypatch.setattr(server, "_shutting_down", ev)
    monkeypatch.setattr(server, "_preload_started", False)
    monkeypatch.setattr(server, "create_bc_engine", lambda: calls.append("bc"))
    monkeypatch.setattr(server, "get_tts", lambda backend=None: calls.append("tts"))
    server.preload_workers()
    assert calls == []


def test_preload_discards_engine_if_shutdown_during_load(monkeypatch):
    ev = threading.Event()
    calls = []
    engine = FakeBcEngine()

    def slow_create():
        ev.set()
        return engine

    monkeypatch.setattr(server, "_shutting_down", ev)
    monkeypatch.setattr(server, "_preload_started", False)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "create_bc_engine", slow_create)
    monkeypatch.setattr(server, "get_tts", lambda backend=None: calls.append("tts"))
    server.preload_workers()
    assert engine.closed is True
    assert server._shared_bc_engine is None
    assert calls == []


def test_shutdown_not_blocked_by_slow_engine_load(monkeypatch):
    started, release = threading.Event(), threading.Event()
    engine = FakeBcEngine()

    def slow_create():
        started.set()
        release.wait(2.0)
        return engine

    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_preload_thread", None)
    monkeypatch.setattr(server, "_tts", None)
    monkeypatch.setattr(server, "create_bc_engine", slow_create)
    monkeypatch.setattr(server, "close_stt", lambda: None)

    def run():
        try:
            server._ensure_shared_bc_engine()
        except RuntimeError:
            pass

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert started.wait(1.0)
    t0 = time.monotonic()
    server._shutdown_workers()
    assert time.monotonic() - t0 < 1.0
    release.set()
    t.join(2.0)
    assert engine.closed is True
    assert server._shared_bc_engine is None


def test_maai_reset_propagates_stop_error_and_checks_worker():
    import queue
    from aizuchi.maai_bc import MaaiBcEngine

    class Model:
        def __init__(self, fail_stop=False, alive=False):
            self.result_dict_queue = queue.Queue()
            self._worker_thread = type("W", (), {"is_alive": lambda self: alive})()
            self.fail_stop = fail_stop
            self.started = 0

        def stop(self, wait=True):
            if self.fail_stop:
                raise RuntimeError("stop boom")

        def start(self):
            self.started += 1

    def make(model):
        eng = object.__new__(MaaiBcEngine)
        eng._lock = threading.RLock()
        eng.model = model
        setattr(eng, "_bc_buf", [{"a": 1}])
        setattr(eng, "_sig_buf", [{"b": 2}])
        return eng

    with pytest.raises(RuntimeError, match="stop boom"):
        make(Model(fail_stop=True)).reset()
    with pytest.raises(RuntimeError, match="did not stop"):
        make(Model(alive=True)).reset()
    model = Model()
    model.result_dict_queue.put({"stale": 1})
    eng = make(model)
    eng.reset()
    assert model.started == 1
    assert model.result_dict_queue.empty()
    assert eng._bc_buf == [] and eng._sig_buf == []


def test_preload_failure_then_acquire_creates_new_engine(monkeypatch):
    calls = []
    engine = FakeBcEngine()

    def make_engine():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("load boom")
        return engine

    monkeypatch.setattr(server, "create_bc_engine", make_engine)
    monkeypatch.setattr(server, "_ORIGINAL_CREATE_BC_ENGINE", make_engine)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_preload_started", False)
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    monkeypatch.setenv("AIZUCHI_TTS_PRELOAD", "0")
    server.preload_workers()
    assert len(calls) == 1
    assert server._shared_bc_engine is None
    assert server._shared_bc_loading is False
    owner = object()
    eng, owns = server._acquire_bc_engine(owner)
    assert eng is engine and owns is False
    assert len(calls) == 2
    assert server._shared_bc_owner is owner


def test_concurrent_ensure_creates_engine_once(monkeypatch):
    started, release = threading.Event(), threading.Event()
    engine = FakeBcEngine()
    calls = []

    def slow_create():
        calls.append(1)
        started.set()
        release.wait(2.0)
        return engine

    monkeypatch.setattr(server, "create_bc_engine", slow_create)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    results = []

    def ensure():
        results.append(server._ensure_shared_bc_engine())

    t1 = threading.Thread(target=ensure, daemon=True)
    t1.start()
    assert started.wait(1.0)
    t2 = threading.Thread(target=ensure, daemon=True)
    t2.start()
    time.sleep(0.05)
    assert calls == [1]
    assert t2.is_alive()
    release.set()
    t1.join(2.0)
    t2.join(2.0)
    assert results == [engine, engine]
    assert calls == [1]
    assert engine.closed is False
    assert server._shared_bc_loading is False


class _BoomThread:
    def __init__(self, target=None, daemon=None, kwargs=None):
        self.target = target

    def start(self):
        raise RuntimeError("thread start boom")

    def is_alive(self):
        return False


class _DummyWs:
    async def receive(self):
        return {"type": "websocket.disconnect"}

    async def close(self, code=1000):
        pass


def test_thread_start_failure_releases_shared_owner(monkeypatch):
    engine = FakeBcEngine()
    sess = server.Session()
    monkeypatch.setattr(server, "threading", type("T", (), {"Thread": _BoomThread}))
    monkeypatch.setattr(server, "_shared_bc_engine", engine)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", True)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "1")
    with pytest.raises(RuntimeError, match="thread start boom"):
        asyncio.run(sess.run(_DummyWs()))  # type: ignore[arg-type]
    assert sess._closed is True
    assert sess._owns_engine is False
    assert server._shared_bc_engine is engine
    assert server._shared_bc_owner is None
    assert engine.closed is False
    asyncio.run(sess.close())
    assert server._shared_bc_owner is None
    assert engine.closed is False


def test_thread_start_failure_closes_owned_engine_once(monkeypatch):
    class OwnedEngine(FakeBcEngine):
        def __init__(self):
            super().__init__()
            self.close_calls = 0

        def close(self):
            self.close_calls += 1
            super().close()

    engine = OwnedEngine()
    sess = server.Session()
    monkeypatch.setattr(server, "create_bc_engine", lambda: engine)
    monkeypatch.setattr(server, "threading", type("T", (), {"Thread": _BoomThread}))
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "1")
    with pytest.raises(RuntimeError, match="thread start boom"):
        asyncio.run(sess.run(_DummyWs()))  # type: ignore[arg-type]
    assert sess._owns_engine is True
    assert engine.closed is True
    assert engine.close_calls == 1
    asyncio.run(sess.close())
    assert engine.close_calls == 1


def test_stale_owner_engine_is_retired_before_new_create(monkeypatch):
    engine1, engine2 = FakeBcEngine(), FakeBcEngine()
    stale_owner = type("StaleOwner", (), {"analysis_thread": None})()
    created = []

    def make_engine():
        created.append(1)
        return engine2

    monkeypatch.setattr(server, "create_bc_engine", make_engine)
    monkeypatch.setattr(server, "_ORIGINAL_CREATE_BC_ENGINE", make_engine)
    monkeypatch.setattr(server, "_shared_bc_engine", engine1)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", stale_owner)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    owner = object()
    eng, owns = server._acquire_bc_engine(owner)
    assert eng is engine2 and owns is False
    assert engine1.closed is True
    assert created == [1]
    assert server._shared_bc_owner is owner


def test_shutdown_during_reset_raises_and_closes_engine(monkeypatch):
    ev = threading.Event()
    engine = FakeBcEngine()

    def reset_and_shutdown():
        ev.set()

    engine.reset = reset_and_shutdown
    monkeypatch.setattr(server, "_shared_bc_engine", engine)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_shutting_down", ev)
    with pytest.raises(RuntimeError, match="shutting down"):
        server._acquire_bc_engine(object())
    assert engine.closed is True
    assert server._shared_bc_engine is None
    assert server._shared_bc_owner is None


def test_shutdown_wakes_single_flight_waiter(monkeypatch):
    ev = threading.Event()
    started, release = threading.Event(), threading.Event()
    engine = FakeBcEngine()

    def slow_create():
        started.set()
        release.wait(2.0)
        return engine

    monkeypatch.setattr(server, "create_bc_engine", slow_create)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_shutting_down", ev)
    errors = []

    def ensure():
        try:
            server._ensure_shared_bc_engine()
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=ensure, daemon=True)
    t1.start()
    assert started.wait(1.0)
    t2 = threading.Thread(target=ensure, daemon=True)
    t2.start()
    time.sleep(0.05)
    ev.set()
    with server._shared_bc_engine_cond:
        server._shared_bc_engine_cond.notify_all()
    release.set()
    t1.join(2.0)
    t2.join(2.0)
    assert len(errors) == 2
    assert all("shutting down" in str(exc) for exc in errors)
    assert engine.closed is True
    assert server._shared_bc_engine is None
    assert server._shared_bc_loading is False


def test_shutdown_workers_interrupts_preload_warmup(monkeypatch):
    entered = threading.Event()
    closed = []

    class FakeTts:
        def __init__(self):
            self._closing = threading.Event()

        def warmup(self):
            entered.set()
            if not self._closing.wait(2.0):
                raise RuntimeError("warmup timeout")
            raise RuntimeError("TTS worker closing")

        def close(self):
            closed.append(1)

    fake_tts = FakeTts()
    monkeypatch.setattr(server, "_preload_started", False)
    monkeypatch.setattr(server, "_preload_thread", None)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    monkeypatch.setattr(server, "_tts", None)
    monkeypatch.setenv("AIZUCHI_MAAI_PRELOAD", "0")
    monkeypatch.setenv("AIZUCHI_TTS_PRELOAD", "1")
    monkeypatch.setattr(server, "get_tts", lambda backend=None: fake_tts)
    monkeypatch.setattr(server, "close_stt", lambda: None)
    t = threading.Thread(target=server.preload_workers, daemon=True)
    monkeypatch.setattr(server, "_preload_thread", t)
    t.start()
    assert entered.wait(1.0)
    t0 = time.monotonic()
    server._shutdown_workers()
    assert time.monotonic() - t0 < 1.0
    t.join(1.0)
    assert not t.is_alive()
    assert closed == [1]
    assert server._tts is None


def test_shutdown_rejects_ws(monkeypatch):
    ev = threading.Event()
    ev.set()
    monkeypatch.setattr(server, "_shutting_down", ev)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_current", None)
    client = TestClient(server.app)
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "start"})
            ws.receive_json()
    assert exc.value.code == 1011
    assert server._current is None


def test_bc_same_code_cooldown_suppresses_repeat(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("BC_COOLDOWN_SEC", "0")
    monkeypatch.delenv("BC_SAME_CODE_COOLDOWN_SEC", raising=False)
    engine.infos_by_feed = {1: [dict(BC_INFO), dict(BC_INFO)]}
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc" and bc["code"] == "C1"
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]


def test_bc_same_code_cooldown_allows_different_code(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("BC_COOLDOWN_SEC", "0")
    engine.infos_by_feed = {
        1: [dict(BC_INFO), dict(BC_INFO, predicted_code="C3")]
    }
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        first = ws.receive_json()
        second = ws.receive_json()
        assert first["code"] == "C1" and second["code"] == "C3"
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]


def test_bc_same_code_cooldown_allows_after_elapsed(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("BC_COOLDOWN_SEC", "0")
    monkeypatch.setenv("BC_SAME_CODE_COOLDOWN_SEC", "0.3")
    engine.infos_by_feed = {1: [dict(BC_INFO)], 2: [dict(BC_INFO)]}
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        first = ws.receive_json()
        assert first["type"] == "bc" and first["code"] == "C1"
        time.sleep(0.4)
        ws.send_bytes(_loud())
        second = ws.receive_json()
        assert second["type"] == "bc" and second["code"] == "C1"
        _drain_until_idle(ws)


def test_bc_same_code_cooldown_zero_disables(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("BC_COOLDOWN_SEC", "0")
    monkeypatch.setenv("BC_SAME_CODE_COOLDOWN_SEC", "0")
    engine.infos_by_feed = {1: [dict(BC_INFO), dict(BC_INFO)]}
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        first = ws.receive_json()
        second = ws.receive_json()
        assert first["code"] == "C1" and second["code"] == "C1"
        _drain_until_idle(ws)


def test_text_bc_mid_utterance_suppresses_reply_class(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    monkeypatch.delenv("BC_TEXT_MID_COMPLETE", raising=False)
    model = FakeTextBcModel({"class": "work", "prob": 0.9, "complete": 0.4, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]
    assert len(model.calls) == 1


def test_text_bc_complete_0_92_not_suppressed(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    monkeypatch.delenv("BC_TEXT_COMPLETE_MAX", raising=False)
    model = FakeTextBcModel({"class": "empathy", "prob": 0.9, "complete": 0.92, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc" and bc["code"] == "C10"
        assert bc["bc_source"] == "text"
        assert bc["text_complete"] == pytest.approx(0.92)
        _drain_until_idle(ws)


def test_bc_skip_logged_to_jsonl_for_text_complete(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "empathy", "prob": 0.9, "complete": 0.96, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]
    logs = list((tmp_path / "sessions").glob("*.jsonl"))
    assert logs
    recs = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()]
    skips = [r for r in recs if r.get("type") == "bc_skip"]
    assert len(skips) == 1
    assert skips[0]["reason"] == "text_complete"
    assert skips[0]["code"] == "C7"
    assert skips[0]["class"] == "empathy"
    assert skips[0]["prob"] == pytest.approx(0.9)
    assert skips[0]["complete"] == pytest.approx(0.96)
    assert skips[0]["partial_text"] == "今日の予定を確認して"


def test_bc_event_includes_partial_text_and_speech_elapsed(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C1")]}
    monkeypatch.setenv("BC_TEXT", "1")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["partial_text"] == "今日の予定を確認して"
        assert isinstance(bc["speech_elapsed_sec"], (int, float))
        assert bc["speech_elapsed_sec"] >= 0.0
        assert bc["acoustic_code"] == "C1"
        _drain_until_idle(ws)


def test_partial_text_events_throttle_dedupe_and_clear(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("PARTIAL_TEXT_EMIT_SEC", "0.4")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
        assert sess is not None
        captured = []
        orig_emit = sess.emit

        def spy(msg, log=True):
            captured.append((dict(msg), log))
            orig_emit(msg, log=log)

        sess.emit = spy
        epoch = sess._partial_epoch
        sess._set_partial_text("こんにちは", 100.0, epoch)
        sess._set_partial_text("こんにちは", 101.0, epoch)
        sess._set_partial_text("こんにちは世界", 100.1, epoch)
        sess._set_partial_text("こんにちは世界", 100.5, epoch)
        sess._set_partial_text("。", 100.6, epoch)
        sess._clear_partial()
        partials = [
            (m.get("text"), log)
            for m, log in captured
            if m.get("type") == "partial_text"
        ]
        assert partials == [
            ("こんにちは", True),
            ("こんにちは世界", True),
            ("", True),
        ]
        _drain_until_idle(ws)
    logs = list((tmp_path / "sessions").glob("*.jsonl"))
    assert logs
    recs = [
        json.loads(line)
        for line in logs[0].read_text(encoding="utf-8").splitlines()
    ]
    assert [r["text"] for r in recs if r.get("type") == "partial_text"] == [
        "こんにちは",
        "こんにちは世界",
        "",
    ]


def test_normal_turn_partial_text_then_bc_then_user_text_without_clear(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C1")]}
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("BC_TEXT", "1")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
        assert sess is not None
        sess._set_partial_text("今日の予定", time.monotonic(), sess._partial_epoch)
        seen = []
        ws.send_bytes(_loud())
        while not any(m.get("type") == "bc" for m in seen):
            seen.append(ws.receive_json())
        for _ in range(2):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        while not any(m.get("type") == "user_text" for m in seen):
            seen.append(ws.receive_json())
        _drain_until_idle(ws)
    partial_idx = next(i for i, m in enumerate(seen) if m == {"type": "partial_text", "text": "今日の予定"})
    bc_idx = next(i for i, m in enumerate(seen) if m.get("type") == "bc")
    user_idx = next(i for i, m in enumerate(seen) if m.get("type") == "user_text")
    assert partial_idx < bc_idx < user_idx
    assert not [m for m in seen[:user_idx] if m == {"type": "partial_text", "text": ""}]


def test_stt_dropped_emits_empty_partial_before_dropped(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    dropped = server.SttResult(
        "", no_speech_prob=0.9, avg_logprob=-0.3, dropped_reason="no_speech", dropped_text="幻聴"
    )
    monkeypatch.setattr(server, "transcribe", lambda audio: dropped)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
        assert sess is not None
        sess._set_partial_text("今日の予定", time.monotonic(), sess._partial_epoch)
        _send_turn(ws)
        seen = []
        while True:
            m = ws.receive_json()
            seen.append(m)
            if m.get("type") == "stt_dropped":
                break
        _drain_until_idle(ws)
    assert seen[-2] == {"type": "partial_text", "text": ""}
    assert seen[-1].get("type") == "stt_dropped"
    assert not [m for m in seen if m.get("type") == "user_text"]


def test_stop_emits_empty_partial_text(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
        assert sess is not None
        sess._set_partial_text("こんにちは", time.monotonic(), sess._partial_epoch)
        assert ws.receive_json() == {"type": "partial_text", "text": "こんにちは"}
        ws.send_json({"type": "stop"})
        seen = []
        while True:
            m = ws.receive_json()
            seen.append(m)
            if m == {"type": "state", "value": "idle"}:
                break
    assert {"type": "partial_text", "text": ""} in seen


def test_bargein_emits_empty_partial_text(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("BARGEIN_DEADTIME_SEC", "0")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _reach_speaking(ws)
        sess = server._current
        assert sess is not None
        with sess._state_lock:
            sess._partial_emit_text = "途中"
            sess._partial_emit_ts = time.monotonic()
        for _ in range(11):
            ws.send_bytes(_loud())
        msgs = []
        while not any(m == {"type": "partial_text", "text": ""} for m in msgs):
            msgs.append(ws.receive_json())
        assert {"type": "state", "value": "listening"} in msgs
        _drain_until_idle(ws)


def test_endpoint_hold_suffix_delays_turn_until_hold_max(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("ENDPOINT_HOLD_MAX_SEC", "0.2")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("ちょっと待ってね、なんだけど")
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        time.sleep(0.2)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "thinking"]
    assert not [m for m in msgs if m.get("type") == "user_text"]
    holds = [m for m in msgs if m.get("type") == "endpoint_hold"]
    assert holds and holds[0]["reason"] == "suffix"
    logs = list((tmp_path / "sessions").glob("*.jsonl"))
    assert logs
    recs = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()]
    hold_recs = [r for r in recs if r.get("type") == "endpoint_hold"]
    assert hold_recs and hold_recs[0]["reason"] == "suffix"
    assert "text" not in hold_recs[0]
    assert "complete" in hold_recs[0]


def test_endpoint_hold_suffix_finalizes_after_hold_max(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("ENDPOINT_HOLD_MAX_SEC", "0.2")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("ちょっと待ってね、なんだけど")
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(7):
            ws.send_bytes(_zero())
        seen = []
        while True:
            m = ws.receive_json()
            seen.append(m)
            if m.get("type") == "user_text":
                break
        assert any(m.get("type") == "endpoint_hold" for m in seen)
        assert any(m == {"type": "state", "value": "thinking"} for m in seen)
        _drain_until_idle(ws)


def test_endpoint_hold_complete_sentence_finalizes_without_hold(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("ENDPOINT_HOLD_MAX_SEC", "0.2")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
        assert sess is not None
        sess._text_bc_model = FakeTextBcModel(
            {"class": "none", "prob": 0.9, "complete": 0.95, "scores": {}}
        )
        _set_session_partial("今日は雨です。")
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        seen = []
        while True:
            m = ws.receive_json()
            seen.append(m)
            if m.get("type") == "user_text":
                break
        assert not [m for m in seen if m.get("type") == "endpoint_hold"]
        _drain_until_idle(ws)


def test_endpoint_hold_low_complete_prob_holds(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("ENDPOINT_HOLD_MAX_SEC", "0.2")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
        assert sess is not None
        sess._text_bc_model = FakeTextBcModel(
            {"class": "none", "prob": 0.9, "complete": 0.2, "scores": {}}
        )
        _set_session_partial("今日は雨です。")
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        time.sleep(0.2)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "thinking"]
    holds = [m for m in msgs if m.get("type") == "endpoint_hold"]
    assert holds and holds[0]["reason"] == "complete"
    assert holds[0]["complete"] == pytest.approx(0.2)


def test_endpoint_hold_resume_speech_keeps_single_turn(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("ENDPOINT_HOLD_MAX_SEC", "0.2")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    lengths = []

    def fake_transcribe(audio):
        lengths.append(len(audio))
        return "こんにちは"

    monkeypatch.setattr(server, "transcribe", fake_transcribe)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("なんだけど")
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        for _ in range(2):
            ws.send_bytes(_loud())
        for _ in range(7):
            ws.send_bytes(_zero())
        seen = []
        while True:
            m = ws.receive_json()
            seen.append(m)
            if m.get("type") == "user_text":
                break
        _drain_until_idle(ws)
        seen += [m for m in []]
    assert len(lengths) == 1
    assert lengths[0] == (3 + 3 + 2 + 7) * 640
    assert len([m for m in seen if m.get("type") == "user_text"]) == 1


def test_endpoint_hold_disabled_by_env(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("ENDPOINT_HOLD_MAX_SEC", "0.2")
    monkeypatch.setenv("ENDPOINT_HOLD_ENABLED", "0")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("ちょっと待ってね、なんだけど")
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        seen = []
        while True:
            m = ws.receive_json()
            seen.append(m)
            if m.get("type") == "user_text":
                break
        assert not [m for m in seen if m.get("type") == "endpoint_hold"]
        _drain_until_idle(ws)


@pytest.mark.parametrize(
    "text",
    [
        "ちょっと待ってね、なんだけど",
        "行くけど",
        "そうだけど",
        "そうですが",
        "寒いので",
        "行くから",
        "安くて",
        "雨だし",
        "行ったら",
        "行くなら",
        "行ければ",
        "そうって",
        "リンゴとか",
        "行くけれども",
        "行くけれど",
    ],
)
def test_endpoint_hold_suffix_regex_matches_connectives(text):
    stripped = server._ENDPOINT_HOLD_TRAIL_RE.sub("", text)
    assert server._ENDPOINT_HOLD_SUFFIX_RE.search(stripped)


@pytest.mark.parametrize(
    "text",
    [
        "今日は雨です。",
        "そうだから",
        "だから",
        "行きます",
        "了解",
        "ありがとう",
        "なるほど",
        "待って",
        "見て",
        "どうして",
        "なんで",
        "いいや",
        "よし",
        "推し",
        "駅で",
        "赤や",
        "読むし",
    ],
)
def test_endpoint_hold_suffix_regex_rejects_complete(text):
    stripped = server._ENDPOINT_HOLD_TRAIL_RE.sub("", text)
    assert not server._ENDPOINT_HOLD_SUFFIX_RE.search(stripped)


def test_endpoint_hold_allows_bc_during_hold(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("ENDPOINT_HOLD_MAX_SEC", "1.0")
    monkeypatch.setenv("BC_SPEECH_WINDOW_SEC", "0.1")
    monkeypatch.setenv("BC_COOLDOWN_SEC", "0")
    monkeypatch.setenv("BC_SAME_CODE_COOLDOWN_SEC", "0")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    engine.infos_by_feed = {16: [dict(BC_INFO)]}
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("なんだけど")
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(13):
            ws.send_bytes(_zero())
        time.sleep(0.25)
        msgs = _drain_until_idle(ws)
    bcs = [m for m in msgs if m.get("type") == "bc"]
    assert len(bcs) == 1 and bcs[0]["code"] == "C1"


def test_endpoint_hold_state_reset_on_stop_and_close(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("ENDPOINT_HOLD_MAX_SEC", "1.0")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("なんだけど")
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        time.sleep(0.15)
        sess = server._current
        assert sess is not None
        assert sess._turn_detector is not None and sess._turn_detector.holding
        _drain_until_idle(ws)
        time.sleep(0.05)
        assert not sess._turn_detector.holding
    time.sleep(0.05)
    assert sess._turn_detector is None


def test_endpoint_hold_records_hold_ms_in_timings(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("ENDPOINT_HOLD_MAX_SEC", "0.2")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("なんだけど")
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        time.sleep(0.06)
        for _ in range(4):
            ws.send_bytes(_zero())
        seen = []
        while True:
            m = ws.receive_json()
            seen.append(m)
            if m.get("type") == "say":
                break
        assert m["timings"]["hold_ms"] >= 30
        assert m["timings"]["vad_silence_ms"] >= m["timings"]["hold_ms"]
        _drain_until_idle(ws)


def test_endpoint_hold_vap_future_holds_without_partial_text(monkeypatch, tmp_path):
    engine = FakeSignalEngine()
    engine.signal_every = 1
    engine.vap = {"p_now": [0.9, 0.1], "p_future": [0.6, 0.1], "vad": [0.9, 0.1]}
    _setup(monkeypatch, tmp_path, engine)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("ENDPOINT_HOLD_MAX_SEC", "0.2")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        for _ in range(3):
            ws.send_bytes(_loud())
        time.sleep(0.15)
        engine.signal_every = None
        for _ in range(3):
            ws.send_bytes(_zero())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "thinking"]
    holds = [m for m in msgs if m.get("type") == "endpoint_hold"]
    assert holds and holds[0]["reason"] == "vap"
    assert holds[0]["p_future"] == pytest.approx(0.6)
    assert holds[0]["complete"] is None


def test_endpoint_hold_vap_stale_does_not_hold(monkeypatch, tmp_path):
    engine = FakeSignalEngine()
    engine.signal_every = 1
    engine.vap = {"p_now": [0.9, 0.1], "p_future": [0.6, 0.1], "vad": [0.9, 0.1]}
    _setup(monkeypatch, tmp_path, engine)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("ENDPOINT_HOLD_MAX_SEC", "0.2")
    monkeypatch.setenv("ENDPOINT_HOLD_VAP_MAX_AGE_SEC", "0.05")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        for _ in range(3):
            ws.send_bytes(_loud())
        time.sleep(0.15)
        engine.signal_every = None
        time.sleep(0.08)
        for _ in range(3):
            ws.send_bytes(_zero())
        seen = []
        while True:
            m = ws.receive_json()
            seen.append(m)
            if m.get("type") == "user_text":
                break
        _drain_until_idle(ws)
    assert not [m for m in seen if m.get("type") == "endpoint_hold"]


def test_endpoint_hold_vap_low_does_not_hold(monkeypatch, tmp_path):
    engine = FakeSignalEngine()
    engine.signal_every = 1
    engine.vap = {"p_now": [0.1, 0.1], "p_future": [0.2, 0.1], "vad": [0.9, 0.1]}
    _setup(monkeypatch, tmp_path, engine)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("ENDPOINT_HOLD_MAX_SEC", "0.2")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        for _ in range(3):
            ws.send_bytes(_loud())
        time.sleep(0.15)
        engine.signal_every = None
        for _ in range(3):
            ws.send_bytes(_zero())
        seen = []
        while True:
            m = ws.receive_json()
            seen.append(m)
            if m.get("type") == "user_text":
                break
        _drain_until_idle(ws)
    assert not [m for m in seen if m.get("type") == "endpoint_hold"]


def test_bc_vap_yield_suppresses_without_consuming_cooldown(monkeypatch, tmp_path):
    engine = FakeSignalEngine()
    engine.every = 1
    engine.signal_every = 1
    engine.vap = {"p_now": [0.8, 0.1], "p_future": [0.3, 0.9], "vad": [0.9, 0.1]}
    _setup(monkeypatch, tmp_path, engine)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        time.sleep(0.1)
        engine.vap = {"p_now": [0.8, 0.1], "p_future": [0.6, 0.1], "vad": [0.9, 0.1]}
        ws.send_bytes(_loud())
        time.sleep(0.1)
        msgs = _drain_until_idle(ws)
    bcs = [m for m in msgs if m.get("type") == "bc"]
    assert len(bcs) == 1
    assert bcs[0]["vap_p_now_user"] == pytest.approx(0.8)
    assert bcs[0]["vap_p_future_user"] == pytest.approx(0.6)
    assert bcs[0]["vap_p_future_assistant"] == pytest.approx(0.1)


def test_new_vap_env_defaults_and_nan_guard(monkeypatch, tmp_path):
    captured = {}
    orig = server.env_float_guarded
    names = {
        "ENDPOINT_HOLD_VAP_MAX_AGE_SEC": 1.0,
        "ENDPOINT_HOLD_VAP_PFUTURE": 0.35,
        "ENDPOINT_HOLD_VAP_PNOW": 0.5,
        "BC_VAP_MAX_AGE_SEC": 1.0,
        "BC_VAP_YIELD_SUPPRESS": 0.5,
        "BC_VAP_SPEAKING_MIN": 0.2,
    }

    def spy(name, default, *args, **kwargs):
        value = orig(name, default, *args, **kwargs)
        if name in names:
            captured[name] = value
        return value

    for name in names:
        monkeypatch.setenv(name, "nan")
    monkeypatch.setattr(server, "env_float_guarded", spy)
    _setup(monkeypatch, tmp_path)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _drain_until_idle(ws)
    sess = server.Session()
    sess.state = "listening"
    sess._endpoint_hold_check()
    for name, expected in names.items():
        assert captured[name] == pytest.approx(expected), name


def test_bc_state_changed_after_gate_emits_nothing(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO)]}
    orig = server.resolve_text_bc

    def flip(acoustic_code, text_result):
        sess = server._current
        with sess._state_lock:
            sess.state = "speaking"
        return orig(acoustic_code, text_result)

    monkeypatch.setattr(server, "resolve_text_bc", flip)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        time.sleep(0.15)
        msgs = _drain_until_idle(ws)
    assert not [m for m in msgs if m.get("type") == "bc"]
    logs = list((tmp_path / "sessions").glob("*.jsonl"))
    assert logs
    recs = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()]
    skips = [
        r for r in recs if r.get("type") == "bc_skip" and r.get("reason") == "state_changed"
    ]
    assert len(skips) == 1
    assert skips[0]["code"] == "C1"


def test_vap_cache_cleared_on_listening_departure():
    sess = server.Session()
    sess.state = "listening"
    vap = {"p_now": [0.9, 0.1], "p_future": [0.8, 0.1], "vad": [0.9, 0.1]}
    sess._vap_signal = vap
    sess._vap_ts = time.monotonic()
    with sess._state_lock:
        sess._apply_state_locked("thinking")
    assert sess._vap_signal is None
    assert sess._vap_ts is None
    with sess._state_lock:
        sess._apply_state_locked("listening")
        sess._vap_signal = vap
        sess._vap_ts = time.monotonic()
        sess._apply_state_locked("speaking")
        sess._apply_state_locked("listening")
        assert sess._vap_signal is None
        assert sess._vap_ts is None
    assert sess._fresh_vap_probs(time.monotonic(), 1.0) is None
    emitted = []
    sess.emit = lambda msg, log=True: emitted.append(msg)
    assert sess._endpoint_hold_check() is False
    assert emitted == []
