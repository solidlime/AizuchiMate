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
        pass


def _setup(monkeypatch, tmp_path, engine=None):
    engine = engine or FakeBcEngine()
    monkeypatch.setattr(server, "create_bc_engine", lambda: engine)
    monkeypatch.setattr(server, "CLIPS_DIR", tmp_path)
    for i in range(1, 9):
        (tmp_path / f"C{i}.wav").write_bytes(b"RIFFxxxx")
    monkeypatch.setenv("AIZUCHI_NOUS_JSON", str(tmp_path / "no-nous.json"))
    monkeypatch.setattr(server, "SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(server, "transcribe", lambda audio: "こんにちは")
    monkeypatch.setattr(server, "generate_reply", lambda history, text: "やあ。")
    say_wav = tmp_path / "say.wav"
    say_wav.write_bytes(b"RIFFxxxx")
    monkeypatch.setattr(server, "synthesize_speech", lambda text: say_wav)
    monkeypatch.setenv("VAD_SILENCE_SEC", "5")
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


def test_new_connection_evicts_old_with_4001(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws1:
        _start(ws1)
        with client.websocket_connect("/ws") as ws2:
            _start(ws2)
            with pytest.raises(WebSocketDisconnect) as ei:
                while True:
                    ws1.receive_json()
            assert ei.value.code == 4001


def test_out_of_range_bc_code_skipped(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    bad = dict(BC_INFO, predicted_code="C9")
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
    assert not [m for m in msgs if m.get("type") == "flush"]
    assert not [m for m in msgs if m == {"type": "state", "value": "listening"}]


def test_bargein_during_thinking_invalidates_old_reply(monkeypatch, tmp_path):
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
        release.set()
        time.sleep(0.3)
        msgs += _drain_until_idle(ws)
    bad = [
        m
        for m in msgs
        if m.get("type") in ("user_text", "assistant_text", "say")
        or m == {"type": "state", "value": "speaking"}
    ]
    assert bad == []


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

    def feed(self, samples):
        super().feed(samples)
        self._scount += 1
        if self.signal_every and self._scount % self.signal_every == 0:
            self._signals.append(
                {
                    "vap": {"p_now": [0.1, 0.2], "p_future": [0.3, 0.4], "vad": [0.5, 0.6]},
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
        assert server._current._partial_thread is None  # pytest guard
        _set_session_partial("今日の予定を確認して", prev="明日の会議について話すね")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C6"
        assert bc["text"] == server.BC_TEXTS["C6"]
        assert bc["clip"] == "/clips/C6.wav"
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
        assert bc["code"] == "C6"
        assert bc["bc_source"] == "text"
        msgs = _drain_until_idle(ws)
    bcs = [m for m in msgs if m.get("type") == "bc"]
    assert bcs == []
    assert len(model.calls) == 2


def test_text_bc_low_confidence_falls_back_to_acoustic(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "empathy", "prob": 0.3, "complete": 0.2, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C7"
        assert bc["bc_source"] == "acoustic"
        assert bc["text_class"] == "empathy"
        assert bc["text_prob"] == pytest.approx(0.3)
        _drain_until_idle(ws)


def test_text_bc_missing_partial_text_falls_back_to_acoustic(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "empathy", "prob": 0.9, "complete": 0.9, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C7"
        assert bc["bc_source"] == "acoustic"
        assert "text_class" not in bc
        _drain_until_idle(ws)
    assert model.calls == []


def test_text_bc_stale_partial_text_falls_back_to_acoustic(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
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
        assert bc["code"] == "C7"
        assert bc["bc_source"] == "acoustic"
        assert "text_class" not in bc
        _drain_until_idle(ws)
    assert model.calls == []


def test_text_bc_classify_exception_falls_back_to_acoustic(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}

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
        assert bc["code"] == "C7"
        assert bc["bc_source"] == "acoustic"
        assert "text_class" not in bc
        _drain_until_idle(ws)


def test_session_clear_partial_resets_buffer_and_text(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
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
    (tmp_path / "C6.wav").unlink()
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "empathy", "prob": 0.9, "complete": 0.9, "scores": {}})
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
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    monkeypatch.setattr(server, "create_text_bc_model", lambda: None)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C7"
        assert bc["bc_source"] == "acoustic"
        assert "acoustic_code" not in bc
        _drain_until_idle(ws)


def test_text_bc_unknown_class_falls_back_to_acoustic(monkeypatch, tmp_path):
    engine = _setup(monkeypatch, tmp_path)
    engine.infos_by_feed = {1: [dict(BC_INFO, predicted_code="C7")]}
    monkeypatch.setenv("BC_TEXT", "1")
    model = FakeTextBcModel({"class": "mystery", "prob": 0.99, "complete": 0.9, "scores": {}})
    monkeypatch.setattr(server, "create_text_bc_model", lambda: model)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        _set_session_partial("今日の予定を確認して")
        ws.send_bytes(_loud())
        bc = ws.receive_json()
        assert bc["type"] == "bc"
        assert bc["code"] == "C7"
        assert bc["bc_source"] == "acoustic"
        _drain_until_idle(ws)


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
        assert bc["type"] == "bc" and bc["code"] == "C6"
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
        assert bc["type"] == "bc" and bc["code"] == "C6"
        _drain_until_idle(ws)
    assert model.calls == [("今の文字起こし", "直前の発話2")]


def test_fresh_partial_text_none_when_not_listening(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        sess = server._current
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
