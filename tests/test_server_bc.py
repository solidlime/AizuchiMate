import asyncio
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
    for i in range(1, 5):
        (tmp_path / f"T{i}.wav").write_bytes(b"RIFFxxxx")
    monkeypatch.setenv("AIZUCHI_NOUS_JSON", str(tmp_path / "no-nous.json"))
    monkeypatch.setenv("THINK_FILLER_DELAYS", "")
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


def test_thinking_filler_emits_on_schedule(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("THINK_FILLER_DELAYS", "0.05,0.1")
    release = threading.Event()

    def slow_reply(history, text):
        release.wait(3.0)
        return "やあ。"

    monkeypatch.setattr(server, "generate_reply", slow_reply)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        fillers = []
        while len(fillers) < 2:
            msg = ws.receive_json()
            if msg.get("type") == "filler":
                assert msg["url"] in {f"/clips/T{i}.wav" for i in range(1, 5)}
                assert isinstance(msg.get("text"), str) and msg["text"]
                fillers.append(msg)
        release.set()
        _drain_until_idle(ws)


def test_fast_reply_has_no_late_filler(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("THINK_FILLER_DELAYS", "0.5,1.0")
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg.get("type") == "say":
                break
        assert not [m for m in seen if m.get("type") == "filler"]


def test_thinking_filler_disabled_when_delays_empty(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("THINK_FILLER_DELAYS", "")

    def slow_reply(history, text):
        time.sleep(0.25)
        return "やあ。"

    monkeypatch.setattr(server, "generate_reply", slow_reply)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _start(ws)
        for _ in range(3):
            ws.send_bytes(_loud())
        for _ in range(3):
            ws.send_bytes(_zero())
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg.get("type") == "say":
                break
        assert not [m for m in seen if m.get("type") == "filler"]


def test_bargein_during_speaking_flushes_and_processes_new_turn(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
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
