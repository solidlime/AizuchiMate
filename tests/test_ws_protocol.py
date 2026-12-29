import numpy as np
from fastapi.testclient import TestClient
import server
from aizuchi.audio import float32_to_pcm16


class FakeBcEngine:
    def feed(self, samples):
        pass

    def poll(self):
        return []

    def close(self):
        pass


def _setup(monkeypatch):
    monkeypatch.setattr(server, "create_bc_engine", lambda: FakeBcEngine())
    monkeypatch.setattr(server, "transcribe", lambda audio: "こんにちは")
    monkeypatch.setattr(server, "generate_reply", lambda history, text: "やあ、元気？今日もいい天気だね。")
    monkeypatch.setattr(
        server,
        "synthesize_speech",
        lambda text: server.AUDIO_DIR / "test_say.wav",
    )


def test_ws_state_transitions(monkeypatch):
    _setup(monkeypatch)
    client = TestClient(server.app)
    loud = float32_to_pcm16(np.full(640, 0.2, dtype=np.float32))
    silence = float32_to_pcm16(np.zeros(640, dtype=np.float32))
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}

        for _ in range(10):
            ws.send_bytes(loud)
        for _ in range(21):
            ws.send_bytes(silence)

        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg.get("type") == "say":
                break
        types = [(m.get("type"), m.get("value")) for m in seen]
        assert ("state", "thinking") in types
        assert ("user_text", None) in types
        assert ("assistant_text", None) in types
        assert ("state", "speaking") in types
        assert types[-1] == ("say", None)
        assert seen[-1]["url"] == "/audio/test_say.wav"
        assert seen[-1]["text"]

        ws.send_json({"type": "playback_done"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}

        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "state", "value": "idle"}


def test_assistant_streaming_sentence_by_sentence(monkeypatch):
    import threading
    import time

    _setup(monkeypatch)
    release_second = threading.Event()

    def fake_stream(history, text):
        yield "やあ。"
        release_second.wait(3.0)
        yield "元気？"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    loud = float32_to_pcm16(np.full(640, 0.2, dtype=np.float32))
    silence = float32_to_pcm16(np.zeros(640, dtype=np.float32))
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        for _ in range(10):
            ws.send_bytes(loud)
        for _ in range(21):
            ws.send_bytes(silence)

        first = []
        while True:
            msg = ws.receive_json()
            first.append(msg)
            if msg.get("type") == "say":
                break
        assert not release_second.is_set()
        says = [m for m in first if m.get("type") == "say"]
        assert [m["text"] for m in says] == ["やあ。"]
        assert set(says[0]["timings"]) == {
            "vad_silence_ms",
            "stt_ms",
            "llm_ms",
            "tts_ms",
            "total_ms",
            "first_audio_ms",
        }
        assert says[0]["timings"]["total_ms"] >= 0
        assistant = [m for m in first if m.get("type") == "assistant_text"]
        assert assistant == [{"type": "assistant_text", "text": "やあ。"}]
        kinds = [(m.get("type"), m.get("value")) for m in first]
        assert kinds.index(("state", "speaking")) > kinds.index(("assistant_text", None))
        assert kinds.index(("state", "speaking")) < kinds.index(("say", None))

        release_second.set()
        rest = []
        while True:
            msg = ws.receive_json()
            rest.append(msg)
            if msg.get("type") == "say":
                break
        msgs = first + rest
        says = [m for m in msgs if m.get("type") == "say"]
        assert [m["text"] for m in says] == ["やあ。", "元気？"]
        assert set(says[1]["timings"]) == {"tts_ms"}
        assert says[1]["timings"]["tts_ms"] >= 0
        assistant = [m for m in msgs if m.get("type") == "assistant_text"]
        assert assistant == [
            {"type": "assistant_text", "text": "やあ。"},
            {"type": "assistant_text", "text": "元気？", "append": True},
        ]

        sess = server._current
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with sess._state_lock:
                if len(sess.history) >= 2:
                    break
            time.sleep(0.02)
        with sess._state_lock:
            hist = list(sess.history)
        assert hist[-2:] == [
            {"role": "user", "content": "こんにちは"},
            {"role": "assistant", "content": "やあ。元気？"},
        ]


def test_stream_stop_during_second_tts_does_not_record_unspoken_history(monkeypatch):
    import threading
    import time

    _setup(monkeypatch)
    second_entered = threading.Event()
    release_second = threading.Event()
    synth_calls = []

    def fake_stream(history, text):
        yield "やあ。"
        yield "元気？"

    def slow_synth(text):
        synth_calls.append(text)
        if text == "元気？":
            second_entered.set()
            release_second.wait(3.0)
        return server.AUDIO_DIR / "test_say.wav"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    monkeypatch.setattr(server, "synthesize_speech", slow_synth)
    client = TestClient(server.app)
    loud = float32_to_pcm16(np.full(640, 0.2, dtype=np.float32))
    silence = float32_to_pcm16(np.zeros(640, dtype=np.float32))
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        for _ in range(10):
            ws.send_bytes(loud)
        for _ in range(21):
            ws.send_bytes(silence)
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "say":
                break
        assert msg["text"] == "やあ。"
        assert second_entered.wait(2.0)
        ws.send_json({"type": "stop"})
        while True:
            m2 = ws.receive_json()
            if m2 == {"type": "state", "value": "idle"}:
                break
        release_second.set()
        time.sleep(0.2)
        sess = server._current
        with sess._state_lock:
            hist = list(sess.history)
            state = sess.state
    assert synth_calls == ["やあ。", "元気？"]
    assert state == "idle"
    assert hist == []


def test_stream_tts_failure_emits_error_after_first_say(monkeypatch):
    _setup(monkeypatch)

    def fake_stream(history, text):
        yield "やあ。"
        yield "元気？"

    def flaky_synth(text):
        if text == "元気？":
            raise RuntimeError("tts failed")
        return server.AUDIO_DIR / "test_say.wav"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    monkeypatch.setattr(server, "synthesize_speech", flaky_synth)
    client = TestClient(server.app)
    loud = float32_to_pcm16(np.full(640, 0.2, dtype=np.float32))
    silence = float32_to_pcm16(np.zeros(640, dtype=np.float32))
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        for _ in range(10):
            ws.send_bytes(loud)
        for _ in range(21):
            ws.send_bytes(silence)
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg.get("type") == "error":
                break
        assert [m["text"] for m in seen if m.get("type") == "say"] == ["やあ。"]
        assert seen[-1] == {"type": "error", "message": "応答の生成に失敗した"}
        assert ws.receive_json() == {"type": "state", "value": "listening"}


def test_stream_bargein_during_second_tts_does_not_record_unspoken_history(monkeypatch):
    import threading
    import time

    _setup(monkeypatch)
    monkeypatch.setenv("VAD_SILENCE_SEC", "0.08")
    monkeypatch.setenv("BARGEIN_DEADTIME_SEC", "0")
    second_entered = threading.Event()
    release_second = threading.Event()

    def fake_stream(history, text):
        yield "やあ。"
        yield "元気？"

    def slow_synth(text):
        if text == "元気？":
            second_entered.set()
            release_second.wait(3.0)
        return server.AUDIO_DIR / "test_say.wav"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    monkeypatch.setattr(server, "synthesize_speech", slow_synth)
    client = TestClient(server.app)
    loud = float32_to_pcm16(np.full(640, 0.2, dtype=np.float32))
    silence = float32_to_pcm16(np.zeros(640, dtype=np.float32))
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        for _ in range(10):
            ws.send_bytes(loud)
        for _ in range(21):
            ws.send_bytes(silence)
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "say":
                break
        assert msg["text"] == "やあ。"
        assert second_entered.wait(2.0)
        for _ in range(11):
            ws.send_bytes(loud)
        flushed = listening = False
        while not (flushed and listening):
            m = ws.receive_json()
            if m.get("type") == "flush":
                flushed = True
            elif m == {"type": "state", "value": "listening"} and flushed:
                listening = True
        release_second.set()
        time.sleep(0.2)
        sess = server._current
        with sess._state_lock:
            hist = list(sess.history)
    assert not any("元気？" in str(m.get("content", "")) for m in hist)
    assert hist == []
