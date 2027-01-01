import json
import time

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
        assert assistant == [
            {"type": "assistant_text", "text": "やあ。", "seq": 2, "offset": 0}
        ]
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
            {"type": "assistant_text", "text": "やあ。", "seq": 2, "offset": 0},
            {
                "type": "assistant_text",
                "text": "元気？",
                "append": True,
                "seq": 2,
                "offset": len("やあ。"),
            },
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
        assert seen[-1] == {
            "type": "error",
            "message": "応答の生成に失敗した",
            "seq": 3,
            "offset": 0,
        }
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


def test_text_input_turn_without_start(monkeypatch):
    _setup(monkeypatch)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "text_input", "text": "こんにちは"})
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg.get("type") == "say":
                break
        assert msg["text"]
        assert isinstance(msg["gen"], int)
        assert set(msg["timings"]) == {
            "vad_silence_ms",
            "stt_ms",
            "llm_ms",
            "tts_ms",
            "total_ms",
            "first_audio_ms",
        }
        types = [(m.get("type"), m.get("value")) for m in seen]
        assert ("state", "thinking") in types
        assert not any(m.get("type") == "flush" for m in seen)
        assert any(m.get("type") == "user_text" and m.get("text") == "こんにちは" for m in seen)
        assert any(m.get("type") == "assistant_text" for m in seen)
        assert ("state", "speaking") in types
        ws.send_json({"type": "playback_done", "gen": msg["gen"]})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "state", "value": "idle"}


def test_text_input_applies_acting_tags_only_to_tts(monkeypatch, tmp_path):
    _setup(monkeypatch)
    monkeypatch.setattr(server, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(server, "_tts", None)
    monkeypatch.setattr(server, "_tts_current_backend", None)
    monkeypatch.setattr(server, "_active_tts_backend_id", lambda: "irodori-v5")

    class FakeTagger:
        def __init__(self):
            self.calls = []

        def tag(self, text, context=""):
            self.calls.append((text, context))
            return "[excited]" + text

    tagger = FakeTagger()
    monkeypatch.setattr(server, "acting_available", lambda: True)
    monkeypatch.setattr(server, "get_acting_tagger", lambda: tagger)
    synth_texts = []

    def fake_synth(text):
        synth_texts.append(text)
        return server.AUDIO_DIR / "test_say.wav"

    monkeypatch.setattr(server, "synthesize_speech", fake_synth)
    monkeypatch.setattr(server, "generate_reply_stream", lambda history, text: iter(["やあ。", "元気？"]))
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "text_input", "text": "こんにちは"})
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg.get("type") == "say" and len([m for m in seen if m.get("type") == "say"]) == 2:
                break
        says = [m for m in seen if m.get("type") == "say"]
        assert [m["text"] for m in says] == ["やあ。", "元気？"]
        assert synth_texts == ["[excited]やあ。", "[excited]元気？"]
        assert tagger.calls == [("やあ。", "こんにちは"), ("元気？", "やあ。")]
        assistant = "".join(m["text"] for m in seen if m.get("type") == "assistant_text")
        assert assistant == "やあ。元気？"
        ws.send_json({"type": "playback_done", "gen": says[-1]["gen"]})
        ws.receive_json()
        ws.send_json({"type": "stop"})
        ws.receive_json()


def test_text_input_strips_llm_acting_tags_from_display_but_keeps_for_tts(monkeypatch, tmp_path):
    _setup(monkeypatch)
    monkeypatch.setattr(server, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(server, "_tts", None)
    monkeypatch.setattr(server, "_tts_current_backend", None)
    monkeypatch.setattr(server, "_active_tts_backend_id", lambda: "irodori-v5")

    class FakeTagger:
        def __init__(self):
            self.calls = []

        def tag(self, text, context=""):
            self.calls.append((text, context))
            return "[excited]" + text

    tagger = FakeTagger()
    monkeypatch.setattr(server, "acting_available", lambda: True)
    monkeypatch.setattr(server, "get_acting_tagger", lambda: tagger)
    synth_texts = []

    def fake_synth(text):
        synth_texts.append(text)
        return server.AUDIO_DIR / "test_say.wav"

    monkeypatch.setattr(server, "synthesize_speech", fake_synth)
    monkeypatch.setattr(
        server,
        "generate_reply_stream",
        lambda history, text: iter(["[amused] 演技タグのテストだって？", "[amused] ", "元気？"]),
    )
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "text_input", "text": "こんにちは"})
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg.get("type") == "say" and len([m for m in seen if m.get("type") == "say"]) == 2:
                break
        says = [m for m in seen if m.get("type") == "say"]
        assert [m["text"] for m in says] == ["演技タグのテストだって？", "元気？"]
        assert synth_texts == ["[amused] 演技タグのテストだって？", "[amused] 元気？"]
        assert tagger.calls == []
        assistant = "".join(m["text"] for m in seen if m.get("type") == "assistant_text")
        assert assistant == "演技タグのテストだって？元気？"
        assert "[amused]" not in assistant
        sess = server._current
        assert sess is not None
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with sess._state_lock:
                if sess.history:
                    break
            time.sleep(0.02)
        with sess._state_lock:
            assistant_entries = [m["content"] for m in sess.history if m.get("role") == "assistant"]
        assert assistant_entries == ["演技タグのテストだって？元気？"]
        assert "[amused]" not in "".join(m["text"] for m in sess.conversation_log if m.get("kind") == "assistant")
        ws.send_json({"type": "playback_done", "gen": says[-1]["gen"]})
        ws.receive_json()
        ws.send_json({"type": "stop"})
        ws.receive_json()


def test_text_input_ignores_empty_and_invalid(monkeypatch):
    import time

    _setup(monkeypatch)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "text_input", "text": "   "})
        ws.send_json({"type": "text_input", "text": 123})
        ws.send_json({"type": "text_input", "text": "x" * 4001})
        time.sleep(0.2)
        sess = server._current
        assert sess is not None
        assert sess.get_state() == "idle"
        ws.send_json({"type": "text_input", "text": "こんにちは"})
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg.get("type") == "say":
                break
        types = [(m.get("type"), m.get("value")) for m in seen]
        assert ("state", "thinking") in types
        assert any(m.get("type") == "user_text" and m.get("text") == "こんにちは" for m in seen)
        ws.send_json({"type": "stop"})
        while True:
            if ws.receive_json() == {"type": "state", "value": "idle"}:
                break


def test_text_input_while_speaking_flushes_and_supersedes(monkeypatch):
    import threading
    import time

    _setup(monkeypatch)
    release = threading.Event()

    def fake_stream(history, text):
        if text == "一回目":
            yield "やあ。"
            release.wait(3.0)
            yield "元気？"
        else:
            yield "どうも。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "text_input", "text": "一回目"})
        first = []
        while True:
            msg = ws.receive_json()
            first.append(msg)
            if msg.get("type") == "say":
                break
        assert msg["text"] == "やあ。"
        gen1 = msg["gen"]

        ws.send_json({"type": "text_input", "text": "二回目"})
        m1 = ws.receive_json()
        m2 = ws.receive_json()
        assert m1.get("type") == "flush" and not m1.get("silent")
        assert m2 == {"type": "state", "value": "thinking"}
        release.set()

        rest = []
        while True:
            msg = ws.receive_json()
            rest.append(msg)
            if msg.get("type") == "say":
                break
        assert msg["text"] == "どうも。"
        assert msg["gen"] != gen1
        types = [(m.get("type"), m.get("value")) for m in rest]
        assert ("state", "thinking") in [(m.get("type"), m.get("value")) for m in first + rest]
        assert any(m.get("type") == "user_text" and m.get("text") == "二回目" for m in rest)
        assert ("state", "speaking") in types

        time.sleep(0.15)
        sess = server._current
        assert sess is not None
        with sess._state_lock:
            hist = list(sess.history)
        assert hist[-2:] == [
            {"role": "user", "content": "二回目"},
            {"role": "assistant", "content": "どうも。"},
        ]
        assert not any("元気？" in str(m.get("content", "")) for m in hist)
        says = [m for m in first + rest if m.get("type") == "say"]
        assert [m["text"] for m in says] == ["やあ。", "どうも。"]
        assert all(m["gen"] == gen1 for m in says[:1])
        assert all(m["gen"] != gen1 for m in says[1:])

        ws.send_json({"type": "stop"})
        while True:
            if ws.receive_json() == {"type": "state", "value": "idle"}:
                break


def test_mic_frames_ignored_without_capturing(monkeypatch):
    import threading
    import time

    _setup(monkeypatch)
    calls = []

    def fake_transcribe(audio):
        calls.append(1)
        return "こんにちは"

    monkeypatch.setattr(server, "transcribe", fake_transcribe)
    release = threading.Event()

    def fake_stream(history, text):
        release.wait(3.0)
        yield "やあ。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    loud = float32_to_pcm16(np.full(640, 0.2, dtype=np.float32))
    silence = float32_to_pcm16(np.zeros(640, dtype=np.float32))
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "text_input", "text": "こんにちは"})
        assert ws.receive_json() == {"type": "state", "value": "thinking"}
        for _ in range(10):
            ws.send_bytes(loud)
        for _ in range(21):
            ws.send_bytes(silence)
        time.sleep(0.2)
        assert calls == []

        release.set()
        say = None
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "say":
                say = msg
                break
        ws.send_json({"type": "playback_done", "gen": say["gen"]})
        while True:
            if ws.receive_json() == {"type": "state", "value": "listening"}:
                break
        for _ in range(10):
            ws.send_bytes(loud)
        for _ in range(21):
            ws.send_bytes(silence)
        time.sleep(0.3)
        assert calls == []
        sess = server._current
        assert sess is not None
        assert sess.get_state() != "thinking"
        ws.send_json({"type": "stop"})
        while True:
            if ws.receive_json() == {"type": "state", "value": "idle"}:
                break


def test_playback_done_stale_gen_ignored(monkeypatch):
    import time

    _setup(monkeypatch)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "text_input", "text": "こんにちは"})
        say = None
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "say":
                say = msg
                break
        n = say["gen"]
        ws.send_json({"type": "playback_done", "gen": n + 999})
        time.sleep(0.1)
        sess = server._current
        assert sess is not None
        assert sess.get_state() == "speaking"
        ws.send_json({"type": "playback_done", "gen": n})
        assert ws.receive_json() == {"type": "state", "value": "listening"}
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "state", "value": "idle"}


def test_text_input_while_listening_sends_silent_flush(monkeypatch):
    _setup(monkeypatch)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "text_input", "text": "一回目"})
        first = None
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "say":
                first = msg
                break
        ws.send_json({"type": "playback_done", "gen": first["gen"]})
        assert ws.receive_json() == {"type": "state", "value": "listening"}

        ws.send_json({"type": "text_input", "text": "二回目"})
        m1 = ws.receive_json()
        m2 = ws.receive_json()
        assert m1.get("type") == "flush" and m1.get("silent")
        assert m1["silent"] is True
        assert m2 == {"type": "state", "value": "thinking"}

        second = None
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "say":
                second = msg
                break
        assert second["text"]
        assert second["url"] == "/audio/test_say.wav"
        assert isinstance(second["gen"], int)
        assert second["gen"] != first["gen"]
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "flush", "silent": True}
        assert ws.receive_json() == {"type": "state", "value": "idle"}


def _wait_client_count(n, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        sess = server._current
        if sess is not None and sess.client_count() >= n:
            return sess
        time.sleep(0.01)
    raise AssertionError(f"expected {n} clients")


def _collect_until(ws, kind):
    seen = []
    while True:
        msg = ws.receive_json()
        seen.append(msg)
        if msg.get("type") == kind:
            return seen


def test_second_client_shares_session_and_receives_broadcast(monkeypatch):
    _setup(monkeypatch)

    def fake_stream(history, text):
        yield "やあ。元気？"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws1:
        with client.websocket_connect("/ws") as ws2:
            sess = _wait_client_count(2)
            ws1.send_json({"type": "start"})
            assert ws1.receive_json() == {"type": "state", "value": "listening"}
            assert ws2.receive_json() == {"type": "state", "value": "listening"}
            ws1.send_json({"type": "text_input", "text": "こんにちは"})
            seen1 = _collect_until(ws1, "say")
            seen2 = _collect_until(ws2, "say")
            for seen in (seen1, seen2):
                types = [m.get("type") for m in seen]
                assert "user_text" in types
                assert "assistant_text" in types
                assert any(
                    m.get("type") == "user_text" and m.get("text") == "こんにちは"
                    for m in seen
                )
            say1 = seen1[-1]
            say2 = seen2[-1]
            assert say1["url"] == say2["url"]
            assert say1["gen"] == say2["gen"]
            ws2.send_json({"type": "playback_done", "gen": say1["gen"]})
            ws1.send_json({"type": "playback_done", "gen": say1["gen"]})
            assert ws1.receive_json() == {"type": "state", "value": "listening"}
            assert ws2.receive_json() == {"type": "state", "value": "listening"}
            ws1.send_json({"type": "stop"})
            assert ws1.receive_json() == {"type": "state", "value": "idle"}
            assert ws2.receive_json() == {"type": "state", "value": "idle"}
            assert server._current is sess


def test_capture_handover_revokes_previous_owner(monkeypatch):
    _setup(monkeypatch)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws1:
        with client.websocket_connect("/ws") as ws2:
            _wait_client_count(2)
            ws1.send_json({"type": "start"})
            assert ws1.receive_json() == {"type": "state", "value": "listening"}
            assert ws2.receive_json() == {"type": "state", "value": "listening"}
            ws2.send_json({"type": "start"})
            assert ws1.receive_json() == {"type": "capture_revoked"}
            ws1.send_json({"type": "stop"})
            ws2.send_json({"type": "stop"})
            assert ws2.receive_json() == {"type": "state", "value": "idle"}
            assert ws1.receive_json() == {"type": "state", "value": "idle"}
    with client.websocket_connect("/ws") as ws2:
        ws1_cm = client.websocket_connect("/ws")
        ws1 = ws1_cm.__enter__()
        try:
            _wait_client_count(2)
            ws1.send_json({"type": "start"})
            assert ws1.receive_json() == {"type": "state", "value": "listening"}
            assert ws2.receive_json() == {"type": "state", "value": "listening"}
        finally:
            ws1_cm.__exit__(None, None, None)
        assert ws2.receive_json() == {"type": "state", "value": "idle"}


def test_sync_returns_conversation_snapshot_and_persists(monkeypatch, tmp_path):
    _setup(monkeypatch)
    conv_path = tmp_path / "conversation.json"
    monkeypatch.setattr(server, "_conv_store", lambda: conv_path)

    def fake_stream(history, text):
        yield "やあ。"
        yield "元気？"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        _wait_client_count(1)
        ws.send_json({"type": "text_input", "text": "こんにちは"})
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if sum(1 for m in seen if m.get("type") == "say") == 2:
                break
        sess = server._current
        assert sess is not None
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if conv_path.exists():
                try:
                    saved = json.loads(conv_path.read_text(encoding="utf-8"))
                    if len(saved.get("history", [])) >= 2:
                        break
                except Exception:
                    pass
            time.sleep(0.02)
        ws.send_json({"type": "sync"})
        conv = None
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "conversation":
                conv = msg
                break
        assert conv is not None
        expected_log = [
            {"kind": "user", "text": "こんにちは", "seq": 1},
            {"kind": "assistant", "text": "やあ。元気？", "seq": 2},
        ]
        assert conv["log"] == expected_log
        assert isinstance(conv.get("state"), str)
        data = json.loads(conv_path.read_text(encoding="utf-8"))
        assert data["log"] == expected_log
        assert data["history"][-2:] == [
            {"role": "user", "content": "こんにちは"},
            {"role": "assistant", "content": "やあ。元気？"},
        ]
        persisted_history = data["history"]

    deadline = time.time() + 5.0
    while time.time() < deadline and not (sess._closed and server._current is None):
        time.sleep(0.02)
    assert sess._closed is True
    assert server._current is None

    with client.websocket_connect("/ws") as ws2:
        deadline = time.time() + 3.0
        cur = None
        while time.time() < deadline:
            cur = server._current
            if cur is not None and cur.client_count() >= 1:
                break
            time.sleep(0.01)
        assert cur is not None
        assert cur.history == persisted_history
        ws2.send_json({"type": "sync"})
        msg = None
        while True:
            m = ws2.receive_json()
            if m.get("type") == "conversation":
                msg = m
                break
        assert msg["log"] == expected_log


def test_persistence_disabled_under_pytest_by_default(monkeypatch):
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/test_ws_protocol.py::test")
    assert server._conv_store() is None


def test_first_client_close_keeps_broadcast_for_remaining(monkeypatch):
    _setup(monkeypatch)

    def fake_stream(history, text):
        yield "まだ聞こえる？"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    ws1_cm = client.websocket_connect("/ws")
    ws1 = ws1_cm.__enter__()
    try:
        with client.websocket_connect("/ws") as ws2:
            sess = _wait_client_count(2)
            ws1_cm.__exit__(None, None, None)
            ws1 = None
            deadline = time.time() + 3.0
            while time.time() < deadline and sess.client_count() != 1:
                time.sleep(0.02)
            assert sess.client_count() == 1
            ws2.send_json({"type": "text_input", "text": "こんにちは"})
            seen = _collect_until(ws2, "say")
            types = [m.get("type") for m in seen]
            assert "user_text" in types
            assert "assistant_text" in types
            assert seen[-1]["type"] == "say"
    finally:
        if ws1 is not None:
            ws1_cm.__exit__(None, None, None)


def test_stream_seq_offset_and_bc_error_in_snapshot(monkeypatch):
    _setup(monkeypatch)

    def fake_stream(history, text):
        yield "やあ。"
        yield "元気？"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        sess = _wait_client_count(1)
        ws.send_json({"type": "text_input", "text": "こんにちは"})
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if sum(1 for m in seen if m.get("type") == "say") == 2:
                break
        user_msgs = [m for m in seen if m.get("type") == "user_text"]
        assistant_msgs = [m for m in seen if m.get("type") == "assistant_text"]
        assert len(user_msgs) == 1
        assert user_msgs[0]["seq"] == 1
        assert user_msgs[0]["offset"] == 0
        assert len(assistant_msgs) == 2
        assert assistant_msgs[0]["seq"] == 2
        assert assistant_msgs[0]["offset"] == 0
        assert assistant_msgs[1]["seq"] == 2
        assert assistant_msgs[1]["offset"] == len("やあ。")

        sess.emit({"type": "bc", "code": "C1", "name": "うん", "text": "うん"})
        bc_msg = ws.receive_json()
        assert bc_msg["type"] == "bc"
        assert bc_msg["seq"] == 3
        assert bc_msg["offset"] == 0
        sess.emit({"type": "error", "message": "テストエラー"}, log=False)
        err_msg = ws.receive_json()
        assert err_msg["type"] == "error"
        assert err_msg["seq"] == 4
        assert err_msg["offset"] == 0

        ws.send_json({"type": "sync"})
        conv = None
        while True:
            m = ws.receive_json()
            if m.get("type") == "conversation":
                conv = m
                break
        assert conv is not None
        assert conv["log"] == [
            {"kind": "user", "text": "こんにちは", "seq": 1},
            {"kind": "assistant", "text": "やあ。元気？", "seq": 2},
            {"kind": "bc", "text": "（あいづち: うん）", "seq": 3},
            {"kind": "error", "text": "テストエラー", "seq": 4},
        ]


def test_playback_done_waits_for_all_clients(monkeypatch):
    _setup(monkeypatch)

    def fake_stream(history, text):
        yield "やあ。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws1:
        with client.websocket_connect("/ws") as ws2:
            sess = _wait_client_count(2)
            ws1.send_json({"type": "text_input", "text": "こんにちは"})
            seen1 = _collect_until(ws1, "say")
            seen2 = _collect_until(ws2, "say")
            say1 = seen1[-1]
            say2 = seen2[-1]
            assert say1["gen"] == say2["gen"]
            ws2.send_json({"type": "playback_done", "gen": say1["gen"]})
            time.sleep(0.15)
            assert sess.get_state() == "speaking"
            ws1.send_json({"type": "playback_done", "gen": say1["gen"]})
            assert ws1.receive_json() == {"type": "state", "value": "listening"}
            assert ws2.receive_json() == {"type": "state", "value": "listening"}


def test_detach_of_pending_player_releases_speaking(monkeypatch):
    _setup(monkeypatch)

    def fake_stream(history, text):
        yield "やあ。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    ws1_cm = client.websocket_connect("/ws")
    ws1 = ws1_cm.__enter__()
    try:
        ws1.send_json({"type": "text_input", "text": "こんにちは"})
        seen = _collect_until(ws1, "say")
        assert seen[-1]["type"] == "say"
        with client.websocket_connect("/ws") as ws2:
            sess = _wait_client_count(2)
            assert sess.get_state() == "speaking"
            ws1_cm.__exit__(None, None, None)
            ws1 = None
            assert ws2.receive_json() == {"type": "state", "value": "listening"}
            assert sess.get_state() == "listening"
    finally:
        if ws1 is not None:
            ws1_cm.__exit__(None, None, None)


def test_start_while_speaking_flushes_and_revokes_capture(monkeypatch):
    _setup(monkeypatch)

    def fake_stream(history, text):
        yield "やあ。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws1:
        with client.websocket_connect("/ws") as ws2:
            _wait_client_count(2)
            ws1.send_json({"type": "start"})
            assert ws1.receive_json() == {"type": "state", "value": "listening"}
            assert ws2.receive_json() == {"type": "state", "value": "listening"}
            ws1.send_json({"type": "text_input", "text": "こんにちは"})
            _collect_until(ws1, "say")
            _collect_until(ws2, "say")
            ws2.send_json({"type": "start"})
            assert ws1.receive_json() == {"type": "capture_revoked"}
            assert ws1.receive_json() == {"type": "flush"}
            assert ws1.receive_json() == {"type": "state", "value": "listening"}
            assert ws2.receive_json() == {"type": "flush"}
            assert ws2.receive_json() == {"type": "state", "value": "listening"}


def test_owner_stop_while_speaking_flushes_all_clients(monkeypatch):
    _setup(monkeypatch)

    def fake_stream(history, text):
        yield "やあ。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws1:
        with client.websocket_connect("/ws") as ws2:
            _wait_client_count(2)
            ws1.send_json({"type": "start"})
            assert ws1.receive_json() == {"type": "state", "value": "listening"}
            assert ws2.receive_json() == {"type": "state", "value": "listening"}
            ws1.send_json({"type": "text_input", "text": "こんにちは"})
            _collect_until(ws1, "say")
            _collect_until(ws2, "say")
            ws1.send_json({"type": "stop"})
            assert ws1.receive_json() == {"type": "flush", "silent": True}
            assert ws2.receive_json() == {"type": "flush", "silent": True}
            assert ws1.receive_json() == {"type": "state", "value": "idle"}
            assert ws2.receive_json() == {"type": "state", "value": "idle"}


def test_owner_disconnect_while_speaking_flushes_remaining(monkeypatch):
    _setup(monkeypatch)

    def fake_stream(history, text):
        yield "やあ。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws2:
        ws1_cm = client.websocket_connect("/ws")
        ws1 = ws1_cm.__enter__()
        try:
            _wait_client_count(2)
            ws1.send_json({"type": "start"})
            assert ws1.receive_json() == {"type": "state", "value": "listening"}
            assert ws2.receive_json() == {"type": "state", "value": "listening"}
            ws1.send_json({"type": "text_input", "text": "こんにちは"})
            _collect_until(ws1, "say")
            _collect_until(ws2, "say")
            ws1_cm.__exit__(None, None, None)
            ws1 = None
            assert ws2.receive_json() == {"type": "flush", "silent": True}
            assert ws2.receive_json() == {"type": "state", "value": "idle"}
        finally:
            if ws1 is not None:
                ws1_cm.__exit__(None, None, None)


def test_emit_serializes_seq_and_dispatch_order(monkeypatch):
    import threading

    monkeypatch.setattr(server, "_conv_store", lambda: None)
    sess = server.Session()
    sink = []

    class StubConn:
        def __init__(self, cid):
            self.id = cid
            self.loop = self
            self.q = self

        def is_closed(self):
            return False

        def call_soon_threadsafe(self, fn, arg):
            fn(arg)

        def put_nowait(self, msg):
            sink.append((msg.get("type"), msg.get("seq")))

    with sess._clients_lock:
        sess.clients[1] = StubConn(1)
    orig_record = sess._record_conversation_event

    def slow_record(msg):
        res = orig_record(msg)
        time.sleep(0.001)
        return res

    sess._record_conversation_event = slow_record
    barrier = threading.Barrier(2)

    def worker(kind):
        barrier.wait()
        for i in range(50):
            if kind == "bc":
                sess.emit({"type": "bc", "text": f"bc{i}", "code": "C1"}, log=False)
            else:
                sess.emit({"type": "error", "message": f"err{i}"}, log=False)

    threads = [
        threading.Thread(target=worker, args=("bc",)),
        threading.Thread(target=worker, args=("error",)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(sink) == 100
    assert [seq for _, seq in sink] == list(range(1, 101))


def test_playback_done_after_peer_disconnect_releases(monkeypatch):
    _setup(monkeypatch)

    def fake_stream(history, text):
        yield "やあ。"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws1:
        ws2_cm = client.websocket_connect("/ws")
        ws2 = ws2_cm.__enter__()
        try:
            sess = _wait_client_count(2)
            ws1.send_json({"type": "text_input", "text": "こんにちは"})
            seen1 = _collect_until(ws1, "say")
            seen2 = _collect_until(ws2, "say")
            say = seen1[-1]
            assert seen2[-1]["gen"] == say["gen"]
            ws2_cm.__exit__(None, None, None)
            ws2 = None
            deadline = time.time() + 3.0
            while time.time() < deadline and sess.client_count() != 1:
                time.sleep(0.02)
            assert sess.get_state() == "speaking"
            ws1.send_json({"type": "playback_done", "gen": say["gen"]})
            assert ws1.receive_json() == {"type": "state", "value": "listening"}
            assert sess.get_state() == "listening"
        finally:
            if ws2 is not None:
                ws2_cm.__exit__(None, None, None)


def test_second_say_same_gen_tracks_new_client(monkeypatch):
    import threading

    _setup(monkeypatch)
    release = threading.Event()

    def fake_stream(history, text):
        yield "やあ。"
        release.wait(3.0)
        yield "元気？"

    monkeypatch.setattr(server, "generate_reply_stream", fake_stream)
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws1:
        ws1.send_json({"type": "text_input", "text": "こんにちは"})
        first = _collect_until(ws1, "say")
        gen = first[-1]["gen"]
        with client.websocket_connect("/ws") as ws2:
            sess = _wait_client_count(2)
            release.set()
            rest1 = _collect_until(ws1, "say")
            assert rest1[-1].get("gen") == gen
            seen2 = _collect_until(ws2, "say")
            assert seen2[-1].get("gen") == gen
            assert seen2[-1].get("text") == "元気？"
            ws1.send_json({"type": "playback_done", "gen": gen})
            time.sleep(0.15)
            assert sess.get_state() == "speaking"
            ws2.send_json({"type": "playback_done", "gen": gen})
            assert ws2.receive_json() == {"type": "state", "value": "listening"}
            assert ws1.receive_json() == {"type": "state", "value": "listening"}


def test_detach_does_not_prune_client_connected_during_cancel(monkeypatch):
    import asyncio

    monkeypatch.setattr(server, "_conv_store", lambda: None)
    sess = server.Session()

    class StubConn:
        def __init__(self, cid):
            self.id = cid
            self.loop = self
            self.q = self
            self.sender_task = None
            self.sent = []

        def is_closed(self):
            return False

        def call_soon_threadsafe(self, fn, arg):
            fn(arg)

        def put_nowait(self, msg):
            self.sent.append(msg)

    class SlowCancel:
        def __init__(self):
            self.cancel_called = False
            self.release = None

        def cancel(self):
            self.cancel_called = True

        def __await__(self):
            return self.release.wait().__await__()

    a = StubConn(1)
    b = StubConn(2)
    c = StubConn(3)
    slow = SlowCancel()
    b.sender_task = slow
    with sess._clients_lock:
        sess.clients[1] = a
        sess.clients[2] = b
    with sess._state_lock:
        sess.state = "speaking"
        sess._gen = 1
    sess.emit(
        {"type": "say", "gen": 1, "url": "/audio/x.wav", "text": "やあ。"},
        log=False,
    )
    for conn in (a, b, c):
        conn.sent.clear()

    async def scenario():
        slow.release = asyncio.Event()
        task = asyncio.create_task(sess.detach(2))
        for _ in range(100):
            if slow.cancel_called:
                break
            await asyncio.sleep(0)
        assert slow.cancel_called
        with sess._clients_lock:
            sess.clients[3] = c
        sess.emit(
            {"type": "say", "gen": 1, "url": "/audio/x.wav", "text": "やあ。"},
            log=False,
        )
        for conn in (a, c):
            conn.sent.clear()
        slow.release.set()
        await task
        assert sess.get_state() == "speaking"
        assert sess._playback_pending.get(1) == {1, 3}
        sess._handle_json(json.dumps({"type": "playback_done", "gen": 1}), 1)
        assert sess.get_state() == "speaking"
        assert not [m for m in c.sent if m.get("type") == "state"]
        sess._handle_json(json.dumps({"type": "playback_done", "gen": 1}), 3)
        assert sess.get_state() == "listening"
        assert {"type": "state", "value": "listening"} in c.sent
        assert {"type": "state", "value": "listening"} in a.sent

    asyncio.run(scenario())


def _run_tagged_llm_turn(monkeypatch, tmp_path, backend, settings):
    _setup(monkeypatch)
    sp = tmp_path / "settings.json"
    if settings is not None:
        sp.write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(server, "SETTINGS_PATH", sp)
    monkeypatch.setattr(server, "_tts", None)
    monkeypatch.setattr(server, "_tts_current_backend", None)
    monkeypatch.setattr(server, "_active_tts_backend_id", lambda: backend)
    monkeypatch.setattr(server, "acting_available", lambda: True)

    class FakeTagger:
        def __init__(self):
            self.calls = []

        def tag(self, text, context=""):
            self.calls.append((text, context))
            return "[excited]" + text

    tagger = FakeTagger()
    monkeypatch.setattr(server, "get_acting_tagger", lambda: tagger)
    synth_texts = []

    def fake_synth(text):
        synth_texts.append(text)
        return server.AUDIO_DIR / "test_say.wav"

    monkeypatch.setattr(server, "synthesize_speech", fake_synth)
    monkeypatch.setattr(
        server,
        "generate_reply_stream",
        lambda history, text: iter(["[amused] やあ。"]),
    )
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "text_input", "text": "こんにちは"})
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg)
            if msg.get("type") == "say":
                break
        assert synth_texts == ["やあ。"]
        assert "[amused]" not in synth_texts[0]
        displayed = "".join(m["text"] for m in seen if m.get("type") == "assistant_text")
        assert displayed == "やあ。"
        say = [m for m in seen if m.get("type") == "say"][0]
        ws.send_json({"type": "playback_done", "gen": say["gen"]})
        ws.receive_json()
        ws.send_json({"type": "stop"})
        ws.receive_json()


def test_llm_tags_not_passed_to_tts_when_acting_off(monkeypatch, tmp_path):
    _run_tagged_llm_turn(monkeypatch, tmp_path, "irodori-v5", {"acting_tags": False})


def test_llm_tags_not_passed_to_tts_on_unsupported_backend(monkeypatch, tmp_path):
    _run_tagged_llm_turn(monkeypatch, tmp_path, "chibi-tts", None)


def test_tag_only_stream_reports_error_and_returns_listening(monkeypatch, tmp_path):
    _setup(monkeypatch)
    monkeypatch.setattr(server, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(server, "generate_reply_stream", lambda history, text: iter(["[amused]"]))
    client = TestClient(server.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "text_input", "text": "こんにちは"})
        seen = []
        for _ in range(20):
            msg = ws.receive_json()
            seen.append(msg)
            if msg.get("type") == "state" and msg.get("value") == "listening":
                break
        assert not any(m.get("type") == "say" for m in seen)
        assert any(m.get("type") == "error" for m in seen)
        assert any(m.get("type") == "state" and m.get("value") == "listening" for m in seen)
        ws.send_json({"type": "stop"})
        ws.receive_json()
