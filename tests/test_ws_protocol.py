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
