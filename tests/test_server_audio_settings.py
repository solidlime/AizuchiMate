import asyncio
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import server


class FakeTts:
    def __init__(self, name="fake", fail_warmup=False):
        self.name = name
        self.fail_warmup = fail_warmup
        self.warmed = 0
        self.closed = 0
        self._closing = threading.Event()

    def warmup(self):
        if self.fail_warmup:
            raise RuntimeError("warmup boom")
        self.warmed += 1

    def synth(self, text) -> Path:
        raise AssertionError("not used")

    def close(self):
        self.closed += 1


def _wav_bytes(seconds=1.0, sr=8000):
    t = np.arange(int(seconds * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, 0.1 * np.sin(2 * np.pi * 440.0 * t), sr, format="WAV")
    return buf.getvalue()


def _install_backends(monkeypatch, unavailable=()):
    rows = [
        {"id": "irodori-v5", "label": "Irodori v5", "available": True, "reason": "", "detail": {}},
        {"id": "irodori-cpu", "label": "irodori-cpu", "available": True, "reason": "", "detail": {}},
        {"id": "chibi-tts", "label": "chibi-tts", "available": True, "reason": "", "detail": {}},
        {"id": "stub", "label": "Stub", "available": True, "reason": "", "detail": {}},
    ]
    for row in rows:
        if row["id"] in unavailable:
            row["available"] = False
            row["reason"] = f"{row['id']} missing binary"
    monkeypatch.setattr(server, "list_tts_backends", lambda: [dict(r) for r in rows])
    return rows


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(server, "_tts", None)
    monkeypatch.setattr(server, "_tts_current_backend", None)
    monkeypatch.setattr(server, "_tts_inflight", {})
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    monkeypatch.setenv("AIZUCHI_VOICES_DIR", str(tmp_path / "voices_data"))
    monkeypatch.delenv("TTS_BACKEND", raising=False)
    _install_backends(monkeypatch)
    return TestClient(server.app)


# -- #22 TTS backend -----------------------------------------------------
def test_get_tts_backends_default_env_and_settings_precedence(client, tmp_path, monkeypatch):
    r = client.get("/api/tts/backends")
    assert r.status_code == 200
    data = r.json()
    assert data["active"] == "irodori-v5"
    ids = [b["id"] for b in data["backends"]]
    assert ids == ["irodori-v5", "irodori-cpu", "chibi-tts", "stub"]
    for b in data["backends"]:
        assert {"id", "label", "available", "reason", "detail"} <= set(b)

    monkeypatch.setenv("TTS_BACKEND", "stub")
    assert client.get("/api/tts/backends").json()["active"] == "stub"

    server.SETTINGS_PATH.write_text(json.dumps({"tts_backend": "irodori-cpu"}), encoding="utf-8")
    assert client.get("/api/tts/backends").json()["active"] == "irodori-cpu"

    monkeypatch.setenv("TTS_BACKEND", "irodori-v5")
    _install_backends(monkeypatch, unavailable=("irodori-cpu",))
    assert client.get("/api/tts/backends").json()["active"] == "irodori-v5"


def test_post_tts_backend_swaps_with_warmup_voice_and_persists(client, tmp_path, monkeypatch):
    wav = tmp_path / "nilou.gguf"
    wav.write_bytes(b"GGUF")
    monkeypatch.setattr(
        server.voices,
        "get_active_voice",
        lambda: {"id": "nilou", "label": "ニロウ", "path": str(wav), "available": True},
    )
    created = []
    calls = []

    def fake_get_tts(*args, **kwargs):
        calls.append((args, kwargs))
        t = FakeTts(name=args[0])
        created.append(t)
        return t

    monkeypatch.setattr(server, "get_tts", fake_get_tts)
    old = FakeTts(name="old")
    monkeypatch.setattr(server, "_tts", old)
    server.SETTINGS_PATH.write_text(json.dumps({"assistant_name": "ハル"}), encoding="utf-8")

    r = client.post("/api/tts/backend", json={"backend": "irodori-cpu"})
    assert r.status_code == 200
    assert r.json()["active"] == "irodori-cpu"
    assert calls == [(("irodori-cpu",), {"voice": {"id": "nilou", "path": str(wav)}})]
    new = created[0]
    assert new.warmed == 1
    assert server._tts is new
    assert old.closed == 1 and old._closing.is_set()
    saved = json.loads(server.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert saved == {"assistant_name": "ハル", "tts_backend": "irodori-cpu"}


def test_post_tts_backend_for_chibi_does_not_pass_voice(client, tmp_path, monkeypatch):
    wav = tmp_path / "nilou.gguf"
    wav.write_bytes(b"GGUF")
    monkeypatch.setattr(
        server.voices,
        "get_active_voice",
        lambda: {"id": "nilou", "path": str(wav), "available": True},
    )
    calls = []

    def fake_get_tts(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeTts(name=args[0])

    monkeypatch.setattr(server, "get_tts", fake_get_tts)
    r = client.post("/api/tts/backend", json={"backend": "chibi-tts"})
    assert r.status_code == 200
    assert calls == [(("chibi-tts",), {})]


def test_post_tts_backend_rejects_unknown_unavailable_and_keeps_old(client, monkeypatch):
    _install_backends(monkeypatch, unavailable=("irodori-cpu",))
    old = FakeTts(name="old")
    monkeypatch.setattr(server, "_tts", old)
    called = []
    monkeypatch.setattr(server, "get_tts", lambda *a, **k: called.append((a, k)) or FakeTts())

    r = client.post("/api/tts/backend", json={"backend": "nope"})
    assert r.status_code == 400
    r = client.post("/api/tts/backend", json={"backend": "irodori-cpu"})
    assert r.status_code == 400
    assert "irodori-cpu missing binary" in r.json()["detail"]
    assert called == []
    assert server._tts is old and old.closed == 0
    assert not server.SETTINGS_PATH.exists()


def test_post_tts_backend_warmup_failure_closes_new_and_keeps_old(client, monkeypatch):
    old = FakeTts(name="old")
    monkeypatch.setattr(server, "_tts", old)
    created = []

    def fake_get_tts(*args, **kwargs):
        t = FakeTts(name=args[0], fail_warmup=True)
        created.append(t)
        return t

    monkeypatch.setattr(server, "get_tts", fake_get_tts)
    r = client.post("/api/tts/backend", json={"backend": "stub"})
    assert r.status_code == 502
    assert "warmup" in r.json()["detail"]
    assert created[0].closed == 1
    assert server._tts is old and old.closed == 0
    assert not server.SETTINGS_PATH.exists()


def test_post_tts_backend_shutting_down_does_not_swap(client, monkeypatch):
    ev = threading.Event()
    ev.set()
    monkeypatch.setattr(server, "_shutting_down", ev)
    old = FakeTts(name="old")
    monkeypatch.setattr(server, "_tts", old)
    called = []
    monkeypatch.setattr(server, "get_tts", lambda *a, **k: called.append(1) or FakeTts())
    r = client.post("/api/tts/backend", json={"backend": "stub"})
    assert r.status_code == 503
    assert called == [] and server._tts is old


def test_preload_uses_settings_backend_and_active_voice(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(server, "_tts", None)
    monkeypatch.setattr(server, "_preload_started", False)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    monkeypatch.setenv("AIZUCHI_MAAI_PRELOAD", "0")
    monkeypatch.setenv("AIZUCHI_TTS_PRELOAD", "1")
    monkeypatch.setenv("TTS_BACKEND", "stub")
    monkeypatch.setenv("AIZUCHI_VOICES_DIR", str(tmp_path / "voices_data"))
    _install_backends(monkeypatch)
    server.SETTINGS_PATH.write_text(json.dumps({"tts_backend": "irodori-cpu"}), encoding="utf-8")
    wav = tmp_path / "nilou.gguf"
    wav.write_bytes(b"GGUF")
    monkeypatch.setattr(
        server.voices,
        "get_active_voice",
        lambda: {"id": "nilou", "path": str(wav), "available": True},
    )
    calls = []
    tts = FakeTts(name="new")

    def fake_get_tts(*args, **kwargs):
        calls.append((args, kwargs))
        return tts

    monkeypatch.setattr(server, "get_tts", fake_get_tts)
    server.preload_workers()
    assert calls == [(("irodori-cpu",), {"voice": {"id": "nilou", "path": str(wav)}})]
    assert tts.warmed == 1
    assert server._tts is tts


def test_get_tts_voice_argument_forwarding_and_default(monkeypatch):
    from aizuchi.tts import ChibiTts, IrodoriCpuTts, SpeechCppTts, get_tts

    monkeypatch.setenv("SPEECH_CPP_BIN", "/bin/speech")
    monkeypatch.setenv("IRODORI_CPU_CMD", "irodori-cpu worker {model} --add-voice {voice_name}={voice_spec} --voice {voice_name}")
    for key in ("SPEECH_CPP_VOICE_NAME", "SPEECH_CPP_VOICE_WAV", "IRODORI_CPU_VOICE_NAME", "IRODORI_CPU_VOICE_SPEC"):
        monkeypatch.delenv(key, raising=False)
    speech = get_tts("irodori-v5", voice={"id": "nilou", "path": "C:/voices/nilou.gguf"})
    assert isinstance(speech, SpeechCppTts)
    assert "nilou=C:/voices/nilou.gguf" in speech._cmd
    assert speech._cmd[speech._cmd.index("--voice") + 1] == "nilou"

    default = get_tts("irodori-v5")
    assert isinstance(default, SpeechCppTts)
    assert any(tok.startswith("herta=") for tok in default._cmd)

    cpu = get_tts("irodori-cpu", voice={"id": "nilou", "path": "C:/voices/nilou.gguf"})
    assert isinstance(cpu, IrodoriCpuTts)
    assert "nilou=C:/voices/nilou.gguf" in cpu._cmd

    chibi = get_tts("chibi-tts", voice={"id": "nilou", "path": "C:/voices/nilou.gguf"})
    assert isinstance(chibi, ChibiTts)
    assert (chibi._env or {}).get("CHIBI_TTS_VOICE") == "yamato"


# -- #23 voices ----------------------------------------------------------
def _fake_voice_state(monkeypatch, initial="herta", voices=None):
    state = {
        "active": initial,
        "voices": voices
        or {
            "herta": {"id": "herta", "label": "ヘルタ", "type": "builtin-wav", "path": "/missing/herta.wav", "available": False},
            "nilou": {"id": "nilou", "label": "ニロウ", "type": "gguf", "path": "/tmp/nilou.voice.gguf", "available": True},
        },
    }
    calls = []

    def get_active():
        return dict(state["voices"][state["active"]])

    def set_active(vid):
        calls.append(vid)
        if vid not in state["voices"]:
            raise ValueError(f"不明な音声IDです: {vid}")
        v = state["voices"][vid]
        if v.get("type") != "builtin-wav" and not v.get("available"):
            raise ValueError(f"音声ファイルが見つかりません: {vid}")
        state["active"] = vid
        return dict(v)

    monkeypatch.setattr(server.voices, "get_active_voice", get_active)
    monkeypatch.setattr(server.voices, "set_active_voice", set_active)
    monkeypatch.setattr(server.voices, "list_voices", lambda: [dict(v) for v in state["voices"].values()])
    return state, calls


def test_get_voices_payload_and_chibi_note(client, monkeypatch):
    state, _ = _fake_voice_state(monkeypatch)
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    r = client.get("/api/voices")
    assert r.status_code == 200
    data = r.json()
    assert data["active"] == "herta"
    assert len(data["voices"]) == 2
    assert data["generate_available"] is True
    assert data["generate_reason"] == ""
    assert "note" not in data

    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (False, "speech not found"))
    server.SETTINGS_PATH.write_text(json.dumps({"tts_backend": "chibi-tts"}), encoding="utf-8")
    data = client.get("/api/voices").json()
    assert data["generate_available"] is False
    assert data["generate_reason"] == "speech not found"
    assert "固定音声" in data["note"]


def test_post_voice_active_switches_tts_with_new_voice(client, tmp_path, monkeypatch):
    wav = tmp_path / "nilou.gguf"
    wav.write_bytes(b"GGUF")
    state, set_calls = _fake_voice_state(
        monkeypatch,
        voices={
            "herta": {"id": "herta", "label": "ヘルタ", "type": "builtin-wav", "path": "/missing/herta.wav", "available": False},
            "nilou": {"id": "nilou", "label": "ニロウ", "type": "gguf", "path": str(wav), "available": True},
        },
    )
    monkeypatch.setenv("TTS_BACKEND", "irodori-v5")
    old = FakeTts(name="old")
    monkeypatch.setattr(server, "_tts", old)
    calls = []
    new = FakeTts(name="new")

    def fake_get_tts(*args, **kwargs):
        calls.append((args, kwargs))
        return new

    monkeypatch.setattr(server, "get_tts", fake_get_tts)
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    r = client.post("/api/voices/active", json={"voice_id": "nilou"})
    assert r.status_code == 200
    assert r.json()["active"] == "nilou"
    assert state["active"] == "nilou"
    assert calls == [(("irodori-v5",), {"voice": {"id": "nilou", "path": str(wav)}})]
    assert new.warmed == 1 and server._tts is new
    assert old.closed == 1 and old._closing.is_set()


def test_post_voice_active_failure_rolls_back_voice_and_tts(client, tmp_path, monkeypatch):
    wav = tmp_path / "nilou.gguf"
    wav.write_bytes(b"GGUF")
    state, _ = _fake_voice_state(
        monkeypatch,
        voices={
            "herta": {"id": "herta", "label": "ヘルタ", "type": "builtin-wav", "path": "/missing/herta.wav", "available": False},
            "nilou": {"id": "nilou", "label": "ニロウ", "type": "gguf", "path": str(wav), "available": True},
        },
    )
    monkeypatch.setenv("TTS_BACKEND", "irodori-v5")
    old = FakeTts(name="old")
    monkeypatch.setattr(server, "_tts", old)
    created = []

    def fake_get_tts(*args, **kwargs):
        t = FakeTts(name="new", fail_warmup=True)
        created.append(t)
        return t

    monkeypatch.setattr(server, "get_tts", fake_get_tts)
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    r = client.post("/api/voices/active", json={"voice_id": "nilou"})
    assert r.status_code == 502
    assert state["active"] == "herta"
    assert created[0].closed == 1
    assert server._tts is old and old.closed == 0


def test_post_voice_active_chibi_persists_only(client, monkeypatch):
    state, _ = _fake_voice_state(monkeypatch)
    monkeypatch.setenv("TTS_BACKEND", "chibi-tts")
    old = FakeTts(name="old")
    monkeypatch.setattr(server, "_tts", old)
    called = []
    monkeypatch.setattr(server, "get_tts", lambda *a, **k: called.append(1) or FakeTts())
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    r = client.post("/api/voices/active", json={"voice_id": "nilou"})
    assert r.status_code == 200
    data = r.json()
    assert data["active"] == "nilou"
    assert "固定音声" in data["note"]
    assert called == []
    assert server._tts is old and old.closed == 0
    assert state["active"] == "nilou"


def test_post_voice_active_unknown_is_400(client, monkeypatch):
    _fake_voice_state(monkeypatch)
    monkeypatch.setenv("TTS_BACKEND", "irodori-v5")
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    r = client.post("/api/voices/active", json={"voice_id": "nope"})
    assert r.status_code == 400


def _herta_only():
    return {
        "herta": {"id": "herta", "label": "ヘルタ", "type": "builtin-wav", "path": "/missing/herta.wav", "available": False},
    }


def test_voice_generate_success_raw_bytes_and_temp_cleanup(client, monkeypatch):
    _fake_voice_state(monkeypatch, voices=_herta_only())
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    captured = {}

    def fake_generate(name, paths, *, label=None, replace=False):
        p = paths[0]
        captured["name"] = name
        captured["label"] = label
        captured["replace"] = replace
        captured["bytes"] = p.read_bytes()
        captured["tmp_path"] = p
        return {"id": name, "label": label, "type": "gguf", "path": "/tmp/nilou.voice.gguf", "available": True}

    monkeypatch.setattr(server.voices, "generate_voice", fake_generate)
    wav = _wav_bytes(0.5)
    r = client.post(
        "/api/voices/generate?name=nilou&label=%E3%83%8B%E3%83%AD%E3%82%A6&replace=0",
        content=wav,
        headers={"Content-Type": "audio/wav"},
    )
    assert r.status_code == 201
    data = r.json()
    assert data["voice"]["id"] == "nilou"
    assert data["active"] == "herta"
    assert isinstance(data["voices"], list)
    assert captured["name"] == "nilou"
    assert captured["label"] == "ニロウ"
    assert captured["replace"] is False
    assert captured["bytes"] == wav
    assert not captured["tmp_path"].exists()


def test_voice_generate_empty_and_too_large(client, monkeypatch):
    _fake_voice_state(monkeypatch, voices=_herta_only())
    wav = _wav_bytes(0.5)
    r = client.post("/api/voices/generate?name=nilou", content=b"", headers={"Content-Type": "audio/wav"})
    assert r.status_code == 400

    monkeypatch.setattr(server.voices, "MAX_WAV_BYTES", 8)
    r = client.post("/api/voices/generate?name=nilou", content=wav, headers={"Content-Type": "audio/wav"})
    assert r.status_code == 413


def test_voice_generate_conflict_409_and_replace(client, monkeypatch):
    state, _ = _fake_voice_state(monkeypatch, voices=_herta_only())
    state["voices"]["nilou"] = {"id": "nilou", "label": "ニロウ", "type": "gguf", "path": "/tmp/nilou.voice.gguf", "available": True}
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    calls = []

    def fake_generate(name, paths, *, label=None, replace=False):
        calls.append((name, label, replace))
        return {"id": name, "label": label, "type": "gguf", "path": "/tmp/nilou.voice.gguf", "available": True}

    monkeypatch.setattr(server.voices, "generate_voice", fake_generate)
    wav = _wav_bytes(0.5)
    r = client.post("/api/voices/generate?name=nilou", content=wav, headers={"Content-Type": "audio/wav"})
    assert r.status_code == 409
    assert calls == []
    r = client.post("/api/voices/generate?name=nilou&replace=1", content=wav, headers={"Content-Type": "audio/wav"})
    assert r.status_code == 201
    assert calls == [("nilou", "nilou", True)]


def test_voice_generate_validation_400(client, monkeypatch):
    _fake_voice_state(monkeypatch, voices=_herta_only())
    wav = _wav_bytes(0.5)
    for url in [
        "/api/voices/generate?name=Herta",
        "/api/voices/generate?name=Bad_Name",
        "/api/voices/generate?name=nilou&label=" + "x" * 41,
        "/api/voices/generate?name=nilou&label=bad%0Alabel",
        "/api/voices/generate?name=nilou&replace=2",
    ]:
        r = client.post(url, content=wav, headers={"Content-Type": "audio/wav"})
        assert r.status_code == 400, url


def test_voice_generate_bad_wav_is_400(client, tmp_path, monkeypatch):
    _fake_voice_state(monkeypatch, voices=_herta_only())
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    r = client.post(
        "/api/voices/generate?name=nilou",
        content=b"not a wav file",
        headers={"Content-Type": "audio/wav"},
    )
    assert r.status_code == 400
    assert "WAV" in r.json()["detail"] or "読み込め" in r.json()["detail"]


def test_voice_generate_failure_502_truncates_and_cleans_temp(client, monkeypatch):
    _fake_voice_state(monkeypatch, voices=_herta_only())
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    captured = {}

    def fake_generate(name, paths, *, label=None, replace=False):
        captured["tmp_path"] = paths[0]
        raise RuntimeError("stderr " + "x" * 2000)

    monkeypatch.setattr(server.voices, "generate_voice", fake_generate)
    wav = _wav_bytes(0.5)
    r = client.post("/api/voices/generate?name=nilou", content=wav, headers={"Content-Type": "audio/wav"})
    assert r.status_code == 502
    detail = r.json()["detail"]
    assert detail.startswith("stderr ")
    assert len(detail) <= server.voices.STDERR_TAIL + 1
    assert not captured["tmp_path"].exists()


def test_voice_generate_conflict_race_valueerror_maps_409(client, monkeypatch):
    _fake_voice_state(monkeypatch, voices=_herta_only())
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))

    def fake_generate(name, paths, *, label=None, replace=False):
        raise ValueError(f"同名の音声が既に存在します: {name}")

    monkeypatch.setattr(server.voices, "generate_voice", fake_generate)
    wav = _wav_bytes(0.5)
    r = client.post("/api/voices/generate?name=nilou", content=wav, headers={"Content-Type": "audio/wav"})
    assert r.status_code == 409


def test_settings_post_preserves_tts_backend_setting(client, monkeypatch):
    monkeypatch.setattr(server, "acting_available", lambda: True)
    server.SETTINGS_PATH.write_text(json.dumps({"tts_backend": "stub"}), encoding="utf-8")
    r = client.post("/api/settings", json={"assistant_name": "  ハル  "})
    assert r.status_code == 200
    assert r.json() == {
        "assistant_name": "ハル",
        "acting_tags": True,
        "acting_available": True,
    }
    assert json.loads(server.SETTINGS_PATH.read_text(encoding="utf-8")) == {
        "tts_backend": "stub",
        "assistant_name": "ハル",
    }
    assert client.get("/api/settings").json() == {
        "assistant_name": "ハル",
        "acting_tags": True,
        "acting_available": True,
    }


def test_ui_audio_settings_present_and_uses_textcontent():
    html = (server.ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "innerHTML" not in html
    for needle in [
        'id="ttsBackend"',
        'id="voiceSelect"',
        'id="voiceNote"',
        'id="voiceGenForm"',
        'id="voiceGenName"',
        'id="voiceGenLabel"',
        'id="voiceGenFile"',
        'id="voiceGenReplace"',
        'id="voiceGenBtn"',
        'accept=".wav,audio/wav"',
        "/api/tts/backends",
        "/api/tts/backend",
        "/api/voices",
        "/api/voices/active",
        "/api/voices/generate",
        '"Content-Type": "audio/wav"',
        "生成中…",
        "(利用不可",
        "textContent",
        "opt.disabled = true",
        "切替中…",
        "file.size > 100 * 1024 * 1024",
        "max-height: min(42dvh, 360px)",
        'showToast(note || "音声モデルを切り替えた", "success")',
    ]:
        assert needle in html, needle


# -- regression: in-flight synth across backend/voice switches --------
class BlockingTts(FakeTts):
    def __init__(self, name="old"):
        super().__init__(name)
        self.started = threading.Event()
        self.release = threading.Event()
        self.synth_calls = 0
        self.synth_result = Path("synth_ok.wav")

    def synth(self, text):
        self.synth_calls += 1
        self.started.set()
        if not self.release.wait(5.0):
            raise RuntimeError("synth timeout")
        return self.synth_result


def _run_synth_thread():
    results, errors = [], []

    def run():
        try:
            results.append(server.synthesize_speech("こんにちは"))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    return thread, results, errors


def test_backend_switch_during_synth_waits_for_inflight_before_closing(client, monkeypatch):
    old = BlockingTts("old")
    monkeypatch.setattr(server, "_tts", old)
    monkeypatch.setattr(server, "_tts_current_backend", "irodori-v5")
    new = FakeTts("new")
    monkeypatch.setattr(server, "get_tts", lambda *a, **k: new)
    thread, results, errors = _run_synth_thread()
    assert old.started.wait(2.0)
    r = client.post("/api/tts/backend", json={"backend": "stub"})
    assert r.status_code == 200
    assert server._tts is new
    assert old.closed == 0
    assert not old._closing.is_set()
    old.release.set()
    thread.join(2.0)
    assert not thread.is_alive()
    assert errors == []
    assert results == [old.synth_result]
    assert old.closed == 1
    assert old._closing.is_set()
    assert new.closed == 0


def test_voice_switch_during_synth_waits_for_inflight_before_closing(client, tmp_path, monkeypatch):
    wav = tmp_path / "nilou.gguf"
    wav.write_bytes(b"GGUF")
    _fake_voice_state(
        monkeypatch,
        voices={
            "herta": {"id": "herta", "label": "ヘルタ", "type": "builtin-wav", "path": "/missing/herta.wav", "available": False},
            "nilou": {"id": "nilou", "label": "ニロウ", "type": "gguf", "path": str(wav), "available": True},
        },
    )
    monkeypatch.setenv("TTS_BACKEND", "irodori-v5")
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    old = BlockingTts("old")
    monkeypatch.setattr(server, "_tts", old)
    monkeypatch.setattr(server, "_tts_current_backend", "irodori-v5")
    new = FakeTts("new")
    monkeypatch.setattr(server, "get_tts", lambda *a, **k: new)
    thread, results, errors = _run_synth_thread()
    assert old.started.wait(2.0)
    r = client.post("/api/voices/active", json={"voice_id": "nilou"})
    assert r.status_code == 200
    assert server._tts is new
    assert old.closed == 0
    old.release.set()
    thread.join(2.0)
    assert errors == []
    assert results == [old.synth_result]
    assert old.closed == 1
    assert new.closed == 0


def test_retire_closes_once_after_all_inflight_synths_release(client, monkeypatch):
    old = BlockingTts("old")
    monkeypatch.setattr(server, "_tts", old)
    new = FakeTts("new")
    monkeypatch.setattr(server, "get_tts", lambda *a, **k: new)
    t1, r1, e1 = _run_synth_thread()
    t2, r2, e2 = _run_synth_thread()
    deadline = time.monotonic() + 2.0
    while old.synth_calls < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert old.synth_calls == 2
    r = client.post("/api/tts/backend", json={"backend": "stub"})
    assert r.status_code == 200
    assert old.closed == 0
    assert server._tts_inflight[id(old)][1] == 2
    old.release.set()
    t1.join(2.0)
    t2.join(2.0)
    assert e1 == [] and e2 == []
    assert r1 == [old.synth_result] and r2 == [old.synth_result]
    assert old.closed == 1
    assert server._tts_inflight == {}


def test_synth_error_still_releases_and_closes_retired(client, monkeypatch):
    class BoomTts(FakeTts):
        def __init__(self):
            super().__init__("old")
            self.started = threading.Event()
            self.release = threading.Event()

        def synth(self, text):
            self.started.set()
            self.release.wait(2.0)
            raise RuntimeError("boom")

    old = BoomTts()
    monkeypatch.setattr(server, "_tts", old)
    new = FakeTts("new")
    monkeypatch.setattr(server, "get_tts", lambda *a, **k: new)
    thread, results, errors = _run_synth_thread()
    assert old.started.wait(2.0)
    assert client.post("/api/tts/backend", json={"backend": "stub"}).status_code == 200
    assert old.closed == 0
    old.release.set()
    thread.join(2.0)
    assert results == []
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    assert old.closed == 1


def test_synthesize_speech_does_not_use_get_tts_instance(client, monkeypatch):
    old = FakeTts("old")
    old.synth = lambda text: Path("x.wav")
    monkeypatch.setattr(server, "_tts", old)

    def boom():
        raise AssertionError("_get_tts_instance must not be used for synth")

    monkeypatch.setattr(server, "_get_tts_instance", boom)
    assert server.synthesize_speech("x") == Path("x.wav")


# -- regression: streaming upload limits -------------------------------
class FakeUploadRequest:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self.consumed = 0
        self.closed = False

    async def stream(self):
        try:
            for chunk in self._chunks:
                self.consumed += 1
                yield chunk
        finally:
            self.closed = True


def test_parse_content_length_rules():
    assert server._parse_content_length(None, 10) is None
    assert server._parse_content_length("", 10) is None
    assert server._parse_content_length("10", 10) == 10
    for bad in ("abc", "-1", "1.5"):
        with pytest.raises(server.HTTPException) as ei:
            server._parse_content_length(bad, 10)
        assert ei.value.status_code == 400, bad
    with pytest.raises(server.HTTPException) as ei:
        server._parse_content_length("11", 10)
    assert ei.value.status_code == 413


def test_stream_upload_stops_at_limit_closes_stream_and_keeps_prefix(tmp_path):
    req = FakeUploadRequest([b"abc", b"def", b"ghi"])
    tmp = tmp_path / "u.wav"
    with open(tmp, "wb") as fh:
        with pytest.raises(server.HTTPException) as ei:
            asyncio.run(server._stream_upload_to_temp(req, fh, 5))
        assert ei.value.status_code == 413
    assert req.consumed == 2
    assert req.closed is True
    assert tmp.read_bytes() == b"abc"


def test_voice_generate_stream_413_cleans_temp_file(client, monkeypatch, tmp_path):
    _fake_voice_state(monkeypatch, voices=_herta_only())
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    monkeypatch.setattr(server.voices, "MAX_WAV_BYTES", 5)
    monkeypatch.setattr(server, "_parse_content_length", lambda v, m: None)
    created = []
    real_open = server._open_upload_tmp

    def tracked_open():
        name, fh = real_open()
        created.append(Path(name))
        return name, fh

    monkeypatch.setattr(server, "_open_upload_tmp", tracked_open)
    r = client.post(
        "/api/voices/generate?name=nilou",
        content=b"1234567890",
        headers={"Content-Type": "audio/wav"},
    )
    assert r.status_code == 413
    assert created
    assert all(not p.exists() for p in created)


def test_voice_generate_writes_chunks_via_threadpool(client, monkeypatch):
    _fake_voice_state(monkeypatch, voices=_herta_only())
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    monkeypatch.setattr(server, "_parse_content_length", lambda v, m: None)
    captured = {}

    def fake_generate(name, paths, *, label=None, replace=False):
        captured["bytes"] = paths[0].read_bytes()
        return {"id": name, "label": label, "type": "gguf", "path": "/tmp/nilou.voice.gguf", "available": True}

    monkeypatch.setattr(server.voices, "generate_voice", fake_generate)
    calls = []
    real_run = server.run_in_threadpool

    async def wrapped(fn, *args, **kwargs):
        calls.append(getattr(fn, "__name__", ""))
        return await real_run(fn, *args, **kwargs)

    monkeypatch.setattr(server, "run_in_threadpool", wrapped)
    wav = _wav_bytes(0.5)
    r = client.post(
        "/api/voices/generate?name=nilou",
        content=wav,
        headers={"Content-Type": "audio/wav"},
    )
    assert r.status_code == 201
    assert captured["bytes"] == wav
    assert "write" in calls


def test_voice_generate_conflict_checked_before_streaming(client, monkeypatch):
    state, _ = _fake_voice_state(monkeypatch, voices=_herta_only())
    state["voices"]["nilou"] = {"id": "nilou", "label": "ニロウ", "type": "gguf", "path": "/tmp/nilou.voice.gguf", "available": True}

    async def must_not_stream(request, fh, max_bytes):
        raise AssertionError("body must not be streamed on early conflict")

    monkeypatch.setattr(server, "_stream_upload_to_temp", must_not_stream)
    r = client.post(
        "/api/voices/generate?name=nilou",
        content=b"whatever",
        headers={"Content-Type": "audio/wav"},
    )
    assert r.status_code == 409



# -- regression: irodori is not voice-capable --------------------------
def test_irodori_backend_reports_voice_unsupported_and_persists_only(client, monkeypatch):
    state, _ = _fake_voice_state(monkeypatch)
    monkeypatch.setenv("TTS_BACKEND", "irodori")
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    data = client.get("/api/voices").json()
    assert data["voice_supported"] is False
    assert "対応していません" in data["note"]
    old = FakeTts("old")
    monkeypatch.setattr(server, "_tts", old)
    called = []
    monkeypatch.setattr(server, "get_tts", lambda *a, **k: called.append((a, k)) or FakeTts())
    r = client.post("/api/voices/active", json={"voice_id": "nilou"})
    assert r.status_code == 200
    body = r.json()
    assert body["active"] == "nilou"
    assert "永続化のみ" in body["note"]
    assert body["voice_supported"] is False
    assert called == []
    assert server._tts is old and old.closed == 0
    assert state["active"] == "nilou"


def test_irodori_get_tts_does_not_receive_voice_arg(client, tmp_path, monkeypatch):
    wav = tmp_path / "nilou.gguf"
    wav.write_bytes(b"GGUF")
    monkeypatch.setattr(server.voices, "get_active_voice", lambda: {"id": "nilou", "path": str(wav), "available": True})
    monkeypatch.setenv("TTS_BACKEND", "irodori")
    calls = []
    monkeypatch.setattr(server, "get_tts", lambda *a, **k: calls.append((a, k)) or FakeTts())
    server._get_tts_instance()
    assert calls == [(("irodori",), {})]


# -- regression: minor hardening ---------------------------------------
def test_post_tts_backend_settings_save_failure_closes_new_and_keeps_old(client, monkeypatch):
    old = FakeTts("old")
    monkeypatch.setattr(server, "_tts", old)
    created = []
    monkeypatch.setattr(server, "get_tts", lambda *a, **k: created.append(FakeTts("new")) or created[-1])

    def boom(backend_id, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(server, "_save_tts_backend_setting", boom)
    r = client.post("/api/tts/backend", json={"backend": "stub"})
    assert r.status_code == 500
    assert created[0].closed == 1
    assert server._tts is old and old.closed == 0
    assert not server.SETTINGS_PATH.exists()


def test_get_tts_backends_active_tracks_live_instance(client, monkeypatch):
    monkeypatch.setenv("TTS_BACKEND", "irodori-v5")
    new = FakeTts("new")
    monkeypatch.setattr(server, "get_tts", lambda *a, **k: new)
    r = client.post("/api/tts/backend", json={"backend": "stub"})
    assert r.status_code == 200 and r.json()["active"] == "stub"
    server.SETTINGS_PATH.unlink()
    monkeypatch.setenv("TTS_BACKEND", "irodori-v5")
    assert client.get("/api/tts/backends").json()["active"] == "stub"
    monkeypatch.setattr(server, "_tts", None)
    assert client.get("/api/tts/backends").json()["active"] == "irodori-v5"


def test_preload_workers_serialized_with_backend_switch(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(server, "_tts", None)
    monkeypatch.setattr(server, "_tts_current_backend", None)
    monkeypatch.setattr(server, "_tts_inflight", {})
    monkeypatch.setattr(server, "_preload_started", False)
    monkeypatch.setattr(server, "_shared_bc_engine", None)
    monkeypatch.setattr(server, "_shared_bc_engine_fresh", False)
    monkeypatch.setattr(server, "_shared_bc_owner", None)
    monkeypatch.setattr(server, "_shared_bc_loading", False)
    monkeypatch.setattr(server, "_shutting_down", threading.Event())
    monkeypatch.setenv("AIZUCHI_MAAI_PRELOAD", "0")
    monkeypatch.setenv("AIZUCHI_TTS_PRELOAD", "1")
    monkeypatch.setenv("TTS_BACKEND", "irodori-v5")
    monkeypatch.setenv("AIZUCHI_VOICES_DIR", str(tmp_path / "voices_data"))
    _install_backends(monkeypatch)

    class SlowPreloadTts(FakeTts):
        def __init__(self):
            super().__init__("preload")
            self.entered = threading.Event()
            self.release = threading.Event()

        def warmup(self):
            self.entered.set()
            assert self.release.wait(3.0)
            self.warmed += 1

    preload_tts = SlowPreloadTts()
    new_tts = FakeTts("new")
    instances = iter([preload_tts, new_tts])
    monkeypatch.setattr(server, "get_tts", lambda *a, **k: next(instances))
    t_pre = threading.Thread(target=server.preload_workers, daemon=True)
    t_pre.start()
    assert preload_tts.entered.wait(2.0)
    result = {}

    def do_switch():
        try:
            result["resp"] = server.post_tts_backend({"backend": "stub"})
        except Exception as exc:  # noqa: BLE001
            result["err"] = exc

    t_sw = threading.Thread(target=do_switch)
    t_sw.start()
    time.sleep(0.1)
    assert t_sw.is_alive()
    assert preload_tts.closed == 0
    preload_tts.release.set()
    t_pre.join(2.0)
    t_sw.join(2.0)
    assert "err" not in result
    assert result["resp"]["active"] == "stub"
    assert server._tts is new_tts
    assert preload_tts.closed == 1
    assert new_tts.closed == 0
    assert server.SETTINGS_PATH.exists()


def test_voice_generate_voice_exists_error_type_maps_409(client, monkeypatch):
    _fake_voice_state(monkeypatch, voices=_herta_only())
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))

    def fake_generate(name, paths, *, label=None, replace=False):
        raise server.voices.VoiceExistsError("duplicate")

    monkeypatch.setattr(server.voices, "generate_voice", fake_generate)
    r = client.post(
        "/api/voices/generate?name=nilou",
        content=_wav_bytes(0.5),
        headers={"Content-Type": "audio/wav"},
    )
    assert r.status_code == 409


def test_malformed_voices_index_does_not_500(client, tmp_path, monkeypatch):
    vdir = tmp_path / "voices_data"
    vdir.mkdir(parents=True, exist_ok=True)
    valid = vdir / "ok.voice.gguf"
    valid.write_bytes(b"GGUF")
    (vdir / "index.json").write_text(
        json.dumps(
            {
                "active": ["bad"],
                "voices": {
                    "bad_scalar": "oops",
                    "bad_path_type": {"id": "bad_path_type", "path": 123},
                    "ok": {"id": "ok", "label": "OK", "path": str(valid), "type": "gguf"},
                    "herta": "not-a-dict",
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(server.voices, "voice_gen_available", lambda: (True, "/bin/speech"))
    r = client.get("/api/voices")
    assert r.status_code == 200
    data = r.json()
    ids = [v["id"] for v in data["voices"]]
    assert "herta" in ids and "ok" in ids
    assert "bad_scalar" not in ids and "bad_path_type" not in ids
    assert data["active"] == "herta"

