import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from aizuchi import voices


@pytest.fixture
def voices_dir(tmp_path, monkeypatch):
    d = tmp_path / "voices"
    monkeypatch.setenv("AIZUCHI_VOICES_DIR", str(d))
    return d


def make_wav(path, seconds, sr=8000, channels=1, freq=440.0):
    t = np.arange(int(seconds * sr)) / sr
    data = 0.1 * np.sin(2 * np.pi * freq * t)
    if channels == 2:
        data = np.stack([data, data], axis=1)
    sf.write(str(path), data, sr)
    return path


def fake_ok(cmd):
    out = next(a for a in cmd if a.endswith(".gguf"))
    with open(out, "wb") as fh:
        fh.write(b"GGUF-fake")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


# -- validate_voice_id -------------------------------------------------
def test_validate_voice_id_ok():
    assert voices.validate_voice_id("nilou") == "nilou"
    assert voices.validate_voice_id("a") == "a"
    assert voices.validate_voice_id("v_1-x") == "v_1-x"
    assert voices.validate_voice_id("a" * 32) == "a" * 32


@pytest.mark.parametrize("bad", ["", "-a", "_a", "A", "あ", "a b", "a/b", "a.b", "a" * 33, "Herta"])
def test_validate_voice_id_bad(bad):
    with pytest.raises(ValueError):
        voices.validate_voice_id(bad)


def test_validate_voice_id_reserved():
    with pytest.raises(ValueError):
        voices.validate_voice_id("herta")


# -- validate_reference_wavs ------------------------------------------
def test_wav_ok_and_downmix(tmp_path):
    mono = make_wav(tmp_path / "m.wav", 2.0)
    stereo = make_wav(tmp_path / "s.wav", 1.0, channels=2)
    infos = voices.validate_reference_wavs([mono, stereo])
    assert len(infos) == 2
    assert infos[0]["channels"] == 1 and infos[0]["downmixed"] is False
    assert infos[1]["downmixed"] is True and infos[1]["path"] != str(stereo)
    from pathlib import Path
    # standalone validation cleans its downmix temp
    assert not Path(infos[1]["path"]).exists()


def test_wav_validation_failure_cleans_downmix_temps(tmp_path):
    stereo = make_wav(tmp_path / "s.wav", 1.0, channels=2)
    bad = make_wav(tmp_path / "bad.wav", 0.1)
    cleaned = []
    real_mkstemp = voices.tempfile.mkstemp

    def fake_mkstemp(*a, **kw):
        fd, name = real_mkstemp(*a, **kw)
        cleaned.append(Path(name))
        return fd, name

    voices.tempfile.mkstemp = fake_mkstemp
    try:
        with pytest.raises(ValueError, match="短すぎ"):
            voices.validate_reference_wavs([stereo, bad])
    finally:
        voices.tempfile.mkstemp = real_mkstemp
    assert cleaned and all(not p.exists() for p in cleaned)


def test_wav_too_short(tmp_path):
    with pytest.raises(ValueError, match="短すぎ"):
        voices.validate_reference_wavs([make_wav(tmp_path / "s.wav", 0.2)])


def test_wav_too_long(tmp_path):
    with pytest.raises(ValueError, match="長すぎ"):
        voices.validate_reference_wavs([make_wav(tmp_path / "l.wav", 121.0)])


def test_wav_total_too_long(tmp_path):
    a = make_wav(tmp_path / "a.wav", 61.0)
    b = make_wav(tmp_path / "b.wav", 61.0)
    with pytest.raises(ValueError, match="合計"):
        voices.validate_reference_wavs([a, b])


def test_wav_zero_bytes(tmp_path):
    p = tmp_path / "z.wav"
    p.write_bytes(b"")
    with pytest.raises(ValueError, match="空"):
        voices.validate_reference_wavs([p])


def test_wav_non_wav(tmp_path):
    p = tmp_path / "x.wav"
    p.write_text("not audio")
    with pytest.raises(ValueError, match="WAV|読み込め"):
        voices.validate_reference_wavs([p])


def test_wav_missing(tmp_path):
    with pytest.raises(ValueError, match="見つかりません"):
        voices.validate_reference_wavs([tmp_path / "nope.wav"])


def test_wav_3ch_rejected(tmp_path):
    p = tmp_path / "c3.wav"
    sf.write(str(p), np.zeros((8000, 3)), 8000)
    with pytest.raises(ValueError, match="モノラル"):
        voices.validate_reference_wavs([p])


# -- generate_voice ---------------------------------------------------
def test_generate_success(voices_dir, tmp_path, monkeypatch):
    wav = make_wav(tmp_path / "ref.wav", 1.0)
    calls = []

    def fake(cmd, **kw):
        calls.append((cmd, kw))
        return fake_ok(cmd)

    monkeypatch.setattr(voices, "_run", fake)
    out = voices.generate_voice("nilou", [wav])
    assert calls and calls[0][1]["shell"] is False
    cmd = calls[0][0]
    assert cmd[1] == "voice" and cmd[2] == voices.DEFAULT_MODEL
    assert "--device" in cmd and "cpu" in cmd
    final = voices_dir / "nilou.voice.gguf"
    assert final.is_file()
    assert out["id"] == "nilou" and out["label"] == "nilou"
    assert out["type"] == "gguf" and out["path"] == str(final)
    assert out["available"] is True and out["size"] == final.stat().st_size
    assert out["created_at"]
    raw = json.loads((voices_dir / "index.json").read_text(encoding="utf-8"))
    assert raw["active"] == "herta"
    assert raw["voices"]["nilou"]["source_wav_count"] == 1
    assert voices.get_active_voice()["id"] == "herta"


def test_generate_label_and_model(voices_dir, tmp_path, monkeypatch):
    wav = make_wav(tmp_path / "ref.wav", 1.0)
    monkeypatch.setattr(voices, "_run", lambda cmd, **kw: fake_ok(cmd))
    out = voices.generate_voice("x1", [wav], label="ニル", model="my-model")
    assert out["label"] == "ニル"
    assert voices._load_index()["voices"]["x1"]["model"] == "my-model"


def test_generate_failure_keeps_index_and_no_tmp(voices_dir, tmp_path, monkeypatch):
    wav = make_wav(tmp_path / "ref.wav", 1.0)

    def fake(cmd, **kw):
        return SimpleNamespace(returncode=2, stdout="", stderr="X" * 500 + "TAIL_ERR")

    monkeypatch.setattr(voices, "_run", fake)
    with pytest.raises(RuntimeError) as ei:
        voices.generate_voice("bad", [wav])
    msg = str(ei.value)
    assert "TAIL_ERR" in msg
    assert len(msg) < 700
    assert not (voices_dir / "index.json").exists()
    assert not any(p.name.endswith(".gguf") for p in voices_dir.glob("*"))


def test_generate_timeout_cleans_tmp(voices_dir, tmp_path, monkeypatch):
    wav = make_wav(tmp_path / "ref.wav", 1.0)

    def fake(cmd, **kw):
        # leave a partial output behind to ensure cleanup
        out = next(a for a in cmd if a.endswith(".gguf"))
        open(out, "wb").write(b"partial")
        raise subprocess.TimeoutExpired(cmd, 1, stderr="slow-stderr")

    monkeypatch.setattr(voices, "_run", fake)
    with pytest.raises(RuntimeError, match="タイムアウト"):
        voices.generate_voice("slow", [wav])
    assert not any(p.name.endswith(".gguf") for p in voices_dir.glob("*"))


def test_generate_duplicate_and_replace(voices_dir, tmp_path, monkeypatch):
    wav = make_wav(tmp_path / "ref.wav", 1.0)
    monkeypatch.setattr(voices, "_run", lambda cmd, **kw: fake_ok(cmd))
    voices.generate_voice("dup", [wav])
    with pytest.raises(ValueError, match="既に存在"):
        voices.generate_voice("dup", [wav])
    out = voices.generate_voice("dup", [wav], replace=True, label="新")
    assert out["label"] == "新"


def test_generate_bad_name_and_wav(voices_dir, tmp_path, monkeypatch):
    wav = make_wav(tmp_path / "ref.wav", 1.0)
    monkeypatch.setattr(voices, "_run", lambda cmd, **kw: fake_ok(cmd))
    with pytest.raises(ValueError):
        voices.generate_voice("herta", [wav])
    with pytest.raises(ValueError):
        voices.generate_voice("ok", [make_wav(tmp_path / "short.wav", 0.1)])


# -- active voice / list / index --------------------------------------
def test_set_active_persists_and_rejects(voices_dir, tmp_path, monkeypatch):
    wav = make_wav(tmp_path / "ref.wav", 1.0)
    monkeypatch.setattr(voices, "_run", lambda cmd, **kw: fake_ok(cmd))
    voices.generate_voice("nilou", [wav])
    res = voices.set_active_voice("nilou")
    assert res["id"] == "nilou"
    raw = json.loads((voices_dir / "index.json").read_text(encoding="utf-8"))
    assert raw["active"] == "nilou"
    assert voices.get_active_voice()["id"] == "nilou"
    with pytest.raises(ValueError):
        voices.set_active_voice("unknown")
    assert voices.set_active_voice("herta")["id"] == "herta"


def test_corrupt_index_falls_back(voices_dir):
    voices_dir.mkdir(parents=True, exist_ok=True)
    (voices_dir / "index.json").write_text("{broken", encoding="utf-8")
    assert voices.get_active_voice()["id"] == "herta"
    ids = [v["id"] for v in voices.list_voices()]
    assert ids == ["herta"]


def test_list_includes_herta_and_generated(voices_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    wav = make_wav(tmp_path / "ref.wav", 1.0)
    monkeypatch.setattr(voices, "_run", lambda cmd, **kw: fake_ok(cmd))
    voices.generate_voice("nilou", [wav], label="ニル")
    items = voices.list_voices()
    assert [v["id"] for v in items] == ["herta", "nilou"]
    herta = items[0]
    assert herta["type"] == "builtin-wav"
    assert herta["available"] is False  # herta.wav likely absent in test env
    assert {"id", "label", "type", "path", "available", "size", "created_at"} <= set(herta)
    assert items[1]["available"] is True


def test_voice_worker_spec():
    name, path = voices.voice_worker_spec({"id": "herta", "path": "/x/herta.wav"})
    assert (name, path) == ("herta", "/x/herta.wav")


def test_voice_gen_available_returns_tuple(monkeypatch, tmp_path):
    monkeypatch.setenv("SPEECH_CPP_BIN", str(tmp_path / "nope.exe"))
    ok, reason = voices.voice_gen_available()
    assert ok is False and reason
    exe = tmp_path / "speech.exe"
    exe.write_bytes(b"x")
    monkeypatch.setenv("SPEECH_CPP_BIN", str(exe))
    ok, reason = voices.voice_gen_available()
    assert ok is True and str(exe) in reason
