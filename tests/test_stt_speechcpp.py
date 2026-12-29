from types import SimpleNamespace
import os
import subprocess
import sys

import numpy as np
import pytest
import wave

import server
from aizuchi import stt


def _fake_run(cmd, **kwargs):
    return SimpleNamespace(returncode=0, stdout='{"file":"x.wav","text":"こんにちは","stop":"eof"}\n', stderr="")


def test_speechcpp_parses_json_and_passes_model_device_timeout(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "speechcpp")
    monkeypatch.setenv("STT_MODEL", "haas-ja-v1.5:q8_0")
    monkeypatch.setenv("STT_DEVICE", "cpu")
    monkeypatch.setenv("SPEECH_ASR_TIMEOUT_SEC", "12")
    seen = []

    def fake_run(cmd, **kwargs):
        wav_path = cmd[-1]
        with wave.open(wav_path, "rb") as w:
            info = {
                "channels": w.getnchannels(),
                "sampwidth": w.getsampwidth(),
                "framerate": w.getframerate(),
                "frames": w.getnframes(),
            }
        seen.append((cmd, kwargs, wav_path, info))
        return _fake_run(cmd, **kwargs)

    monkeypatch.setattr(stt.subprocess, "run", fake_run)
    out = stt.transcribe(np.zeros(1600, dtype=np.float32))
    assert out == "こんにちは"
    assert out.dropped_reason is None
    assert len(seen) == 1
    cmd, kwargs, wav_path, info = seen[0]
    assert cmd[1:5] == ["asr", "haas-ja-v1.5:q8_0", "--format", "json"]
    assert cmd[5:7] == ["--device", "cpu"]
    assert kwargs["timeout"] == pytest.approx(12.0)
    assert kwargs["capture_output"] is True
    assert info == {"channels": 1, "sampwidth": 2, "framerate": 16000, "frames": 1600}
    assert not os.path.exists(wav_path)


def test_speechcpp_default_model_no_device(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "speechcpp")
    monkeypatch.delenv("STT_MODEL", raising=False)
    monkeypatch.delenv("STT_DEVICE", raising=False)
    monkeypatch.delenv("SPEECH_ASR_TIMEOUT_SEC", raising=False)
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append((cmd, kwargs))
        return _fake_run(cmd, **kwargs)

    monkeypatch.setattr(stt.subprocess, "run", fake_run)
    assert stt.transcribe(np.zeros(160, dtype=np.float32)) == "こんにちは"
    cmd, kwargs = seen[0]
    assert cmd[2] == stt.SPEECH_ASR_DEFAULT_MODEL
    assert "--device" not in cmd
    assert kwargs["timeout"] == pytest.approx(30.0)


def test_speechcpp_drops_hallucination(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "speechcpp")
    text = "チャンネル登録よろしくお願いします"

    def fake_run(cmd, **kwargs):
        return SimpleNamespace(returncode=0, stdout='{"file":"x.wav","text":"' + text + '"}\n', stderr="")

    monkeypatch.setattr(stt.subprocess, "run", fake_run)
    out = stt.transcribe(np.zeros(160, dtype=np.float32))
    assert out == ""
    assert out.dropped_reason == "hallucination"
    assert out.dropped_text == text


def test_speechcpp_timeout_raises_runtimeerror_and_cleans_file(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "speechcpp")
    monkeypatch.setenv("SPEECH_ASR_TIMEOUT_SEC", "1")
    paths = []

    def fake_run(cmd, **kwargs):
        paths.append(cmd[-1])
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(stt.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="timeout"):
        stt.transcribe(np.zeros(160, dtype=np.float32))
    assert paths and not os.path.exists(paths[0])


def test_speechcpp_bad_output_raises(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "speechcpp")

    def fake_run(cmd, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="model not found\n")

    monkeypatch.setattr(stt.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="model not found"):
        stt.transcribe(np.zeros(160, dtype=np.float32))


def test_env_speechcpp_does_not_import_faster_whisper(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "speechcpp")
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    monkeypatch.setattr(stt.subprocess, "run", _fake_run)
    assert stt.transcribe(np.zeros(160, dtype=np.float32)) == "こんにちは"


def test_default_backend_is_faster_whisper(monkeypatch):
    monkeypatch.delenv("STT_BACKEND", raising=False)
    seg = SimpleNamespace(text="テスト", no_speech_prob=0.1, avg_logprob=-0.2, compression_ratio=1.0)

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            return iter([seg]), None

    monkeypatch.setattr(stt, "_stt_model", FakeModel())
    monkeypatch.delenv("WHISPER_NO_SPEECH_THRESHOLD", raising=False)
    monkeypatch.delenv("WHISPER_LOGPROB_THRESHOLD", raising=False)
    monkeypatch.delenv("WHISPER_COMPRESSION_RATIO", raising=False)

    def fail_run(cmd, **kwargs):
        raise AssertionError("speech cli must not be called")

    monkeypatch.setattr(stt.subprocess, "run", fail_run)
    assert stt.transcribe(np.zeros(160, dtype=np.float32)) == "テスト"


def test_unknown_backend_raises(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "nope")
    with pytest.raises(ValueError, match="unknown STT_BACKEND"):
        stt.transcribe(np.zeros(160, dtype=np.float32))


def test_server_reexports():
    assert server.SttResult is stt.SttResult
    assert server.transcribe is stt.transcribe
