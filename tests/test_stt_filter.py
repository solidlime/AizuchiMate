from types import SimpleNamespace

import numpy as np
import pytest

import server
from aizuchi import stt


class FakeModel:
    def __init__(self, segments):
        self.segments = segments

    def transcribe(self, audio, **kwargs):
        return iter(self.segments), None


def _seg(text, no_speech_prob=0.1, avg_logprob=-0.2, compression_ratio=1.0):
    return SimpleNamespace(
        text=text,
        no_speech_prob=no_speech_prob,
        avg_logprob=avg_logprob,
        compression_ratio=compression_ratio,
    )


def _transcribe(monkeypatch, segments):
    monkeypatch.setenv("STT_BACKEND", "faster-whisper")
    monkeypatch.setattr(stt, "_stt_model", FakeModel(segments))
    monkeypatch.delenv("WHISPER_NO_SPEECH_THRESHOLD", raising=False)
    monkeypatch.delenv("WHISPER_LOGPROB_THRESHOLD", raising=False)
    monkeypatch.delenv("WHISPER_COMPRESSION_RATIO", raising=False)
    return server.transcribe(np.zeros(1600, dtype=np.float32))


def test_drops_high_no_speech_prob(monkeypatch):
    out = _transcribe(monkeypatch, [_seg("こんにちは", no_speech_prob=0.9)])
    assert out == ""
    assert out.dropped_reason == "no_speech"


def test_drops_low_avg_logprob(monkeypatch):
    out = _transcribe(monkeypatch, [_seg("こんにちは", avg_logprob=-1.5)])
    assert out == ""
    assert out.dropped_reason == "logprob"


def test_drops_high_compression_ratio(monkeypatch):
    out = _transcribe(monkeypatch, [_seg("こんにちは", compression_ratio=2.9)])
    assert out == ""
    assert out.dropped_reason == "compression_ratio"


@pytest.mark.parametrize(
    "text",
    [
        "ご視聴ありがとうございました。",
        "チャンネル登録よろしくお願いします！",
        "高評価・チャンネル登録お願いします",
        "最後までご視聴いただきありがとうございました",
    ],
)
def test_drops_youtube_hallucination_phrases(monkeypatch, text):
    out = _transcribe(monkeypatch, [_seg(text)])
    assert out == ""
    assert out.dropped_reason == "hallucination"


@pytest.mark.parametrize("text", ["ありがとうございました", "さようなら", "どうぞ", "チャンネル登録者数は多い", "高評価だった"])
def test_does_not_drop_plausible_real_speech(monkeypatch, text):
    out = _transcribe(monkeypatch, [_seg(text)])
    assert out == text


def test_keeps_normal_segment_and_reports_scores(monkeypatch):
    out = _transcribe(
        monkeypatch, [_seg("こんにちは", no_speech_prob=0.12, avg_logprob=-0.34)]
    )
    assert out == "こんにちは"
    assert out.no_speech_prob == pytest.approx(0.12)
    assert out.avg_logprob == pytest.approx(-0.34)
    assert out.dropped_reason is None


def test_threshold_env_override(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "faster-whisper")
    monkeypatch.setattr(stt, "_stt_model", FakeModel([_seg("テスト", no_speech_prob=0.7)]))
    monkeypatch.setenv("WHISPER_NO_SPEECH_THRESHOLD", "0.9")
    out = server.transcribe(np.zeros(1600, dtype=np.float32))
    assert out == "テスト"


def test_invalid_env_threshold_falls_back_to_default(monkeypatch, caplog):
    monkeypatch.setenv("STT_BACKEND", "faster-whisper")
    import logging

    monkeypatch.setattr(stt, "_stt_model", FakeModel([_seg("テスト", no_speech_prob=0.9)]))
    monkeypatch.setenv("WHISPER_NO_SPEECH_THRESHOLD", "abc")
    with caplog.at_level(logging.WARNING):
        out = server.transcribe(np.zeros(1600, dtype=np.float32))
    assert out == ""
    assert "WHISPER_NO_SPEECH_THRESHOLD" in caplog.text
    assert stt._stt_model is not None


def test_long_composite_hallucination_dropped_even_over_30_chars(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "faster-whisper")
    text = "ご視聴ありがとうございました。チャンネル登録よろしくお願いします。"
    assert len(stt._normalize_stt_text(text)) > 30
    monkeypatch.setattr(stt, "_stt_model", FakeModel([_seg(text)]))
    assert server.transcribe(np.zeros(1600, dtype=np.float32)) == ""
