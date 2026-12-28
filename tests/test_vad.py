import numpy as np
from aizuchi.audio import TurnDetector


def _frames(n, amp, size=640):
    return [np.full(size, amp, dtype=np.float32) for _ in range(n)]


def test_silence_boundary_fires_only_after_800ms():
    d = TurnDetector(sample_rate=16000, threshold=0.05, silence_sec=0.8)
    for f in _frames(5, 0.2):
        assert d.push(f) is False
    for f in _frames(19, 0.0):
        assert d.push(f) is False
    assert d.push(np.zeros(640, dtype=np.float32)) is True
    utt = d.take_utterance()
    assert len(utt) == (5 + 20) * 640
    for f in _frames(25, 0.0):
        assert d.push(f) is False


def test_short_pause_does_not_end_turn():
    d = TurnDetector(sample_rate=16000, threshold=0.05, silence_sec=0.8)
    for f in _frames(3, 0.2):
        assert d.push(f) is False
    for f in _frames(10, 0.0):
        assert d.push(f) is False
    assert d.push(np.full(640, 0.2, dtype=np.float32)) is False
    for f in _frames(19, 0.0):
        assert d.push(f) is False
    assert d.push(np.zeros(640, dtype=np.float32)) is True
    assert len(d.take_utterance()) == (3 + 10 + 1 + 20) * 640
