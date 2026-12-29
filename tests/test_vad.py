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


def test_hold_delays_end_until_hold_max_and_calls_check_once():
    calls = []

    def check():
        calls.append(1)
        return True

    d = TurnDetector(
        sample_rate=16000, threshold=0.05, silence_sec=0.8,
        hold_check=check, hold_max_sec=0.4,
    )
    for f in _frames(5, 0.2):
        assert d.push(f) is False
    for f in _frames(20, 0.0):
        assert d.push(f) is False
    assert len(calls) == 1
    for f in _frames(9, 0.0):
        assert d.push(f) is False
    assert len(calls) == 1
    assert d.push(np.zeros(640, dtype=np.float32)) is True
    assert len(calls) == 1
    assert len(d.take_utterance()) == (5 + 30) * 640


def test_hold_resumes_speech_and_rechecks_on_next_candidate():
    calls = []

    def check():
        calls.append(1)
        return True

    d = TurnDetector(
        sample_rate=16000, threshold=0.05, silence_sec=0.8,
        hold_check=check, hold_max_sec=0.4,
    )
    for f in _frames(3, 0.2):
        assert d.push(f) is False
    for f in _frames(20, 0.0):
        assert d.push(f) is False
    assert len(calls) == 1
    assert d.push(np.full(640, 0.2, dtype=np.float32)) is False
    for f in _frames(19, 0.0):
        assert d.push(f) is False
    assert d.push(np.zeros(640, dtype=np.float32)) is False
    assert len(calls) == 2
    for f in _frames(9, 0.0):
        assert d.push(f) is False
    assert d.push(np.zeros(640, dtype=np.float32)) is True
    assert len(d.take_utterance()) == (3 + 20 + 1 + 30) * 640


def test_hold_check_false_finalizes_at_silence_boundary():
    calls = []

    def check():
        calls.append(1)
        return False

    d = TurnDetector(
        sample_rate=16000, threshold=0.05, silence_sec=0.8,
        hold_check=check, hold_max_sec=0.4,
    )
    for f in _frames(3, 0.2):
        assert d.push(f) is False
    for f in _frames(19, 0.0):
        assert d.push(f) is False
    assert d.push(np.zeros(640, dtype=np.float32)) is True
    assert len(calls) == 1


def test_hold_disabled_by_default_does_not_call_check():
    calls = []
    d = TurnDetector(
        sample_rate=16000, threshold=0.05, silence_sec=0.8,
        hold_check=lambda: calls.append(1) or True,
    )
    for f in _frames(3, 0.2):
        assert d.push(f) is False
    for f in _frames(19, 0.0):
        assert d.push(f) is False
    assert d.push(np.zeros(640, dtype=np.float32)) is True
    assert calls == []


def test_holding_property_and_reset_clears_it():
    d = TurnDetector(
        sample_rate=16000, threshold=0.05, silence_sec=0.8,
        hold_check=lambda: True, hold_max_sec=0.4,
    )
    for f in _frames(3, 0.2):
        assert d.push(f) is False
    assert d.holding is False
    for f in _frames(20, 0.0):
        assert d.push(f) is False
    assert d.holding is True
    d.reset()
    assert d.holding is False


def test_holding_cleared_on_finalize():
    d = TurnDetector(
        sample_rate=16000, threshold=0.05, silence_sec=0.8,
        hold_check=lambda: True, hold_max_sec=0.4,
    )
    for f in _frames(3, 0.2):
        assert d.push(f) is False
    for f in _frames(20, 0.0):
        assert d.push(f) is False
    assert d.holding is True
    for f in _frames(9, 0.0):
        assert d.push(f) is False
    assert d.push(np.zeros(640, dtype=np.float32)) is True
    assert d.holding is False
