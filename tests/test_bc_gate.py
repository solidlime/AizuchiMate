import pytest

from aizuchi.maai_bc import BcGate, interpret_to_bc


def _args(**kw):
    base = dict(
        state="listening",
        now=10.0,
        last_bc_time=None,
        last_voice_time=9.9,
        should_backchannel=True,
        speech_onset_time=8.0,
    )
    base.update(kw)
    return base


def test_emits_while_listening_and_user_speaking():
    assert BcGate().should_emit(**_args()) is True


def test_cooldown_1_2s():
    g = BcGate(cooldown_sec=1.2)
    assert g.should_emit(**_args(now=11.19, last_voice_time=11.1, last_bc_time=10.0)) is False
    assert g.should_emit(**_args(now=11.2, last_voice_time=11.1, last_bc_time=10.0)) is True


def test_suppressed_when_not_listening():
    g = BcGate()
    assert g.should_emit(**_args(state="thinking")) is False
    assert g.should_emit(**_args(state="speaking")) is False
    assert g.should_emit(**_args(state="idle")) is False


def test_default_cooldown_and_speech_window():
    g = BcGate()
    assert g.cooldown_sec == pytest.approx(0.9)
    assert g.speech_window_sec == pytest.approx(0.8)
    assert g.min_speech_sec == pytest.approx(1.0)
    assert g.should_emit(**_args(now=10.89, last_voice_time=10.8, last_bc_time=10.0)) is False
    assert g.should_emit(**_args(now=10.9, last_voice_time=10.8, last_bc_time=10.0)) is True


def test_min_speech_sec_blocks_early_emit():
    g = BcGate()
    assert g.should_emit(**_args(now=10.0, speech_onset_time=9.5)) is False
    assert g.should_emit(**_args(now=10.0, speech_onset_time=9.0)) is True
    assert g.should_emit(**_args(now=10.0, speech_onset_time=None)) is False


def test_min_speech_sec_custom():
    g = BcGate(min_speech_sec=0.5)
    assert g.should_emit(**_args(now=10.0, speech_onset_time=9.6)) is False
    assert g.should_emit(**_args(now=10.0, speech_onset_time=9.5)) is True


def test_suppressed_without_recent_voice_or_trigger():
    g = BcGate()
    assert g.should_emit(**_args(last_voice_time=9.19, now=10.0)) is False
    assert g.should_emit(**_args(last_voice_time=None)) is False
    assert g.should_emit(**_args(should_backchannel=False)) is False


def test_interpret_bc_type_v3_result():
    info = {
        "should_backchannel": True,
        "p_bc": 0.7123,
        "predicted_code": "C3",
        "short_name_ja": "へえ",
        "pragmatic_role_ja": "関心",
    }
    bc = interpret_to_bc(info)
    assert bc == {
        "should_backchannel": True,
        "code": "C3",
        "name": "へえ",
        "role": "関心",
        "p_bc": 0.712,
    }
