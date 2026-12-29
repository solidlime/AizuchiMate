import numpy as np

from aizuchi.aec import EchoCanceller

SR = 16000
FRAME = 640


def _ref_signal(seconds=3.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    carrier = rng.standard_normal(n).astype(np.float32)
    env = (0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)).astype(np.float32)
    x = carrier * env
    return (0.3 * x / np.sqrt(np.mean(x * x))).astype(np.float32)


def _run(aec, mic, out_from=0):
    outs = []
    for i in range(0, len(mic) - FRAME + 1, FRAME):
        outs.append(aec.process(mic[i : i + FRAME]))
    return outs


def test_aec_removes_delayed_echo_erle_10db():
    ref = _ref_signal(3.0)
    delay = 3000
    gain = 0.4
    rng = np.random.default_rng(1)
    echo = np.zeros_like(ref)
    echo[delay:] = gain * ref[:-delay]
    mic = echo + (rng.standard_normal(len(ref)) * 0.002).astype(np.float32)

    aec = EchoCanceller()
    aec.start_reference(ref)
    outs = _run(aec, mic)
    tail = outs[-25:]  # last 1 second after ~2s adaptation
    res = np.concatenate(tail)
    start = len(mic) - len(res)
    echo_tail = echo[start:]
    erle = 20 * np.log10(
        np.sqrt(np.mean(echo_tail**2)) / max(np.sqrt(np.mean(res**2)), 1e-9)
    )
    assert np.sqrt(np.mean(res**2)) <= 0.3 * np.sqrt(np.mean(echo_tail**2))
    assert erle >= 10.0
    assert np.all(np.isfinite(res))


def test_aec_preserves_double_talk_speech():
    ref = _ref_signal(2.6)
    delay = 4000
    gain = 0.35
    rng = np.random.default_rng(2)
    echo = np.zeros_like(ref)
    echo[delay:] = gain * ref[:-delay]
    mic = echo + (rng.standard_normal(len(ref)) * 0.002).astype(np.float32)

    aec = EchoCanceller()
    aec.start_reference(ref)
    # adapt on echo only for ~2s
    adapt_frames = 50
    for i in range(adapt_frames):
        aec.process(mic[i * FRAME : (i + 1) * FRAME])

    # double talk: far-end echo + near-end speech-like signal (RMS >= 0.05)
    t = np.arange(FRAME) / SR
    near = (0.07 * np.sqrt(2) * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    outs = []
    for i in range(adapt_frames, len(mic) // FRAME):
        sl = slice(i * FRAME, (i + 1) * FRAME)
        outs.append(aec.process((mic[sl] + near).astype(np.float32)))
    out = np.concatenate(outs)
    assert np.sqrt(np.mean(out**2)) > 0.03
    assert np.sqrt(np.mean(near**2)) >= 0.05
    # near-end survives: correlated with original near-end signal
    repeated = np.tile(near, len(outs))
    corr = np.corrcoef(out, repeated)[0, 1]
    assert corr > 0.5


def test_aec_bypass_without_reference_and_after_stop():
    frame = np.linspace(-0.2, 0.2, FRAME, dtype=np.float32)
    aec = EchoCanceller()
    assert np.array_equal(aec.process(frame), frame)
    aec.start_reference(_ref_signal(0.2))
    aec.stop_reference()
    assert np.array_equal(aec.process(frame), frame)


def test_ready_gate_and_second_reference_keeps_adapted_state():
    ref = _ref_signal(1.0)
    delay = 2000
    echo = np.zeros_like(ref)
    echo[delay:] = 0.4 * ref[:-delay]
    mic = echo + (np.random.default_rng(3).standard_normal(len(ref)) * 0.002).astype(np.float32)
    aec = EchoCanceller()
    aec.start_reference(ref)
    assert not aec.ready
    assert aec.suppress_detection
    frame_ready = None
    for i in range(12):
        aec.process(mic[i * FRAME : (i + 1) * FRAME])
        if aec.ready and frame_ready is None:
            frame_ready = i + 1
    assert frame_ready is not None and frame_ready <= 12
    assert aec.ready
    assert not aec.suppress_detection
    w_before = aec._w.copy()
    delay_before = aec._delay
    blocks_before = aec._blocks
    aec.start_reference(ref)
    assert not aec.ready
    assert aec._delay == delay_before
    assert aec._blocks == blocks_before
    assert np.array_equal(aec._w, w_before)
    assert aec._frames == 0
    assert not np.any(aec._refbuf)
    for i in range(12):
        aec.process(mic[i * FRAME : (i + 1) * FRAME])
        if aec.ready:
            break
    assert aec.ready


def test_ready_is_false_immediately_and_true_after_about_400ms():
    ref = _ref_signal(1.0)
    delay = 3000
    echo = np.zeros_like(ref)
    echo[delay:] = 0.4 * ref[:-delay]
    aec = EchoCanceller()
    aec.start_reference(ref)
    aec.process(echo[:FRAME])
    assert not aec.ready
    for i in range(1, 11):
        aec.process(echo[i * FRAME : (i + 1) * FRAME])
    assert aec.ready


def test_early_double_talk_keeps_speech_and_stays_finite():
    ref = _ref_signal(1.0)
    delay = 2000
    rng = np.random.default_rng(4)
    echo = np.zeros_like(ref)
    echo[delay:] = 0.35 * ref[:-delay]
    mic = echo + (rng.standard_normal(len(ref)) * 0.002).astype(np.float32)
    t = np.arange(FRAME) / SR
    near = (0.08 * np.sqrt(2) * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)
    aec = EchoCanceller()
    aec.start_reference(ref)
    outs = []
    for i in range(12):
        sl = slice(i * FRAME, (i + 1) * FRAME)
        outs.append(aec.process((mic[sl] + near).astype(np.float32)))
    out = np.concatenate(outs)
    assert np.all(np.isfinite(out))
    assert np.sqrt(np.mean(out[-5 * FRAME :] ** 2)) > 0.03
    assert np.all(np.isfinite(aec._w))
    assert np.max(np.abs(aec._w)) <= 4.0


def test_reconverges_after_mid_double_talk():
    ref = _ref_signal(3.2)
    delay = 3000
    rng = np.random.default_rng(5)
    echo = np.zeros_like(ref)
    echo[delay:] = 0.4 * ref[:-delay]
    mic = echo + (rng.standard_normal(len(ref)) * 0.002).astype(np.float32)
    aec = EchoCanceller()
    aec.start_reference(ref)
    for i in range(50):
        aec.process(mic[i * FRAME : (i + 1) * FRAME])
    near = (0.25 * np.sqrt(2) * np.sin(2 * np.pi * 180.0 * np.arange(FRAME) / SR)).astype(np.float32)
    for i in range(50, 60):
        sl = slice(i * FRAME, (i + 1) * FRAME)
        aec.process((mic[sl] + near).astype(np.float32))
    outs = []
    for i in range(60, 80):
        outs.append(aec.process(mic[i * FRAME : (i + 1) * FRAME]))
    res = np.concatenate(outs[-10:])
    start = 80 * FRAME - len(res)
    echo_tail = echo[start : 80 * FRAME]
    assert np.sqrt(np.mean(res**2)) <= 0.3 * np.sqrt(np.mean(echo_tail**2))


def test_nan_and_huge_inputs_stay_bounded():
    ref = _ref_signal(0.6)
    ref[100] = np.nan
    ref[200] = np.inf
    ref[300] = 1e6
    mic = np.zeros_like(ref)
    mic[2000:] = 0.4 * ref[:-2000]
    mic[50] = np.nan
    mic[60] = 1e6
    aec = EchoCanceller()
    aec.start_reference(ref)
    outs = []
    for i in range(len(ref) // FRAME):
        outs.append(aec.process(mic[i * FRAME : (i + 1) * FRAME]))
    out = np.concatenate(outs)
    assert np.all(np.isfinite(out))
    assert np.max(np.abs(out)) <= 1.0 + 1e-6
    assert np.all(np.isfinite(aec._w))
    assert np.max(np.abs(aec._w)) <= 4.0


def test_reference_delay_change_realigns_and_reduces_residual():
    ref = _ref_signal(3.0)
    rng = np.random.default_rng(6)
    noise = (rng.standard_normal(len(ref)) * 0.002).astype(np.float32)
    echo1 = np.zeros_like(ref)
    echo1[2000:] = 0.4 * ref[:-2000]
    echo2 = np.zeros_like(ref)
    echo2[3500:] = 0.4 * ref[:-3500]
    aec = EchoCanceller()
    aec.start_reference(ref)
    for i in range(45):
        aec.process((echo1 + noise)[i * FRAME : (i + 1) * FRAME])
    assert aec.ready
    aec.start_reference(ref)
    assert not aec.ready
    assert aec.suppress_detection
    mic2 = echo2 + noise
    outs = []
    ready_at = None
    for i in range(60):
        outs.append(aec.process(mic2[i * FRAME : (i + 1) * FRAME]))
        if aec.ready and ready_at is None:
            ready_at = i + 1
    assert ready_at is not None and ready_at <= 30
    assert aec._delay == 3500
    res = np.concatenate(outs[-15:])
    echo_tail = echo2[-len(res) :]
    assert np.sqrt(np.mean(res**2)) <= 0.3 * np.sqrt(np.mean(echo_tail**2))


def test_same_delay_second_reference_recovers_ready_without_resetting_weights():
    ref = _ref_signal(1.0)
    rng = np.random.default_rng(7)
    echo = np.zeros_like(ref)
    echo[2000:] = 0.4 * ref[:-2000]
    mic = echo + (rng.standard_normal(len(ref)) * 0.002).astype(np.float32)
    aec = EchoCanceller()
    aec.start_reference(ref)
    for i in range(20):
        aec.process(mic[i * FRAME : (i + 1) * FRAME])
    assert aec.ready
    w_before = aec._w.copy()
    blocks_before = aec._blocks
    aec.start_reference(ref)
    assert not aec.ready
    assert aec._blocks == blocks_before
    assert np.array_equal(aec._w, w_before)
    ready_at = None
    for i in range(12):
        aec.process(mic[i * FRAME : (i + 1) * FRAME])
        if aec.ready and ready_at is None:
            ready_at = i + 1
    assert ready_at is not None and ready_at <= 12
    assert aec._blocks >= blocks_before
    assert np.linalg.norm(aec._w) > 0.2


def test_uncorrelated_mic_never_locks_delay_and_suppression_is_bounded():
    ref = _ref_signal(1.5)
    rng = np.random.default_rng(8)
    mic = (rng.standard_normal(len(ref)) * 0.05).astype(np.float32)
    aec = EchoCanceller()
    aec.start_reference(ref)
    aec.process(mic[:FRAME])
    assert aec.suppress_detection
    for i in range(1, EchoCanceller.SUPPRESS_MAX_FRAMES):
        aec.process(mic[i * FRAME : (i + 1) * FRAME])
    assert not aec.suppress_detection
    assert not aec._delay_known
    assert not aec.ready
    out = aec.process(mic[EchoCanceller.SUPPRESS_MAX_FRAMES * FRAME : (EchoCanceller.SUPPRESS_MAX_FRAMES + 1) * FRAME])
    assert np.allclose(out, mic[EchoCanceller.SUPPRESS_MAX_FRAMES * FRAME : (EchoCanceller.SUPPRESS_MAX_FRAMES + 1) * FRAME], atol=1e-6)


def test_quiet_reference_reaches_ready_by_time_fallback():
    ref = _ref_signal(2.0) * (0.004 / 0.3)
    ref = ref.astype(np.float32)
    rng = np.random.default_rng(9)
    echo = np.zeros_like(ref)
    echo[2000:] = 0.4 * ref[:-2000]
    mic = echo + (rng.standard_normal(len(ref)) * 0.0001).astype(np.float32)
    aec = EchoCanceller()
    aec.start_reference(ref)
    ready_at = None
    for i in range(35):
        aec.process(mic[i * FRAME : (i + 1) * FRAME])
        if aec.ready and ready_at is None:
            ready_at = i + 1
    assert ready_at is not None and ready_at <= 35
    assert aec._blocks < 16
