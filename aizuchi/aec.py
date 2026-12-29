from __future__ import annotations

import numpy as np

from aizuchi.audio import FRAME_SAMPLES, SAMPLE_RATE


def _sanitize(a: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0).astype(np.float32)


def _rms(a: np.ndarray) -> float:
    if a.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))


class EchoCanceller:
    """Playback-reference AEC: bulk-delay estimate + subblock NLMS."""

    SUPPRESS_MAX_FRAMES = 12

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        taps: int = 1024,
        max_delay_sec: float = 0.6,
        subblock: int = 128,
        mu: float = 0.6,
    ):
        self.sample_rate = int(sample_rate)
        self.taps = int(taps)
        self.max_delay = int(round(max_delay_sec * self.sample_rate))
        self.corr_window = int(round(0.4 * self.sample_rate))
        self.buf_len = self.corr_window + self.max_delay
        self.subblock = int(subblock)
        self.mu = float(mu)
        self._w = np.zeros(self.taps, dtype=np.float32)
        self._delay = 0
        self._delay_known = False
        self._aligned = False
        self._blocks = 0
        self._stable = 0
        self._aligned_frames = 0
        self._suppress_frames = 0
        self._reset_stream()

    def _reset_stream(self) -> None:
        self._active = False
        self._ref: np.ndarray | None = None
        self._ref_pos = 0
        self._refbuf = np.zeros(self.buf_len, dtype=np.float32)
        self._micbuf = np.zeros(self.corr_window, dtype=np.float32)
        self._frames = 0

    @property
    def ready(self) -> bool:
        return self._delay_known and self._aligned and (self._blocks >= 16 or self._aligned_frames >= 25)

    @property
    def suppress_detection(self) -> bool:
        return (
            self._active
            and not self.ready
            and self._suppress_frames < self.SUPPRESS_MAX_FRAMES
        )

    def start_reference(self, samples: np.ndarray) -> None:
        # Same acoustic path within a session: keep delay/filter state, restart only the timeline.
        ref = np.asarray(samples, dtype=np.float32).reshape(-1)
        ref = np.nan_to_num(ref, nan=0.0, posinf=0.0, neginf=0.0)
        self._ref = ref
        self._ref_pos = 0
        self._active = ref.size > 0
        self._refbuf = np.zeros(self.buf_len, dtype=np.float32)
        self._micbuf = np.zeros(self.corr_window, dtype=np.float32)
        self._frames = 0
        self._aligned = False
        self._stable = 0
        self._aligned_frames = 0
        self._suppress_frames = 0

    def stop_reference(self) -> None:
        self._active = False
        self._ref = None
        self._ref_pos = 0

    def _estimate_delay(self) -> int | None:
        if _rms(self._refbuf) < 1e-4 or _rms(self._micbuf) < 1e-5:
            return None
        r = self._refbuf.astype(np.float64)
        m = self._micbuf.astype(np.float64)
        nfft = 1 << int(np.ceil(np.log2(len(r) + len(m) - 1)))
        corr = np.fft.irfft(np.fft.rfft(r, nfft) * np.conj(np.fft.rfft(m, nfft)), nfft)
        corr = corr[: len(r) - len(m) + 1]
        cs = np.concatenate(([0.0], np.cumsum(r * r)))
        seg_energy = cs[len(m) : len(m) + len(corr)] - cs[: len(corr)]
        m2 = float(np.sum(m * m))
        coef = corr / np.sqrt(seg_energy * m2 + 1e-12)
        k = int(np.argmax(np.abs(coef)))
        peak = float(abs(coef[k]))
        if peak < 0.3:
            return None
        mask = np.ones(len(coef), dtype=bool)
        mask[max(0, k - 32) : k + 33] = False
        second = float(np.max(np.abs(coef[mask]))) if np.any(mask) else 0.0
        if second > 0.0 and peak < 1.5 * second:
            return None
        delay = self.max_delay - k
        return int(np.clip(delay, 0, self.max_delay))

    def process(self, frame: np.ndarray) -> np.ndarray:
        x = np.asarray(frame, dtype=np.float32).reshape(-1)
        if not self._active or self._ref is None or x.size == 0:
            return x
        if self._ref_pos >= self._ref.size:
            self.stop_reference()
            return x
        self._suppress_frames += 1
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        n = x.size
        ref_slice = self._ref[self._ref_pos : self._ref_pos + n]
        self._ref_pos += n
        if ref_slice.size < n:
            ref_pad = np.zeros(n, dtype=np.float32)
            ref_pad[: ref_slice.size] = ref_slice
            ref_slice = ref_pad
        self._refbuf = np.concatenate((self._refbuf[n:], ref_slice))
        if n >= self.corr_window:
            self._micbuf = x[-self.corr_window :].copy()
        else:
            self._micbuf = np.concatenate((self._micbuf[n:], x))
        self._frames += 1

        interval = 2 if not self._aligned else (4 if (not self._delay_known or self._stable < 2) else 25)
        if self._frames >= 4 and self._frames % interval == 0:
            est = self._estimate_delay()
            if est is not None:
                if not self._delay_known:
                    self._delay = est
                    self._delay_known = True
                    self._aligned = True
                    self._blocks = 0
                    self._stable = 0
                    self._aligned_frames = 0
                elif abs(est - self._delay) > 64:
                    self._delay = est
                    self._w[:] = 0.0
                    self._blocks = 0
                    self._stable = 0
                    self._aligned = True
                    self._aligned_frames = 0
                    self._suppress_frames = 0
                else:
                    self._aligned = True
                    self._stable = min(self._stable + 1, 2)
        if self._aligned:
            self._aligned_frames += 1

        if not self._delay_known:
            return _sanitize(x)

        out = np.empty(n, dtype=np.float32)
        taps = self.taps
        b_max = self.subblock
        nfft = 1 << (b_max + taps - 2).bit_length()
        for off in range(0, n, b_max):
            b = min(b_max, n - off)
            start = self.buf_len - n + off - self._delay - taps + 1
            if start < 0:
                out[off : off + b] = x[off : off + b]
                continue
            x_win = self._refbuf[start : start + b + taps - 1]
            x_f = np.fft.rfft(x_win, nfft)
            w_f = np.fft.rfft(self._w, nfft)
            y_full = np.fft.irfft(x_f * w_f, nfft)
            y = y_full[taps - 1 : taps - 1 + b].astype(np.float32)
            mic_b = x[off : off + b]
            e = mic_b - y
            out[off : off + b] = e

            cs = np.concatenate(([0.0], np.cumsum(x_win.astype(np.float64) ** 2)))
            denom = float(np.mean(cs[taps : taps + b] - cs[:b]))
            ref_rms = np.sqrt(denom / max(taps, 1))
            mic_rms = _rms(mic_b)
            if ref_rms < 0.01 or mic_rms < 1e-5:
                continue
            rms_y = _rms(y)
            # Known compromise: near-end at or below echo level does not freeze adaptation.
            if self._blocks >= 80 and rms_y > 0.005 and mic_rms > 2.0 * rms_y:
                continue
            g = np.correlate(x_win, e, mode="valid")[::-1].astype(np.float32)
            if not np.all(np.isfinite(g)):
                continue
            self._w += (self.mu * g / (denom + 1e-9)).astype(np.float32)
            self._w = np.clip(np.nan_to_num(self._w, nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)
            self._blocks += 1

        if not self.ready:
            return _sanitize(x)
        return _sanitize(out)
