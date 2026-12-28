from __future__ import annotations

from collections import deque
import numpy as np

SAMPLE_RATE = 16000
FRAME_SAMPLES = 640  # 40ms
FRAME_SEC = FRAME_SAMPLES / SAMPLE_RATE
DEFAULT_VAD_THRESHOLD = 0.02


def rms(frame) -> float:
    a = np.asarray(frame, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(a * a)))


def pcm16_to_float32(data: bytes) -> np.ndarray:
    if len(data) % 2:
        data = data[:-1]
    if not data:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float32_to_pcm16(samples) -> bytes:
    a = np.asarray(samples, dtype=np.float32).reshape(-1)
    return (np.clip(a, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def resample_to_16k(audio, sr: int, target: int = SAMPLE_RATE) -> np.ndarray:
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if int(sr) == int(target):
        return a
    if a.size == 0:
        return a
    n_out = int(round(len(a) * target / sr))
    x_old = np.linspace(0.0, 1.0, len(a), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, a).astype(np.float32)


class TurnDetector:
    """RMS VAD + silence-based end-of-turn detector."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        threshold: float = DEFAULT_VAD_THRESHOLD,
        silence_sec: float = 0.8,
        preroll_frames: int = 3,
    ):
        self.sample_rate = int(sample_rate)
        self.threshold = float(threshold)
        self.silence_samples_target = int(round(float(silence_sec) * self.sample_rate))
        self.preroll_frames = int(preroll_frames)
        self.reset()

    def reset(self) -> None:
        self._pre = deque(maxlen=max(0, self.preroll_frames))
        self._chunks: list[np.ndarray] = []
        self._in_speech = False
        self._silence_samples = 0
        self.speech_samples = 0
        self._ready: np.ndarray | None = None

    def push(self, frame) -> bool:
        a = np.asarray(frame, dtype=np.float32).reshape(-1)
        if a.size == 0:
            return False
        if rms(a) > self.threshold:
            if not self._in_speech:
                self._in_speech = True
                self._chunks = list(self._pre)
                self._pre.clear()
            self._chunks.append(a)
            self.speech_samples += a.size
            self._silence_samples = 0
            return False
        if self._in_speech:
            self._chunks.append(a)
            self._silence_samples += a.size
            if self._silence_samples >= self.silence_samples_target:
                self._ready = (
                    np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)
                )
                self._chunks = []
                self._in_speech = False
                self._silence_samples = 0
                self.speech_samples = 0
                self._pre.clear()
                return True
            return False
        self._pre.append(a)
        return False

    def take_utterance(self) -> np.ndarray | None:
        utt = self._ready
        self._ready = None
        return utt
