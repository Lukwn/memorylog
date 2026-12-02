"""Streaming conversion of device audio to 16 kHz mono float32 (numpy only)."""

from __future__ import annotations

import numpy as np

TARGET_RATE = 16_000
_TAPS = 63


def to_mono(frames: np.ndarray, channels: int) -> np.ndarray:
    """Interleaved float32 frames -> mono float32."""
    if channels <= 1:
        return frames.astype(np.float32, copy=False)
    return frames.reshape(-1, channels).mean(axis=1, dtype=np.float32)


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


class Resampler:
    """Low-pass FIR followed by fractional decimation, keeping state across blocks.

    For 48 kHz input the step is exactly 3, so output samples fall on input
    samples; other rates use linear interpolation after the anti-alias filter.
    """

    def __init__(self, rate_in: int, rate_out: int = TARGET_RATE) -> None:
        self.rate_in = rate_in
        self.rate_out = rate_out
        self._step = rate_in / rate_out
        cutoff = 0.9 * (rate_out / 2) / rate_in  # cycles per input sample
        n = np.arange(_TAPS) - (_TAPS - 1) / 2
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(_TAPS)
        self._h = (h / h.sum()).astype(np.float32)
        self._history = np.zeros(_TAPS - 1, dtype=np.float32)
        self._pos = 0.0  # position of the next output sample within the next block

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.rate_in == self.rate_out:
            return x.astype(np.float32, copy=False)
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        buf = np.concatenate([self._history, x.astype(np.float32, copy=False)])
        self._history = buf[-(_TAPS - 1) :]
        filtered = np.convolve(buf, self._h, mode="valid")  # same length as x
        positions = np.arange(self._pos, filtered.size, self._step)
        out = np.interp(positions, np.arange(filtered.size), filtered).astype(np.float32)
        next_pos = (positions[-1] + self._step) if positions.size else self._pos
        self._pos = next_pos - filtered.size
        return out
