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


class HighPassFilter:
    """Streaming first-order IIR high-pass filter (pure NumPy, ~100 Hz default).

    Removes low-frequency desk rumble and mains hum from microphone audio
    without touching higher speech frequencies. Uses sub-blocked exact recurrence
    for vectorized speed and numerical stability across arbitrary block sizes.
    """

    _BLOCK = 64

    def __init__(self, cutoff_hz: float = 100.0, rate: int = TARGET_RATE) -> None:
        self.cutoff_hz = cutoff_hz
        self.rate = rate
        self._alpha = float(1.0 / (1.0 + 2.0 * np.pi * cutoff_hz / rate))
        idx = np.arange(self._BLOCK)
        diff = idx[:, None] - idx[None, :]
        # Lower-triangular recurrence matrix L[i, j] = alpha^(i - j) for i >= j.
        self._mat = np.where(diff >= 0, self._alpha ** np.maximum(diff, 0), 0.0)
        self._pow = self._alpha ** (idx + 1)
        self._x_prev = 0.0
        self._y_prev = 0.0

    def reset(self) -> None:
        self._x_prev = 0.0
        self._y_prev = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return x.astype(np.float32, copy=False)
        xf = np.asarray(x, dtype=np.float64)
        # First difference scaled by alpha: d[n] = alpha * (x[n] - x[n-1])
        d = np.empty_like(xf)
        d[0] = self._alpha * (xf[0] - self._x_prev)
        if xf.size > 1:
            d[1:] = self._alpha * np.diff(xf)
        self._x_prev = float(xf[-1])

        out = np.empty_like(xf)
        n = xf.size
        b = self._BLOCK
        full = (n // b) * b
        y_prev = self._y_prev

        if full:
            blocks = d[:full].reshape(-1, b)
            local = blocks @ self._mat.T
            out_blocks = out[:full].reshape(-1, b)
            for i in range(local.shape[0]):
                row = local[i] + self._pow * y_prev
                out_blocks[i] = row
                y_prev = float(row[-1])

        rem = n - full
        if rem:
            tail = self._mat[:rem, :rem] @ d[full:] + self._pow[:rem] * y_prev
            out[full:] = tail
            y_prev = float(tail[-1])

        self._y_prev = y_prev
        return out.astype(np.float32)
