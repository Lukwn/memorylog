"""Energy gate and segmentation of a 16 kHz stream into chunks cut at silences."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from memorylog.audio.resample import TARGET_RATE, HighPassFilter

FRAME = 480  # 30 ms at 16 kHz
_FRAME_MS = FRAME * 1000 / TARGET_RATE
_PREROLL_FRAMES = 5  # keep 150 ms before voice onset so first syllables are not clipped
_TAIL_FRAMES = 10  # keep 300 ms of trailing silence for context
_LOOKBACK_FRAMES = 100  # look for a cut point in the last 3 s of a full chunk
_GAP_RESET_MS = 100.0  # packet gap threshold to resync timestamps (e.g. WASAPI loopback resume)
# Adaptive noise floor: 20th percentile of the last 10 s of frame levels,
# recomputed every second; ready after 300 ms. Capped so that normal speech
# (RMS ~0.02-0.2) always counts as sound even in a noisy room.
_NOISE_WINDOW_FRAMES = 333
_NOISE_UPDATE_FRAMES = 33
_NOISE_WARMUP_FRAMES = 10
_NOISE_PERCENTILE = 20
_MAX_ADAPTIVE_THRESHOLD = 0.03


@dataclass
class Chunk:
    start_ts: int
    end_ts: int
    samples: np.ndarray  # float32, 16 kHz mono

    @property
    def duration_s(self) -> float:
        return self.samples.size / TARGET_RATE


class Chunker:
    """Collects loud frames into chunks.

    A chunk starts at the first loud frame (with a short leading pre-roll so
    word onsets are not clipped), ends after `silence_gap_s` of quiet frames
    (keeping a short tail) or, when it reaches `max_chunk_s`, at the quietest
    point of its last 3 s (the remainder starts the next chunk). Chunks whose
    loud part is shorter than `min_loud_s` (clicks, notification sounds) are dropped.
    """

    def __init__(
        self,
        silence_rms: float,
        max_chunk_s: float,
        silence_gap_s: float,
        min_loud_s: float = 0.5,
        adaptive: bool = False,
        noise_factor: float = 3.0,
        highpass: bool | None = None,
        preroll_frames: int = _PREROLL_FRAMES,
    ) -> None:
        self._silence_rms = silence_rms
        # Adaptive gate (microphones): "loud" means clearly above the recent noise
        # floor, not above a fixed level, since a mic always picks up room noise.
        # Not for loopback: it sends no packets while silent, so its "floor" would
        # be measured on the sound itself.
        self._adaptive = adaptive
        self._noise_factor = noise_factor
        self._recent: deque[float] = deque(maxlen=_NOISE_WINDOW_FRAMES)
        self._since_update = 0
        self.threshold = math.inf if adaptive else silence_rms
        use_hp = adaptive if highpass is None else highpass
        self._highpass = HighPassFilter(100.0, TARGET_RATE) if use_hp else None
        self._max_frames = int(max_chunk_s * 1000 / _FRAME_MS)
        self._gap_frames = max(1, int(silence_gap_s * 1000 / _FRAME_MS))
        self._min_loud_frames = int(min_loud_s * 1000 / _FRAME_MS)
        self._preroll: deque[tuple[np.ndarray, float, float]] = deque(maxlen=max(0, preroll_frames))
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_start = 0.0
        self._frames: list[np.ndarray] = []
        self._rms: list[float] = []
        self._chunk_start = 0.0
        self._loud = 0
        self._quiet_run = 0
        self.last_loud_ts = 0.0

    def feed(self, samples: np.ndarray, end_ts: int) -> list[Chunk]:
        """Add 16 kHz samples whose last sample was captured at `end_ts` (ms)."""
        if samples.size == 0:
            return []
        if self._highpass is not None:
            samples = self._highpass.process(samples)
        start_ts = end_ts - samples.size * 1000 / TARGET_RATE
        out: list[Chunk] = []
        if self._pending.size > 0:
            expected_start = self._pending_start + self._pending.size * 1000 / TARGET_RATE
            gap_ms = start_ts - expected_start
            if abs(gap_ms) > _GAP_RESET_MS:
                # Discontinuity (e.g. WASAPI loopback paused while nothing played):
                # flush any open chunk if the silence gap elapsed, and discard stale
                # fractional samples so new chunks never inherit an old timestamp.
                if self._frames and gap_ms >= self._gap_frames * _FRAME_MS:
                    flushed = self._close(trim_quiet=True)
                    if flushed is not None:
                        out.append(flushed)
                self._pending = np.zeros(0, dtype=np.float32)
                self._preroll.clear()
                self._pending_start = start_ts
            else:
                self._pending_start = start_ts - self._pending.size * 1000 / TARGET_RATE
        else:
            if self._frames and self._chunk_start > 0:
                expected_next = self._chunk_start + len(self._frames) * _FRAME_MS
                if start_ts - expected_next >= self._gap_frames * _FRAME_MS:
                    flushed = self._close(trim_quiet=True)
                    if flushed is not None:
                        out.append(flushed)
            if self._preroll and start_ts - (self._preroll[-1][2] + _FRAME_MS) > _GAP_RESET_MS:
                self._preroll.clear()
            self._pending_start = start_ts
        buf = np.concatenate([self._pending, samples]) if self._pending.size else samples
        n_frames = buf.size // FRAME
        for i in range(n_frames):
            frame = buf[i * FRAME : (i + 1) * FRAME]
            ts = self._pending_start + i * _FRAME_MS
            chunk = self._frame(frame, ts)
            if chunk is not None:
                out.append(chunk)
        self._pending = buf[n_frames * FRAME :].copy()
        self._pending_start += n_frames * _FRAME_MS
        return out

    def _update_threshold(self, rms: float) -> None:
        self._recent.append(rms)
        self._since_update += 1
        warming_up = self.threshold == math.inf and len(self._recent) >= _NOISE_WARMUP_FRAMES
        if warming_up or self._since_update >= _NOISE_UPDATE_FRAMES:
            floor = float(np.percentile(self._recent, _NOISE_PERCENTILE))
            self.threshold = min(
                _MAX_ADAPTIVE_THRESHOLD, max(self._silence_rms, floor * self._noise_factor)
            )
            self._since_update = 0

    def _is_loud(self, rms: float) -> bool:
        return rms > self.threshold

    def _frame(self, frame: np.ndarray, ts: float) -> Chunk | None:
        rms = float(np.sqrt(np.mean(frame * frame)))
        if self._adaptive:
            self._update_threshold(rms)
        loud = self._is_loud(rms)
        if loud:
            self.last_loud_ts = ts + _FRAME_MS
        if not self._frames:
            if not loud:
                if self._preroll.maxlen:
                    self._preroll.append((frame, rms, ts))
                return None
            if self._preroll:
                self._chunk_start = self._preroll[0][2]
                for p_frame, p_rms, _ in self._preroll:
                    self._frames.append(p_frame)
                    self._rms.append(p_rms)
                self._preroll.clear()
            else:
                self._chunk_start = ts
        self._frames.append(frame)
        self._rms.append(rms)
        if loud:
            self._loud += 1
            self._quiet_run = 0
        else:
            self._quiet_run += 1
        if self._quiet_run >= self._gap_frames:
            return self._close(trim_quiet=True)
        if len(self._frames) >= self._max_frames:
            return self._split()
        return None

    def _make_chunk(self, frames: list[np.ndarray], loud: int) -> Chunk | None:
        if loud < self._min_loud_frames or not frames:
            return None
        start = round(self._chunk_start)
        return Chunk(start, start + round(len(frames) * _FRAME_MS), np.concatenate(frames))

    def _close(self, trim_quiet: bool) -> Chunk | None:
        frames = self._frames
        if trim_quiet:
            frames = frames[: len(frames) - self._quiet_run + _TAIL_FRAMES]
        chunk = self._make_chunk(frames, self._loud)
        self._frames = []
        self._rms = []
        self._loud = 0
        self._quiet_run = 0
        self._preroll.clear()
        return chunk

    def _split(self) -> Chunk | None:
        """Cut a chunk that reached the maximum length at the quietest point of its
        last seconds (usually a pause between words), carrying the rest over.

        Continuous speech has no long silence, so a hard cut would often split a
        word in two and Whisper would mistranscribe both halves.
        """
        n = len(self._frames)
        look = min(_LOOKBACK_FRAMES, n - 1)
        energy = np.pad(np.array(self._rms[n - look :]), 1, mode="edge")
        smooth = np.convolve(energy, np.ones(3) / 3, mode="valid")  # 90 ms window
        valley = look - 1 - int(np.argmin(smooth[::-1]))  # latest minimum: keep chunks long
        if smooth[valley] < 0.5 * float(np.median(smooth)):
            cut = n - look + valley + 1  # the valley frame ends this chunk
        else:
            cut = n  # no real pause (music, constant noise): plain cut
        head_rms, tail_rms = self._rms[:cut], self._rms[cut:]
        chunk = self._make_chunk(self._frames[:cut], sum(self._is_loud(r) for r in head_rms))
        self._chunk_start += cut * _FRAME_MS
        self._frames = self._frames[cut:]
        self._rms = tail_rms
        self._loud = sum(self._is_loud(r) for r in tail_rms)
        self._quiet_run = 0
        for r in reversed(tail_rms):
            if self._is_loud(r):
                break
            self._quiet_run += 1
        if self._loud == 0:
            self._frames, self._rms, self._quiet_run = [], [], 0
        return chunk

    def flush(self) -> Chunk | None:
        chunk = self._close(trim_quiet=True) if self._frames else None
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_start = 0.0
        self._preroll.clear()
        return chunk

    def reset(self) -> None:
        """Drop everything buffered (pause, lock, device change)."""
        self._frames = []
        self._rms = []
        self._loud = 0
        self._quiet_run = 0
        self._preroll.clear()
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_start = 0.0
        if self._highpass is not None:
            self._highpass.reset()
