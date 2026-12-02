"""Pure-NumPy acoustic echo pre-filter for dropping speaker bleed before Whisper."""

from __future__ import annotations

import threading
from collections import deque

import numpy as np

from memorylog.audio.resample import TARGET_RATE

_MIN_DURATION_S = 0.3
_MIN_MIC_RMS = 0.002
_MIN_SYS_RMS = 0.005
_ENV_FRAME_MS = 10
_WAVE_DECIM = 4  # 16 kHz -> 4 kHz for fast waveform FFT cross-correlation
_BURST_FRAMES = 30  # 300 ms of contiguous unexplained near-end speech preserves the chunk
_SUBBANDS = ((2, 7), (7, 16), (16, 34), (34, 70))  # 200-700, 700-1600, 1600-3400, 3400-7000 Hz
_EPS = 1e-12


class SystemAudioBuffer:
    """Rolling timestamped ring buffer of recent 16 kHz system loopback audio.

    Stores timestamped blocks (bounded to ~35 s ≈ 2.2 MB) rather than a flat
    array because WASAPI loopback stops delivering packets during silence.
    """

    def __init__(self, max_seconds: float = 35.0, rate: int = TARGET_RATE) -> None:
        self._max_ms = int(max_seconds * 1000)
        self._rate = rate
        self._blocks: deque[tuple[int, int, np.ndarray]] = deque()
        self._lock = threading.Lock()

    def push(self, samples: np.ndarray, end_ts: int) -> None:
        if samples.size == 0:
            return
        arr = np.asarray(samples, dtype=np.float32)
        dur_ms = round(arr.size * 1000 / self._rate)
        start_ts = end_ts - dur_ms
        cutoff = end_ts - self._max_ms
        with self._lock:
            self._blocks.append((start_ts, end_ts, arr.copy()))
            while self._blocks and self._blocks[0][1] < cutoff:
                self._blocks.popleft()

    def clear(self) -> None:
        with self._lock:
            self._blocks.clear()

    def slice(self, start_ts: int, end_ts: int) -> np.ndarray:
        """Return 16 kHz system audio covering [start_ts, end_ts], zero-filled in gaps."""
        if end_ts <= start_ts:
            return np.zeros(0, dtype=np.float32)
        total_samples = round((end_ts - start_ts) * self._rate / 1000)
        if total_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        out = np.zeros(total_samples, dtype=np.float32)
        with self._lock:
            blocks = list(self._blocks)
        for b_start, b_end, arr in blocks:
            if b_end <= start_ts or b_start >= end_ts:
                continue
            dst_off = round((b_start - start_ts) * self._rate / 1000)
            src_off = 0
            if dst_off < 0:
                src_off = -dst_off
                dst_off = 0
            copy_len = min(arr.size - src_off, total_samples - dst_off)
            if copy_len > 0:
                out[dst_off : dst_off + copy_len] = arr[src_off : src_off + copy_len]
        return out


def _rms_envelope(x: np.ndarray, frame_samples: int) -> np.ndarray:
    n_frames = x.size // frame_samples
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float64)
    framed = x[: n_frames * frame_samples].reshape(n_frames, frame_samples).astype(np.float64)
    return np.sqrt(np.mean(framed * framed, axis=1))


def _fft_xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Linear cross-correlation c[k] = sum_n a[n + k] * b[n] for k >= 0 via FFT."""
    n = a.size + b.size - 1
    size = 1 << (n - 1).bit_length()
    fa = np.fft.rfft(a, size)
    fb = np.fft.rfft(b, size)
    return np.fft.irfft(fa * np.conj(fb), size)


def _has_near_end_burst(mic_env: np.ndarray, pred_env: np.ndarray) -> bool:
    """True if >= 300 ms of contiguous frames have strong energy above predicted echo."""
    if mic_env.size < _BURST_FRAMES:
        return False
    floor = max(0.008, float(np.percentile(mic_env, 15)) * 2.0)
    near_end = (mic_env > floor) & (mic_env > 1.8 * pred_env + 0.004)
    run = 0
    for flag in near_end:
        if flag:
            run += 1
            if run >= _BURST_FRAMES:
                return True
        else:
            run = 0
    return False


def _align_pair(
    mic: np.ndarray, sys: np.ndarray, lag: int, pre_pad: int
) -> tuple[np.ndarray, np.ndarray]:
    if pre_pad > 0:
        start = pre_pad - lag
        if start < 0:
            skip = -start
            end = min(sys.size, mic.size - skip)
            return mic[skip : skip + end], sys[:end]
        end = min(sys.size, start + mic.size)
        return mic[: end - start], sys[start:end]
    if lag >= 0:
        n = min(mic.size - lag, sys.size)
        if n <= 0:
            return np.zeros(0, dtype=mic.dtype), np.zeros(0, dtype=sys.dtype)
        return mic[lag : lag + n], sys[:n]
    shift = -lag
    n = min(mic.size, sys.size - shift)
    if n <= 0:
        return np.zeros(0, dtype=mic.dtype), np.zeros(0, dtype=sys.dtype)
    return mic[:n], sys[shift : shift + n]


def _check_waveform_echo(
    mic: np.ndarray,
    sys: np.ndarray,
    sample_rate: int,
    max_lag_samples: int,
    pre_pad_samples: int,
    corr_threshold: float,
    max_excess_ratio: float,
) -> bool:
    # Block-average by 4x (16 kHz -> 4 kHz) for fast FFT correlation.
    m_n = mic.size // _WAVE_DECIM
    s_n = sys.size // _WAVE_DECIM
    if m_n < 100 or s_n < 100:
        return False
    m = mic[: m_n * _WAVE_DECIM].reshape(m_n, _WAVE_DECIM).mean(axis=1).astype(np.float64)
    s = sys[: s_n * _WAVE_DECIM].reshape(s_n, _WAVE_DECIM).mean(axis=1).astype(np.float64)
    m -= m.mean()
    s -= s.mean()

    max_lag = max_lag_samples // _WAVE_DECIM
    pre_pad = pre_pad_samples // _WAVE_DECIM
    cc = _fft_xcorr(m, s)
    if pre_pad > 0:
        # lag >= 0 aligns s shifted left by (pre_pad - lag), i.e. xcorr index (lag - pre_pad).
        lags = range(0, min(max_lag, pre_pad) + 1)
        best_lag = max(lags, key=lambda lg: abs(cc[(lg - pre_pad) % cc.size]))
    else:
        lim = min(max_lag, m.size - 1)
        best_lag = int(np.argmax(np.abs(cc[: lim + 1])))

    ma, sa = _align_pair(m, s, best_lag, pre_pad)
    if ma.size < 100:
        return False
    m_energy = float(np.dot(ma, ma))
    s_energy = float(np.dot(sa, sa))
    if m_energy <= _EPS or s_energy <= _EPS:
        return False
    dot = float(np.dot(ma, sa))
    corr = abs(dot) / np.sqrt(m_energy * s_energy)
    if corr < corr_threshold:
        return False
    gain = dot / s_energy
    residual = ma - gain * sa
    res_ratio = float(np.dot(residual, residual)) / m_energy
    if res_ratio > max_excess_ratio:
        return False
    # Double-talk guard on 10 ms envelopes at the matched lag.
    env_frame = max(1, (sample_rate // _WAVE_DECIM) * _ENV_FRAME_MS // 1000)
    em = _rms_envelope(ma, env_frame)
    ep = _rms_envelope(abs(gain) * sa, env_frame)
    return not _has_near_end_burst(em, ep)


def _subband_envelopes(x: np.ndarray, frame_samples: int) -> np.ndarray:
    """Return (n_bands, n_frames) RMS envelopes across speech sub-bands via batched rfft."""
    n_frames = x.size // frame_samples
    if n_frames <= 0:
        return np.zeros((len(_SUBBANDS), 0), dtype=np.float64)
    framed = x[: n_frames * frame_samples].reshape(n_frames, frame_samples).astype(np.float64)
    spec = np.abs(np.fft.rfft(framed, axis=1))
    n_bins = spec.shape[1]
    bands = np.zeros((len(_SUBBANDS), n_frames), dtype=np.float64)
    for i, (lo, hi) in enumerate(_SUBBANDS):
        hi_c = min(hi, n_bins)
        if lo < hi_c:
            part = spec[:, lo:hi_c]
            bands[i] = np.sqrt(np.mean(part * part, axis=1))
    return bands


def _subband_spectral_match(
    mic: np.ndarray,
    sys: np.ndarray,
    frame: int,
    best_lag: int,
    pre_pad: int,
    min_corr: float,
) -> bool:
    """Verify echo consistency across vocal sub-bands (rejects different speakers)."""
    bm = _subband_envelopes(mic, frame)
    bs = _subband_envelopes(sys, frame)
    if bm.shape[1] < 20 or bs.shape[1] < 20:
        return True
    # Also check narrow spectral shape consistency across 100 Hz bins (200..4000 Hz)
    # so different-pitch speakers with identical syllable cadence are rejected.
    weighted_corr = 0.0
    total_weight = 0.0
    for b in range(bm.shape[0]):
        ma, sa = _align_pair(bm[b], bs[b], best_lag, pre_pad)
        if ma.size < 20:
            continue
        m_en = float(np.dot(ma, ma))
        s_en = float(np.dot(sa, sa))
        if m_en <= _EPS:
            continue
        if s_en <= _EPS:
            # Significant mic energy in a band where system is silent -> near-end voice.
            return False
        ma0 = ma - ma.mean()
        sa0 = sa - sa.mean()
        denom = float(np.sqrt(np.dot(ma0, ma0) * np.dot(sa0, sa0)))
        corr = float(np.dot(ma0, sa0)) / denom if denom > _EPS else 0.0
        weighted_corr += corr * m_en
        total_weight += m_en
    if total_weight <= _EPS or (weighted_corr / total_weight) < min_corr:
        return False

    # Check fine-grained (100 Hz bin) magnitude spectrum similarity on aligned frames:
    # speaker EQ varies smoothly, while a different voice has distinct pitch/formant peaks.
    m_samp, s_samp = _align_pair(mic, sys, best_lag * frame, pre_pad * frame)
    n_f = min(m_samp.size, s_samp.size) // frame
    if n_f < 20:
        return True
    ms = np.abs(np.fft.rfft(m_samp[: n_f * frame].reshape(n_f, frame), axis=1))[:, 2:40]
    ss = np.abs(np.fft.rfft(s_samp[: n_f * frame].reshape(n_f, frame), axis=1))[:, 2:40]
    m_prof = np.mean(ms, axis=0)
    s_prof = np.mean(ss, axis=0)
    prof_denom = float(np.sqrt(np.dot(m_prof, m_prof) * np.dot(s_prof, s_prof)))
    if prof_denom <= _EPS:
        return False
    return (float(np.dot(m_prof, s_prof)) / prof_denom) >= 0.75


def _check_envelope_echo(
    mic: np.ndarray,
    sys: np.ndarray,
    sample_rate: int,
    max_lag_samples: int,
    pre_pad_samples: int,
    corr_threshold: float,
    max_excess_ratio: float,
) -> bool:
    frame = max(1, sample_rate * _ENV_FRAME_MS // 1000)
    em = _rms_envelope(mic, frame)
    es = _rms_envelope(sys, frame)
    if em.size < 20 or es.size < 20:
        return False
    if float(np.std(em)) < 1e-4 or float(np.std(es)) < 1e-4:
        return False

    em0 = em - em.mean()
    es0 = es - es.mean()
    cc = _fft_xcorr(em0, es0)
    max_lag = max(1, max_lag_samples // frame)
    pre_pad = pre_pad_samples // frame
    min_lag = -2  # allow up to 20 ms callback timestamp jitter

    if pre_pad > 0:
        lags = range(max(min_lag, -(es.size - pre_pad - 1)), min(max_lag, pre_pad) + 1)
        best_lag = max(lags, key=lambda lg: cc[(lg - pre_pad) % cc.size])
    else:
        lags = range(max(min_lag, -(es.size - 20)), min(max_lag, em.size - 20) + 1)
        best_lag = max(lags, key=lambda lg: cc[lg % cc.size])

    ma, sa = _align_pair(em, es, best_lag, pre_pad)
    if ma.size < 20:
        return False
    ma0 = ma - ma.mean()
    sa0 = sa - sa.mean()
    denom = float(np.sqrt(np.dot(ma0, ma0) * np.dot(sa0, sa0)))
    if denom <= _EPS:
        return False
    corr = float(np.dot(ma0, sa0)) / denom
    if corr < corr_threshold:
        return False

    s_energy = float(np.dot(sa, sa))
    m_energy = float(np.dot(ma, ma))
    if s_energy <= _EPS or m_energy <= _EPS:
        return False
    gain = max(0.0, float(np.dot(ma, sa)) / s_energy)
    pred = gain * sa
    excess = np.maximum(0.0, ma - pred)
    excess_ratio = float(np.dot(excess, excess)) / m_energy
    if excess_ratio > max_excess_ratio:
        return False
    if _has_near_end_burst(ma, pred):
        return False
    return _subband_spectral_match(
        mic, sys, frame, best_lag, pre_pad, max(0.65, corr_threshold - 0.07)
    )


def is_acoustic_echo(
    mic_16k: np.ndarray,
    sys_16k: np.ndarray,
    *,
    sample_rate: int = TARGET_RATE,
    max_lag_ms: float = 150.0,
    pre_pad_ms: float = 0.0,
    corr_threshold: float = 0.72,
    max_excess_ratio: float = 0.25,
) -> bool:
    """Conservatively detect whether a mic chunk is pure speaker-bleed echo of system audio.

    Checks delays in [0, max_lag_ms] using both downsampled waveform FFT cross-correlation
    and 10 ms RMS envelope cross-correlation (robust to room reverb and speaker coloration).
    Protected by residual-energy and 300 ms near-end burst guards so genuine user speech or
    double-talk is never dropped.
    """
    mic = np.asarray(mic_16k, dtype=np.float32)
    sys = np.asarray(sys_16k, dtype=np.float32)
    min_samples = int(_MIN_DURATION_S * sample_rate)
    if mic.size < min_samples or sys.size < min_samples:
        return False
    if float(np.sqrt(np.mean(mic * mic))) < _MIN_MIC_RMS:
        return False
    if float(np.sqrt(np.mean(sys * sys))) < _MIN_SYS_RMS:
        return False

    max_lag_samples = int(round(max_lag_ms * sample_rate / 1000.0))
    pre_pad_samples = int(round(pre_pad_ms * sample_rate / 1000.0))

    if _check_waveform_echo(
        mic, sys, sample_rate, max_lag_samples, pre_pad_samples, corr_threshold, max_excess_ratio
    ):
        return True
    return _check_envelope_echo(
        mic, sys, sample_rate, max_lag_samples, pre_pad_samples, corr_threshold, max_excess_ratio
    )
