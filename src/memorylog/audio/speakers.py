"""Local speaker embedding extraction, matching, and clustering (ONNX + NumPy)."""

from __future__ import annotations

import functools
import io
import os
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from memorylog.audio.models import force_offline
from memorylog.audio.resample import TARGET_RATE, Resampler, to_mono

SPEAKER_MODELS: dict[str, dict[str, object]] = {
    "wespeaker-resnet34-lm": {
        "repo": "csukuangfj/speaker-embedding-models",
        "filename": "wespeaker_en_voxceleb_resnet34_LM.onnx",
        "approx_mb": 26,
    },
    "wespeaker-campplus": {
        "repo": "csukuangfj/speaker-embedding-models",
        "filename": "wespeaker_en_voxceleb_CAM++.onnx",
        "approx_mb": 28,
    },
    "3dspeaker-campplus": {
        "repo": "csukuangfj/speaker-embedding-models",
        "filename": "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        "approx_mb": 28,
    },
}


def speaker_models_dir(models_root: Path) -> Path:
    return models_root / "speakers"


def speaker_model_path(models_root: Path, model: str) -> Path:
    spec = SPEAKER_MODELS.get(model)
    if spec is not None:
        return speaker_models_dir(models_root) / str(spec["filename"])
    safe = re.sub(r"[^\w.-]+", "_", model.strip())
    if not safe.lower().endswith(".onnx"):
        safe += ".onnx"
    return speaker_models_dir(models_root) / safe


def is_speaker_model_present(models_root: Path, model: str) -> bool:
    p = speaker_model_path(models_root, model)
    return p.is_file() and p.stat().st_size > 0


def download_speaker_model(models_root: Path, model: str) -> Path:
    """Explicit network call: fetch a speaker ONNX model from Hugging Face Hub."""
    if model not in SPEAKER_MODELS:
        opts = ", ".join(SPEAKER_MODELS)
        raise ValueError(f"Modelo de voz desconocido: {model}. Opciones: {opts}")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import huggingface_hub

    spec = SPEAKER_MODELS[model]
    dest_dir = speaker_models_dir(models_root)
    dest_dir.mkdir(parents=True, exist_ok=True)
    filename = str(spec["filename"])
    huggingface_hub.hf_hub_download(
        repo_id=str(spec["repo"]),
        filename=filename,
        local_dir=str(dest_dir),
    )
    dest = dest_dir / filename
    if not dest.is_file() or dest.stat().st_size == 0:
        raise RuntimeError(f"No se encontró el archivo descargado: {dest}")
    return dest


# -- Pure-NumPy Kaldi 80-bin Mel filterbank ---------------------------------

_FRAME_LEN = 400  # 25 ms at 16 kHz
_FRAME_SHIFT = 160  # 10 ms at 16 kHz
_FFT_SIZE = 512
_NUM_MELS = 80
_PREEMPH = 0.97
_LOW_FREQ = 20.0
_HIGH_FREQ = 8000.0


@functools.lru_cache(maxsize=4)
def _hamming_window(frame_len: int = _FRAME_LEN) -> np.ndarray:
    n = np.arange(frame_len, dtype=np.float64)
    return (0.54 - 0.46 * np.cos(2.0 * np.pi * n / (frame_len - 1))).astype(np.float32)


@functools.lru_cache(maxsize=4)
def _mel_filterbank(
    sample_rate: int = TARGET_RATE,
    fft_size: int = _FFT_SIZE,
    num_mels: int = _NUM_MELS,
    low_freq: float = _LOW_FREQ,
    high_freq: float = _HIGH_FREQ,
) -> np.ndarray:
    def hz_to_mel(hz: float) -> float:
        return 1127.0 * float(np.log(1.0 + hz / 700.0))

    nyquist = sample_rate / 2.0
    hi = nyquist if high_freq <= 0 else min(high_freq, nyquist)
    mel_low = hz_to_mel(low_freq)
    mel_hi = hz_to_mel(hi)
    mel_bins = np.linspace(mel_low, mel_hi, num_mels + 2)
    fft_bin_width = sample_rate / fft_size
    freqs = np.arange(fft_size // 2 + 1, dtype=np.float64) * fft_bin_width
    # Kaldi computes mel of each FFT bin frequency directly for triangular weights.
    fft_mels = 1127.0 * np.log(1.0 + freqs / 700.0)

    bank = np.zeros((fft_size // 2 + 1, num_mels), dtype=np.float32)
    for m in range(num_mels):
        left, center, right = mel_bins[m], mel_bins[m + 1], mel_bins[m + 2]
        up = (fft_mels - left) / max(center - left, 1e-12)
        down = (right - fft_mels) / max(right - center, 1e-12)
        bank[:, m] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    return bank


def compute_fbank(samples: np.ndarray, sample_rate: int = TARGET_RATE) -> np.ndarray | None:
    """Compute Kaldi-compatible 80-bin log-Mel filterbanks with CMN, shape (T, 80)."""
    wav = np.asarray(samples, dtype=np.float32).ravel()
    if wav.size < _FRAME_LEN:
        return None
    if sample_rate != TARGET_RATE:
        wav = Resampler(sample_rate, TARGET_RATE).process(wav)
        if wav.size < _FRAME_LEN:
            return None

    # Kaldi expects waveform scaled to 16-bit PCM range before pre-emphasis & FFT.
    wav = wav * 32768.0
    frames = np.lib.stride_tricks.sliding_window_view(wav, _FRAME_LEN)[::_FRAME_SHIFT].copy()
    if frames.shape[0] == 0:
        return None

    # Per-frame DC offset removal, then pre-emphasis (alpha = 0.97).
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] = frames[:, 1:] - _PREEMPH * frames[:, :-1]
    frames[:, 0] *= 1.0 - _PREEMPH
    frames *= _hamming_window(_FRAME_LEN)

    power = np.abs(np.fft.rfft(frames, n=_FFT_SIZE)) ** 2
    mel_energies = power @ _mel_filterbank(TARGET_RATE, _FFT_SIZE, _NUM_MELS, _LOW_FREQ, _HIGH_FREQ)
    feats = np.log(np.maximum(mel_energies, 1e-10)).astype(np.float32)
    feats -= feats.mean(axis=0, keepdims=True)
    return feats


# -- Embedder protocol & ONNX implementation --------------------------------


class SpeakerEmbedder(Protocol):
    def embed(self, samples: np.ndarray) -> np.ndarray | None: ...


class OnnxSpeakerEmbedder:
    """Extract L2-normalized speaker embeddings using ONNX Runtime (CPU)."""

    def __init__(
        self,
        model_path: Path,
        *,
        cpu_threads: int = 2,
        min_samples: int = _FRAME_LEN,
    ) -> None:
        force_offline()
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(cpu_threads))
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self._input_shape = tuple(inp.shape or ())
        self._output_name = self._session.get_outputs()[0].name
        self._min_samples = max(_FRAME_LEN, int(min_samples))

    def embed(self, samples: np.ndarray) -> np.ndarray | None:
        if samples.size < self._min_samples:
            return None
        feats = compute_fbank(samples, TARGET_RATE)
        if feats is None or feats.shape[0] < 5:
            return None
        if (
            len(self._input_shape) == 3
            and self._input_shape[1] == _NUM_MELS
            and self._input_shape[2] != _NUM_MELS
        ):
            tensor = feats.T[np.newaxis, :, :]
        else:
            tensor = feats[np.newaxis, :, :]
        out = self._session.run([self._output_name], {self._input_name: tensor})[0]
        vec = np.asarray(out, dtype=np.float32).reshape(-1)
        if vec.size == 0 or not np.all(np.isfinite(vec)):
            return None
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            return None
        return (vec / norm).astype(np.float32)


# -- Vector math, matching & clustering -------------------------------------


@dataclass(frozen=True)
class SpeakerProfile:
    id: int
    name: str
    centroid: np.ndarray


def _l2_normalize(vec: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return None
    return (arr / norm).astype(np.float32)


def pack_embedding(vec: np.ndarray) -> bytes:
    normed = _l2_normalize(vec)
    if normed is None:
        raise ValueError("Vector de voz vacío o no válido.")
    return normed.astype("<f4").tobytes()


def unpack_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.size == 0 or va.shape != vb.shape:
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def compute_centroid(vectors: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    if not vectors:
        raise ValueError("Se necesita al menos un vector para calcular el centroide.")
    normed = []
    used_weights = []
    for i, vec in enumerate(vectors):
        nv = _l2_normalize(vec)
        if nv is None:
            continue
        normed.append(nv)
        w = float(weights[i]) if weights is not None and i < len(weights) else 1.0
        used_weights.append(max(1e-3, w))
    if not normed:
        raise ValueError("Todos los vectores de entrada son nulos.")
    stacked = np.stack(normed, axis=0)
    w_arr = np.asarray(used_weights, dtype=np.float32)[:, np.newaxis]
    mean = (stacked * w_arr).sum(axis=0) / float(w_arr.sum())
    centroid = _l2_normalize(mean)
    if centroid is None:
        return normed[0]
    return centroid


def match_speaker(
    embedding: np.ndarray,
    profiles: list[SpeakerProfile],
    threshold: float,
    margin: float = 0.03,
) -> tuple[int | None, float]:
    """Match an embedding against speaker centroids.

    Requires best cosine similarity >= `threshold` and (unless very confident) a
    clear margin over the runner-up so ambiguous short clips stay unassigned.
    """
    if not profiles:
        return None, 0.0
    scores: list[tuple[float, int]] = []
    for p in profiles:
        if p.centroid.shape != embedding.shape:
            continue
        scores.append((cosine_similarity(embedding, p.centroid), p.id))
    if not scores:
        return None, 0.0
    scores.sort(key=lambda it: it[0], reverse=True)
    best_score, best_id = scores[0]
    if best_score < threshold:
        return None, best_score
    if len(scores) > 1:
        second_score = scores[1][0]
        if best_score < threshold + 0.15 and (best_score - second_score) < margin:
            return None, best_score
    return best_id, best_score


def cluster_unknown_embeddings(
    items: list[tuple[int, np.ndarray]], threshold: float = 0.58
) -> dict[int, str]:
    """Deterministically group unidentified segments into 'Voz 1', 'Voz 2', ...

    `items` should be ordered chronologically by (start_ts, id).
    """
    clusters: list[tuple[np.ndarray, int, list[int]]] = []
    for seg_id, raw in items:
        vec = _l2_normalize(raw)
        if vec is None:
            continue
        best_idx = -1
        best_sim = -1.0
        for idx, (centroid, _count, _ids) in enumerate(clusters):
            if centroid.shape != vec.shape:
                continue
            sim = cosine_similarity(vec, centroid)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        if best_idx >= 0 and best_sim >= threshold:
            centroid, count, ids = clusters[best_idx]
            updated = _l2_normalize(centroid * float(count) + vec)
            clusters[best_idx] = (
                updated if updated is not None else centroid,
                count + 1,
                [*ids, seg_id],
            )
        else:
            clusters.append((vec, 1, [seg_id]))
    labels: dict[int, str] = {}
    for idx, (_centroid, _count, ids) in enumerate(clusters, start=1):
        label = f"Voz {idx}"
        for seg_id in ids:
            labels[seg_id] = label
    return labels


# -- WAV decoding for enrollment --------------------------------------------


def _decode_wave(wf: wave.Wave_read) -> np.ndarray:
    if wf.getsampwidth() != 2:
        raise ValueError("Solo se admiten ficheros WAV PCM de 16 bits.")
    rate = wf.getframerate()
    channels = wf.getnchannels()
    if rate <= 0 or channels <= 0:
        raise ValueError("Cabecera WAV no válida.")
    data = wf.readframes(wf.getnframes())
    if not data:
        raise ValueError("El fichero WAV está vacío.")
    mono = to_mono(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0, channels)
    return Resampler(rate).process(mono)


def read_wav_bytes_16k(data: bytes) -> np.ndarray:
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            return _decode_wave(wf)
    except wave.Error as exc:
        raise ValueError("El fichero no es un WAV PCM de 16 bits válido.") from exc


def read_wav_file_16k(path: Path) -> np.ndarray:
    try:
        with wave.open(str(path), "rb") as wf:
            return _decode_wave(wf)
    except wave.Error as exc:
        raise ValueError("El fichero no es un WAV PCM de 16 bits válido.") from exc
