"""Whisper model files: location, presence check, explicit download and loading.

The daemon and the worker never download: models are loaded from a local
directory by path, with Hugging Face offline mode forced. Only
`memorylog audio download-model` touches the network.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from memorylog.config import AudioConfig

REQUIRED_FILES = ("model.bin", "config.json", "tokenizer.json")

# Approximate download sizes, for the confirmation prompt.
APPROX_MB = {
    "tiny": 75,
    "base": 145,
    "small": 485,
    "medium": 1530,
    "large-v3": 3100,
    "large-v3-turbo": 1620,
    "turbo": 1620,
}


def force_offline() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def model_dir(models_root: Path, model: str) -> Path:
    return models_root / re.sub(r"[^\w.-]+", "_", model)


def is_present(models_root: Path, model: str) -> bool:
    d = model_dir(models_root, model)
    return all((d / f).is_file() for f in REQUIRED_FILES)


def repo_id(model: str) -> str:
    if "/" in model:
        return model
    from faster_whisper.utils import _MODELS

    if model not in _MODELS:
        raise ValueError(f"modelo desconocido: {model}. Opciones: {', '.join(_MODELS)}")
    return _MODELS[model]


def download(models_root: Path, model: str) -> Path:
    """Network call: fetch the CTranslate2 model files from the Hugging Face Hub."""
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import huggingface_hub

    dest = model_dir(models_root, model)
    dest.mkdir(parents=True, exist_ok=True)
    huggingface_hub.snapshot_download(
        repo_id(model),
        local_dir=str(dest),
        allow_patterns=[
            "config.json",
            "preprocessor_config.json",
            "model.bin",
            "tokenizer.json",
            "vocabulary.*",
        ],
    )
    return dest


def effective_cpu_threads(cfg: AudioConfig) -> int:
    """Thread count for Whisper, honoring MEMORYLOG_CPU_THREADS when set by the daemon."""
    raw = os.environ.get("MEMORYLOG_CPU_THREADS")
    if raw:
        try:
            n = int(raw.strip())
            if 1 <= n <= 64:
                return n
        except ValueError:
            pass
    return cfg.cpu_threads


def load(models_root: Path, cfg: AudioConfig):
    force_offline()
    from memorylog.audio.power import apply_cpu_affinity

    affinity = os.environ.get("MEMORYLOG_CPU_AFFINITY") or getattr(cfg, "cpu_affinity", "auto")
    apply_cpu_affinity(affinity)

    from faster_whisper import WhisperModel

    return WhisperModel(
        str(model_dir(models_root, cfg.model)),
        device=cfg.device,
        compute_type=cfg.compute_type,
        cpu_threads=effective_cpu_threads(cfg),
    )
