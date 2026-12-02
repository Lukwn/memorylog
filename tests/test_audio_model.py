"""Real transcription with the downloaded model. Skipped when the model is not present."""

import wave
from pathlib import Path

import numpy as np
import pytest

from memorylog.audio import models
from memorylog.audio.worker import whisper_transcriber
from memorylog.config import AudioConfig
from memorylog.paths import default_data_dir

MODELS = default_data_dir() / "models"
SAMPLE = Path(__file__).parent / "data" / "es_presupuesto.wav"

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not models.is_present(MODELS, "small"), reason="modelo no descargado"),
]


def test_transcribes_spanish_sample():
    with wave.open(str(SAMPLE), "rb") as w:
        assert w.getframerate() == 16000
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    cfg = AudioConfig(beam_size=1)
    result = whisper_transcriber(models.load(MODELS, cfg), cfg)(pcm.astype(np.float32) / 32768)
    text = " ".join(s.text for s in result.segments).lower()
    assert result.language == "es"
    assert "presupuesto" in text and "proyecto" in text
