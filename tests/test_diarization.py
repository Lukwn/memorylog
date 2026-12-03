import numpy as np
from conftest import T0
from fastapi.testclient import TestClient

from memorylog.audio.spool import SegmentResult
from memorylog.audio.worker import _split_multivoice_segment
from memorylog.cli import main
from memorylog.config import Settings, StorageConfig
from memorylog.db.speakers import (
    enroll_embedding,
    speaker_similarity_pairs,
)
from memorylog.db.store import Store
from memorylog.ui.security import COOKIE, IdleTracker
from memorylog.ui.server import create_app

SEC = 1000


def _vec(seed: int, dim: int = 256) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _close_vec(base: np.ndarray, seed: int, scale: float = 0.015) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(scale=scale, size=base.shape).astype(np.float32)
    v = base + noise
    return (v / np.linalg.norm(v)).astype(np.float32)


class HalfFakeEmbedder:
    def __init__(self, v1: np.ndarray, v2: np.ndarray, threshold_s: float = 3.5):
        self.v1 = v1
        self.v2 = v2
        self.threshold_s = threshold_s
        self.calls = 0

    def embed(self, samples: np.ndarray) -> np.ndarray:
        self.calls += 1
        # Alternate or distinguish based on sample signal sign encoded in test audio
        mean_val = float(np.mean(samples))
        return self.v1 if mean_val >= 0 else self.v2


def test_split_multivoice_segment_splits_divergent_sentences():
    va, vb = _vec(1), _vec(2)
    # Construct 8 seconds of audio: first 4s positive DC bias, next 4s negative DC bias
    samples = np.concatenate(
        [
            np.full(16000 * 4, 0.25, dtype=np.float32),
            np.full(16000 * 4, -0.25, dtype=np.float32),
        ]
    )
    seg = SegmentResult(
        start_s=0.0,
        end_s=8.0,
        text="Hola equipo vamos por baron ahora. Vale perfecto yo tiro smite al segundo!",
        avg_logprob=-0.1,
        no_speech_prob=0.02,
        compression_ratio=1.0,
    )
    emb = HalfFakeEmbedder(va, vb)
    out = _split_multivoice_segment(samples, seg, None, emb, min_samples=int(0.8 * 16000))
    assert len(out) == 2
    assert "baron ahora." in out[0].text
    assert "yo tiro smite" in out[1].text
    assert out[0].embedding is not None and out[1].embedding is not None
    assert float(np.dot(out[0].embedding, va)) > 0.99
    assert float(np.dot(out[1].embedding, vb)) > 0.99

    # Same speaker in both halves -> kept intact as 1 segment
    same_emb = HalfFakeEmbedder(va, _close_vec(va, 99))
    kept = _split_multivoice_segment(samples, seg, None, same_emb, min_samples=int(0.8 * 16000))
    assert len(kept) == 1

    # Too short segment -> untouched
    short_seg = SegmentResult(0.0, 4.0, "Primera frase. Segunda frase.", -0.1, 0.02, 1.0)
    assert len(_split_multivoice_segment(samples, short_seg, None, emb, 12800)) == 1


def test_short_segment_continuity_bridges_sandwiched_utterances(tmp_path):
    db = tmp_path / "m.db"
    store = Store(db)
    va = _vec(10)
    vb = _vec(20)
    sp_a = enroll_embedding(db, "Carlos", va)
    sp_b = enroll_embedding(db, "Ana", vb)

    store.add_audio_segments(
        "c1",
        "system",
        "discord.exe",
        "es",
        [
            (T0, T0 + 3 * SEC, "Primero abrimos mapa", 0.9, sp_a.id, 0.92, va.tobytes()),
            (T0 + 3500, T0 + 4000, "Sí", 0.9, None, None, None),  # sandwiched within 500 ms!
            (T0 + 4400, T0 + 8 * SEC, "Y luego limpiamos visión", 0.9, sp_a.id, 0.91, va.tobytes()),
            # Gap > 1.5s -> should NOT be filled
            (T0 + 11 * SEC, T0 + 11 * SEC + 400, "Vale", 0.9, None, None, None),
            (T0 + 14 * SEC, T0 + 17 * SEC, "Seguimos", 0.9, sp_a.id, 0.90, va.tobytes()),
            # Different neighbors -> should NOT be filled
            (T0 + 17500, T0 + 18 * SEC, "Claro", 0.9, None, None, None),
            (T0 + 18500, T0 + 21 * SEC, "Perfecto", 0.9, sp_b.id, 0.90, vb.tobytes()),
        ],
    )
    updated = store.apply_speaker_continuity(T0, T0 + 25 * SEC)
    assert updated == 1

    # Verify DB directly
    with store._conn:
        rows = store._conn.execute(
            "SELECT transcript, speaker_id, speaker_confidence"
            " FROM audio_segments ORDER BY start_ts"
        ).fetchall()
    by_txt = {r["transcript"]: (r["speaker_id"], r["speaker_confidence"]) for r in rows}
    assert by_txt["Sí"] == (sp_a.id, 0.0)
    assert by_txt["Vale"][0] is None
    assert by_txt["Claro"][0] is None
    store.close()


def test_speaker_similarity_diagnostics_cli_and_ui(tmp_path, capsys):
    cfg = Settings(storage=StorageConfig(data_dir=tmp_path))
    cfg.paths.ensure()
    cfg_path = tmp_path / "config.toml"
    data_str = str(tmp_path).replace("\\", "/")
    cfg_path.write_text(f'[storage]\ndata_dir = "{data_str}"\n', "utf-8")
    Store(cfg.paths.db).close()

    va = _vec(40)
    va_dup = _close_vec(va, 41, scale=0.015)  # cosine ~0.97
    vb = _vec(42)
    enroll_embedding(cfg.paths.db, "Carlos", va)
    enroll_embedding(cfg.paths.db, "Carlos Discord", va_dup)
    enroll_embedding(cfg.paths.db, "Ana", vb)

    pairs = speaker_similarity_pairs(cfg.paths.db, min_similarity=0.5, warn_threshold=0.5)
    assert len(pairs) == 1
    assert pairs[0]["similarity"] > 0.9 and pairs[0]["warning"] is True

    assert main(["--config", str(cfg_path), "speakers", "check"]) == 0
    out = capsys.readouterr().out
    assert "Carlos ↔ Carlos Discord" in out and "AVISO" in out

    app = create_app(cfg, cfg_path, "tok", "csrf", {"testserver"}, IdleTracker())
    client = TestClient(app)
    client.cookies.set(COOKIE, "tok")
    body = client.get("/api/speakers").json()
    assert len(body["similar_pairs"]) == 1
    assert body["similar_pairs"][0]["warning"] is True
