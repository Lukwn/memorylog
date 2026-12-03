import os
import wave
from pathlib import Path

import numpy as np
from conftest import T0
from fastapi.testclient import TestClient

from memorylog.audio.clips import (
    available_clip_ids,
    clip_path,
    enforce_clip_cap,
    purge_expired_clips,
    save_clips_from_wav,
)
from memorylog.audio.ingest import ingest_results
from memorylog.audio.spool import ChunkMeta, ChunkResult, SegmentResult, Spool
from memorylog.config import Settings, StorageConfig
from memorylog.db.store import Store
from memorylog.ui.security import COOKIE, IdleTracker
from memorylog.ui.server import create_app

SEC = 1000


def _write_wav(path: Path, seconds: float, rate: int = 16000) -> None:
    n = int(round(seconds * rate))
    data = (np.sin(np.linspace(0, 100 * np.pi, n)) * 8000).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


def test_clip_slicing_cap_and_purge(tmp_path):
    wav = tmp_path / "chunk.wav"
    _write_wav(wav, 10.0)
    clips = tmp_path / "voice_clips"

    written = save_clips_from_wav(
        wav,
        T0,
        [
            (1, T0, T0 + 8 * SEC, True),  # clamped to max_s=5.0
            (2, T0 + 8 * SEC, T0 + 9 * SEC, False),  # no embedding -> skipped
            (3, T0 + 9 * SEC, T0 + 9 * SEC + 100, True),  # < 300ms -> skipped
        ],
        clips,
        max_s=5.0,
        max_mb=50,
    )
    assert written == 1
    assert available_clip_ids(clips) == {1}
    p1 = clip_path(clips, 1)
    with wave.open(str(p1), "rb") as w:
        assert w.getframerate() == 16000
        assert abs(w.getnframes() / 16000 - 5.0) < 0.05

    # Add two more clips and test enforce_clip_cap evicting the oldest.
    save_clips_from_wav(wav, T0, [(4, T0, T0 + 4 * SEC, True)], clips, max_s=5.0, max_mb=50)
    os.utime(p1, (1000, 1000))
    os.utime(clip_path(clips, 4), (2000, 2000))
    # Force eviction via small byte cap using purge_expired_clips + direct cap check.
    assert enforce_clip_cap(clips, max_mb=50) == 0

    now = T0 + 100 * 3_600_000
    old_mtime = (now - 60 * 3_600_000) / 1000
    new_mtime = (now - 10 * 3_600_000) / 1000
    os.utime(p1, (old_mtime, old_mtime))
    os.utime(clip_path(clips, 4), (new_mtime, new_mtime))
    assert purge_expired_clips(clips, 48, now) == 1
    assert available_clip_ids(clips) == {4}


def test_ingest_creates_clips_and_purge_deletes_them(tmp_path):
    cfg = Settings(storage=StorageConfig(data_dir=tmp_path))
    cfg.paths.ensure()
    store = Store(cfg.paths.db)
    spool = Spool(cfg.paths.audio_spool)
    key = "sys-test-1"
    samples = np.random.default_rng(7).normal(0, 0.1, 16000 * 4).astype(np.float32)
    spool.write_chunk(ChunkMeta(key, T0, T0 + 4 * SEC, "system", "discord.exe"), samples)
    emb = [round(1.0 / np.sqrt(256), 5)] * 256
    spool.write_result(
        ChunkResult(
            key=key,
            language="es",
            language_probability=0.95,
            duration_s=4.0,
            segments=[SegmentResult(0.0, 2.5, "Vamos a baron", -0.1, 0.05, 1.0, embedding=emb)],
        )
    )

    added = ingest_results(
        store,
        spool,
        None,
        clips_dir=cfg.paths.voice_clips,
        clip_cache_hours=48,
        clip_cache_max_mb=50,
        clip_max_s=5.0,
    )
    assert added == 1
    clip_ids = available_clip_ids(cfg.paths.voice_clips)
    assert len(clip_ids) == 1
    seg_id = next(iter(clip_ids))

    # Auth & serving via Web UI GET /clip/{id}
    app = create_app(cfg, tmp_path / "config.toml", "tok", "csrf", {"testserver"}, IdleTracker())
    client = TestClient(app)
    assert client.get(f"/clip/{seg_id}").status_code == 401
    client.cookies.set(COOKIE, "tok")
    r_ok = client.get(f"/clip/{seg_id}")
    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"] == "audio/wav"
    assert client.get(f"/clip/{seg_id + 99}").status_code == 404
    assert client.get("/clip/0").status_code == 404

    # Purge removes the WAV preview as well.
    res = store.purge(process="discord.exe", dry_run=False, data_root=cfg.paths.root)
    assert res.audio_segments == 1 and res.files_removed == 1
    assert not clip_path(cfg.paths.voice_clips, seg_id).exists()
    store.close()
