import numpy as np
from conftest import MIN, T0
from fastapi.testclient import TestClient

from memorylog.config import Settings, StorageConfig, TimelineConfig
from memorylog.db.speakers import enroll_embedding
from memorylog.db.store import Store
from memorylog.mcp_server import Tools
from memorylog.search_semantic import (
    calibrate_score,
    hybrid_merge,
    index_semantic_db,
    semantic_search,
    semantic_stats,
)
from memorylog.ui.security import COOKIE, IdleTracker
from memorylog.ui.server import create_app


class FakeTextEmbedder:
    """Deterministic bag-of-concepts embedder for offline unit testing."""

    model_name = "multilingual-e5-small"
    dim = 4

    def _embed_one(self, text: str) -> np.ndarray:
        t = text.lower()
        # Concepts: [networking/timeout, database/sqlite, gaming/lol, meeting/planning]
        v = np.array(
            [
                float(any(w in t for w in ("timeout", "conexión", "red", "latencia", "error"))),
                float(any(w in t for w in ("sqlite", "tabla", "base de datos", "consulta"))),
                float(any(w in t for w in ("baron", "jungla", "dragón", "lol", "partida"))),
                float(any(w in t for w in ("planificación", "objetivos", "sprint", "equipo"))),
            ],
            dtype=np.float32,
        )
        if np.linalg.norm(v) == 0:
            v = np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float32)
        return (v / np.linalg.norm(v)).astype(np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed_one(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_one(text)


def test_semantic_index_search_hybrid_and_purge(tmp_path):
    cfg = Settings(storage=StorageConfig(data_dir=tmp_path))
    cfg.paths.ensure()
    store = Store(cfg.paths.db)
    va = np.ones(256, dtype=np.float32) / np.sqrt(256)
    carlos = enroll_embedding(cfg.paths.db, "Carlos", va)

    store.add_audio_segments(
        "c1",
        "system",
        "discord.exe",
        "es",
        [
            (T0, T0 + 5000, "Tenemos mucha latencia de red ahora mismo", 0.9, carlos.id, 0.9, None),
            (T0 + 10_000, T0 + 15_000, "Vamos a asegurar el dragón rápido", 0.9, None, None, None),
            (T0 + 16_000, T0 + 17_000, "Vale, vale", 0.9, None, None, None),
        ],
    )
    mid = store.open_meeting(T0 + MIN, "teams.exe", service="Teams")
    store.touch_meeting(mid, T0 + 10 * MIN, closed=True)
    store.close()

    from memorylog.db.queries import update_meeting_meta

    update_meeting_meta(cfg.paths.db, mid, "Planificación semanal", "Objetivos del sprint Q4")

    emb = FakeTextEmbedder()
    counts = index_semantic_db(cfg.paths.db, emb)
    assert counts == {"audio": 2, "meeting": 1, "total": 3}

    st = semantic_stats(cfg.paths.db, emb.model_name)
    assert st["indexed_audio"] == 2 and st["total_audio"] == 2 and st["indexed_meetings"] == 1
    assert calibrate_score(0.76, "multilingual-e5-small") == 0.0
    assert calibrate_score(0.834, "multilingual-e5-small") > 0.45

    # Query "timeout conexión" matches "latencia de red" even without keyword overlap!
    hits = semantic_search(cfg.paths.db, "timeout conexión", emb, min_score=0.5)
    assert len(hits) == 1
    assert hits[0][0].kind == "audio"
    assert "latencia de red" in hits[0][0].snippet
    assert hits[0][1] > 0.9

    # Speaker filter restricts semantic results cleanly
    assert semantic_search(cfg.paths.db, "timeout conexión", emb, speaker="Carlos", min_score=0.5)
    assert not semantic_search(cfg.paths.db, "timeout conexión", emb, speaker="Ana", min_score=0.5)

    # Meeting notes indexed and searchable
    m_hits = semantic_search(cfg.paths.db, "objetivos equipo", emb, min_score=0.5)
    assert len(m_hits) == 1 and m_hits[0][0].kind == "meeting"
    assert m_hits[0][0].meeting is not None and m_hits[0][0].meeting.id == mid

    # MCP search supports mode='semantic' & 'hybrid'
    tools = Tools(
        db_path=cfg.paths.db,
        cfg=TimelineConfig(),
        semantic_cfg=cfg.semantic,
        models_dir=cfg.paths.models,
        semantic_embedder=emb,
    )
    mcp_sem = tools.search("timeout conexión", mode="semantic")
    assert "latencia de red" in mcp_sem and "Carlos" in mcp_sem

    # Hybrid merges FTS + semantic cleanly
    from memorylog.db.queries import Reader

    r = Reader(cfg.paths.db)
    fts_hits = r.search("dragón", None, None, 10)
    r.close()
    merged = hybrid_merge(fts_hits, hits, limit=10)
    assert len(merged) == 2

    # Web UI semantic endpoints + /api/search?mode=semantic&speaker=... + /api/search?speaker=...
    app = create_app(cfg, tmp_path / "config.toml", "tok", "csrf", {"testserver"}, IdleTracker())
    app.state.semantic_embedder = emb
    client = TestClient(app)
    client.cookies.set(COOKIE, "tok")

    assert client.get("/api/search/semantic-status").json()["indexed_audio"] == 2
    reidx = client.post("/api/search/reindex", headers={"X-CSRF-Token": "csrf"}).json()
    assert reidx["ok"] is True and reidx["total"] == 0

    ui_sem = client.get(
        "/api/search", params={"q": "timeout", "mode": "semantic", "speaker": "Carlos"}
    ).json()
    assert len(ui_sem) == 1 and ui_sem[0]["score"] > 0.9

    ui_kw_spk = client.get("/api/search", params={"q": "latencia", "speaker": "Carlos"}).json()
    assert len(ui_kw_spk) == 1 and ui_kw_spk[0]["who"] == "Carlos"

    # Purge removes semantic_embeddings for purged rows too
    s2 = Store(cfg.paths.db)
    s2.purge(process="discord.exe", dry_run=False)
    s2.close()
    st_after = semantic_stats(cfg.paths.db, emb.model_name)
    assert st_after["indexed_audio"] == 0 and st_after["indexed_meetings"] == 1


def test_winrt_and_onnxruntime_coexist():
    """Loading winrt OCR before onnxruntime must not crash due to bundled msvcp140.dll."""
    import sys

    if sys.platform != "win32":
        import pytest

        pytest.skip("Windows-only winrt/onnxruntime coexistence check")

    import onnxruntime as ort

    from memorylog.ocr.engine import available_languages

    available_languages()
    assert "CPUExecutionProvider" in ort.get_available_providers()


def test_meeting_edit_reindexes_fts_and_invalidates_vector(tmp_path):
    from memorylog.db.queries import Reader, update_meeting_meta

    cfg = Settings(storage=StorageConfig(data_dir=tmp_path))
    cfg.paths.ensure()
    store = Store(cfg.paths.db)
    mid = store.open_meeting(T0, "teams.exe", service="Teams")
    store.touch_meeting(mid, T0 + 10 * MIN, closed=True)
    store.close()

    update_meeting_meta(cfg.paths.db, mid, "Revisión de latencia", "Hablamos del timeout")
    emb = FakeTextEmbedder()
    assert index_semantic_db(cfg.paths.db, emb)["meeting"] == 1

    r = Reader(cfg.paths.db)
    try:
        hits = r.search('"latencia"', None, None, 10, kinds=("meeting",))
        assert [h.meeting.id for h in hits] == [mid]
        assert r.search('"latencia"', None, None, 10, app="teams")[0].kind == "meeting"
    finally:
        r.close()

    # Editing the notes replaces the FTS row and drops the stale vector...
    update_meeting_meta(cfg.paths.db, mid, "Objetivos del sprint", None)
    r = Reader(cfg.paths.db)
    try:
        assert r.search('"latencia"', None, None, 10) == []
        assert len(r.search('"sprint"', None, None, 10)) == 1
    finally:
        r.close()
    assert semantic_stats(cfg.paths.db, emb.model_name)["indexed_meetings"] == 0
    # ...so the next incremental run embeds the new text (meetings come first).
    assert index_semantic_db(cfg.paths.db, emb, max_items=1) == {
        "audio": 0,
        "meeting": 1,
        "total": 1,
    }


def test_mcp_search_meeting_kind_and_invalid_dates(tmp_path):
    from memorylog.db.queries import update_meeting_meta

    cfg = Settings(storage=StorageConfig(data_dir=tmp_path))
    cfg.paths.ensure()
    store = Store(cfg.paths.db)
    mid = store.open_meeting(T0, "teams.exe", service="Teams")
    store.touch_meeting(mid, T0 + 10 * MIN, closed=True)
    store.close()
    update_meeting_meta(cfg.paths.db, mid, "Planificación semanal", None)
    tools = Tools(db_path=cfg.paths.db, cfg=TimelineConfig(min_block_s=0))

    out = tools.search("planificación", kind="meeting")
    assert "📞" in out and "Teams" in out
    assert "Tipo no válido" in tools.search("x", kind="nope")
    from memorylog.timeutil import InvalidTimeError

    try:
        tools.search("x", start="ayer")
    except InvalidTimeError as exc:
        assert "Fecha u hora no válida" in str(exc)
    else:
        raise AssertionError("expected InvalidTimeError")


def test_semantic_pagination_hint_keeps_filters(tmp_path):
    cfg = Settings(storage=StorageConfig(data_dir=tmp_path))
    cfg.paths.ensure()
    store = Store(cfg.paths.db)
    segs = [
        (T0 + i * 60_000, T0 + i * 60_000 + 5000, f"error de red número {i} en el servidor", 0.9)
        for i in range(30)
    ]
    store.add_audio_segments("c1", "system", "discord.exe", "es", segs)
    store.close()
    emb = FakeTextEmbedder()
    index_semantic_db(cfg.paths.db, emb)
    tools = Tools(
        db_path=cfg.paths.db,
        cfg=TimelineConfig(min_block_s=0, max_output_chars=1000),
        semantic_embedder=emb,
    )
    out = tools.search(
        "latencia de red", mode="semantic", app="discord.exe", start="2026-09-01", kind="audio"
    )
    tail = out.splitlines()[-1]
    assert tail.startswith("Hay más resultados")
    for part in ("app='discord.exe'", "start='2026-09-01'", "kind='audio'", "mode='semantic'"):
        assert part in tail
    after = tail.split("after='")[1].split("'")[0]
    page2 = tools.search(
        "latencia de red",
        mode="semantic",
        app="discord.exe",
        start="2026-09-01",
        kind="audio",
        after=after,
    )
    first_lines = set(out.splitlines()[1:-1])
    assert not first_lines & set(page2.splitlines()[1:])  # no repeats, nothing skipped


def test_daemon_background_semantic_index_tick(tmp_path, monkeypatch):
    from conftest import FakeGrabber, FakeProbe

    from memorylog import search_semantic
    from memorylog.collector.daemon import Collector

    cfg = Settings(storage=StorageConfig(data_dir=tmp_path), semantic={"auto_index_min": 30})
    cfg.paths.ensure()
    store = Store(cfg.paths.db)
    store.add_audio_segments(
        "c1",
        "system",
        "discord.exe",
        "es",
        [(T0, T0 + 5000, "hoy tenemos una latencia de red muy alta", 0.9)],
    )
    monkeypatch.setattr(search_semantic, "is_semantic_model_present", lambda *a: True)
    monkeypatch.setattr(search_semantic, "OnnxTextEmbedder", lambda *a, **k: FakeTextEmbedder())
    monkeypatch.setattr(
        "memorylog.audio.power.get_power_status",
        lambda: type("P", (), {"on_ac": True})(),
    )
    c = Collector(cfg, store, FakeProbe(), lambda: FakeGrabber(), clock=lambda: T0)
    assert c.semantic_index_tick(T0) is True
    c._semantic_thread.join(10)
    assert semantic_stats(cfg.paths.db, "multilingual-e5-small")["indexed_audio"] == 1
    assert c.semantic_index_tick(T0 + 60_000) is False  # not due yet
    assert c.semantic_index_tick(T0 + 31 * 60_000) is True
    c._semantic_thread.join(10)
    store.close()
