import sqlite3

import pytest
from conftest import MIN, T0

import memorylog.mcp_server as mcp_mod
from memorylog.config import TimelineConfig
from memorylog.db.queries import Reader, advance_cursor, update_meeting_meta
from memorylog.db.schema import (
    MIGRATIONS,
    SCHEMA_VERSION,
    _migrate_v6,
    _migrate_v7,
    _migrate_v8,
    connect,
    migrate,
)
from memorylog.db.store import Store
from memorylog.mcp_server import Tools
from memorylog.models import Activity
from memorylog.timeutil import iso


def fill(store, n, start=T0, closed_last=True):
    ids = []
    for i in range(n):
        sid = store.open_session(start + i * MIN, Activity("active", f"app{i}.exe", None, f"t{i}"))
        if i < n - 1 or closed_last:
            store.close_session(sid, start + (i + 1) * MIN)
        ids.append(sid)
    return ids


def cursor(store):
    r = Reader(store.db_path)
    try:
        return r.cursor("claude")
    finally:
        r.close()


def test_advance_is_idempotent_and_never_goes_back(store):
    fill(store, 5)
    now = T0 + 60 * MIN
    assert advance_cursor(store.db_path, "claude", T0 + 3 * MIN, now) == T0 + 3 * MIN
    assert advance_cursor(store.db_path, "claude", T0 + 3 * MIN, now) == T0 + 3 * MIN
    assert advance_cursor(store.db_path, "claude", T0 + 1 * MIN, now) == T0 + 3 * MIN
    assert cursor(store) == (T0 + 3 * MIN, 3)


def test_advance_is_clamped_to_now_and_open_session(store):
    fill(store, 3, closed_last=False)  # third session (starts T0+2m) still open
    now = T0 + 10 * MIN
    assert advance_cursor(store.db_path, "claude", T0 + 99 * MIN, now) == T0 + 2 * MIN
    store.close_dangling()
    assert advance_cursor(store.db_path, "claude", T0 + 99 * MIN, now) == now


def test_get_pending_does_not_advance_and_paginates(store):
    fill(store, 10)
    tools = Tools(db_path=store.db_path, cfg=TimelineConfig(min_block_s=0))
    page1 = tools.get_pending(limit=4)
    assert cursor(store) == (0, 0)
    assert "app0.exe" in page1 and "app3.exe" in page1 and "app4.exe" not in page1
    after = iso(T0 + 4 * MIN)
    assert f"up_to: {after}" in page1
    assert f"get_pending(after='{after}')" in page1

    page2 = tools.get_pending(limit=4, after=after)
    assert "app4.exe" in page2 and "app3.exe" not in page2

    tools.mark_processed(after)
    again = tools.get_pending(limit=100)
    assert "app3.exe" not in again and "app4.exe" in again and "Hay más" not in again


def test_get_pending_excludes_open_session(store):
    fill(store, 3, closed_last=False)
    tools = Tools(db_path=store.db_path, cfg=TimelineConfig(min_block_s=0))
    text = tools.get_pending()
    assert "En curso desde" in text and "(no incluida)" in text
    assert f"up_to: {iso(T0 + 2 * MIN)}" in text


def test_get_pending_respects_output_budget(store, monkeypatch):
    for i in range(200):
        sid = store.open_session(T0 + i * MIN, Activity("active", f"app{i}.exe", None, "x" * 50))
        store.close_session(sid, T0 + (i + 1) * MIN)
    opens = 0
    real_reader = mcp_mod.Reader

    def counting_reader(path):
        nonlocal opens
        opens += 1
        return real_reader(path)

    monkeypatch.setattr(mcp_mod, "Reader", counting_reader)
    tools = Tools(db_path=store.db_path, cfg=TimelineConfig(min_block_s=0, max_output_chars=1500))
    text = tools.get_pending(limit=200)
    assert len(text) <= 1500
    assert "Hay más pendiente" in text
    assert opens == 1  # single DB pass, shrunk in memory


def test_multi_cursor_isolation_and_validation(store):
    fill(store, 6)
    t_claude = Tools(db_path=store.db_path, cfg=TimelineConfig(min_block_s=0), cursor="claude")
    t_agy = Tools(db_path=store.db_path, cfg=TimelineConfig(min_block_s=0), cursor="antigravity")

    t_claude.mark_processed(iso(T0 + 4 * MIN))
    assert "app0.exe" not in t_claude.get_pending()
    assert "app4.exe" in t_claude.get_pending()
    # Antigravity cursor is completely unaffected.
    assert "app0.exe" in t_agy.get_pending()
    assert "Cursor (antigravity)" in t_agy.get_pending()

    # Per-call cursor override works too.
    t_claude.mark_processed(iso(T0 + 2 * MIN), cursor="bot")
    assert "app1.exe" not in t_claude.get_pending(cursor="bot")
    assert "app2.exe" in t_claude.get_pending(cursor="bot")

    # Invalid cursor names are rejected.
    assert "no válido" in t_claude.get_pending(cursor="bad cursor!")
    assert "no válido" in t_claude.mark_processed(iso(T0 + MIN), cursor="")


def test_get_pending_audio_pagination_does_not_skip_overlaps_or_ties(store):
    # Overlapping mic/system segments where start order != end order, plus an end_ts tie.
    store.add_audio_segments(
        "c1", "system", "ms-teams.exe", "es", [(T0, T0 + 5 * MIN, "primero largo", 0.9)]
    )
    store.add_audio_segments(
        "c2", "mic", None, "es", [(T0 + 1 * MIN, T0 + 2 * MIN, "segundo corto", 0.9)]
    )
    store.add_audio_segments(
        "c3", "system", "ms-teams.exe", "es", [(T0 + 2 * MIN, T0 + 5 * MIN, "tercero empate", 0.9)]
    )
    store.add_audio_segments(
        "c4", "mic", None, "es", [(T0 + 4 * MIN, T0 + 7 * MIN, "cuarto final", 0.9)]
    )
    tools = Tools(db_path=store.db_path, cfg=TimelineConfig(min_block_s=0))
    seen = []
    after = None
    for _ in range(10):
        page = tools.get_pending(limit=2, after=after)
        seen.append(page)
        if "Hay más pendiente" not in page:
            break
        marker = "get_pending(after='"
        i = page.index(marker) + len(marker)
        after = page[i : page.index("'", i)]
    combined = "\n".join(seen)
    for phrase in ("primero largo", "segundo corto", "tercero empate", "cuarto final"):
        assert phrase in combined


def test_get_pending_excludes_open_meetings(store):
    sid = store.open_session(T0, Activity("active", "ms-teams.exe", None, "Call"))
    store.close_session(sid, T0 + 10 * MIN)
    m_closed = store.open_meeting(T0, "Teams")
    store.touch_meeting(m_closed, T0 + 5 * MIN, closed=True)
    m_open = store.open_meeting(T0 + 6 * MIN, "Zoom")
    store.touch_meeting(m_open, T0 + 8 * MIN, closed=False)

    text = Tools(db_path=store.db_path, cfg=TimelineConfig(min_block_s=0)).get_pending()
    assert "📞 reunión (Teams)" in text
    assert "Zoom" not in text


def test_schema_v4_to_v5_migration_fts_rowid_and_optimize(tmp_path):
    db = tmp_path / "v4.db"
    conn = connect(db)
    for v in (1, 2, 3, 4):
        conn.executescript(f"BEGIN;\n{MIGRATIONS[v]}\nPRAGMA user_version={v};\nCOMMIT;")
    # Pre-v5 audio row (will have fts_rowid = NULL after migration).
    cur = conn.execute(
        "INSERT INTO audio_segments (start_ts, end_ts, source, source_process, transcript,"
        " language, confidence, chunk_key)"
        " VALUES (?, ?, 'mic', NULL, 'eco viejo', 'es', 0.9, 'k0')",
        (T0, T0 + 1000),
    )
    old_id = cur.lastrowid
    conn.execute(
        "INSERT INTO search_fts (kind, ref_id, ts, text) VALUES ('audio', ?, ?, 'eco viejo')",
        (old_id, T0),
    )
    conn.commit()
    assert migrate(conn) == SCHEMA_VERSION == 9
    indexes = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
    }
    for expected in (
        "ix_ws_open",
        "ix_ss_file_ts",
        "ix_ss_ocr_ts",
        "ix_ss_mon_ocr",
        "ix_as_src_end",
        "ix_meetings_open",
        "ix_meetings_end",
    ):
        assert expected in indexes
    assert conn.execute("PRAGMA cache_size").fetchone()[0] == -16000
    assert conn.execute("PRAGMA temp_store").fetchone()[0] == 2  # MEMORY
    conn.close()

    store = Store(db)
    # New v5 audio row stores fts_rowid and deletes via rowid cleanly.
    store.add_audio_segments("k1", "mic", None, "es", [(T0 + 2000, T0 + 3000, "eco nuevo", 0.9)])
    c2 = sqlite3.connect(db)
    new_row = c2.execute(
        "SELECT id, fts_rowid FROM audio_segments WHERE chunk_key = 'k1'"
    ).fetchone()
    assert new_row is not None and new_row[1] is not None
    c2.close()

    store.delete_audio_segment(new_row[0])
    store.delete_audio_segment(old_id)  # fallback path when fts_rowid IS NULL
    store.optimize()
    store.close()

    r = Reader(db)
    assert r.search("eco", None, None, 10) == []
    r.close()


def test_reader_tolerates_unmigrated_v3_and_v4_databases(tmp_path):
    for target_v in (1, 3, 4, 5, 6, 7):
        db = tmp_path / f"v{target_v}.db"
        conn = connect(db)
        for v in range(1, target_v + 1):
            if v == 6:
                _migrate_v6(conn)
            elif v == 7:
                _migrate_v7(conn)
            else:
                conn.executescript(f"BEGIN;\n{MIGRATIONS[v]}\nPRAGMA user_version={v};\nCOMMIT;")
        conn.close()
        r = Reader(db)
        assert r.schema_version == target_v
        assert r.open_meetings() == []
        assert r.meeting(1) is None
        assert r.meeting_by_id(1) is None
        assert r.meetings_recent() == []
        stats = r.db_stats()
        assert stats["schema_version"] == target_v
        assert stats["semantic_embeddings"] == 0
        r.close()
        if target_v < 6:
            assert update_meeting_meta(db, 1, "Título", "Notas") is False
        t = Tools(db_path=db, cfg=TimelineConfig())
        assert "Sin reuniones" in t.get_meetings("2026-09-30")
        assert f"esquema v{target_v}" in t.get_status()


def test_schema_v5_to_v6_idempotent_and_meeting_meta(tmp_path):
    db = tmp_path / "v5.db"
    conn = connect(db)
    for v in (1, 2, 3, 4, 5):
        conn.executescript(f"BEGIN;\n{MIGRATIONS[v]}\nPRAGMA user_version={v};\nCOMMIT;")
    # Pre-add one column to ensure _migrate_v6 is truly idempotent via PRAGMA table_info.
    conn.execute("ALTER TABLE meetings ADD COLUMN service TEXT")
    conn.commit()
    assert migrate(conn) == SCHEMA_VERSION == 9
    _migrate_v6(conn)  # calling again is a safe no-op
    cols = {r[1] for r in conn.execute("PRAGMA table_info(meetings)").fetchall()}
    assert {"service", "title", "notes"} <= cols
    conn.close()

    store = Store(db)
    mid = store.open_meeting(T0, "chrome", service="Google Meet")
    store.touch_meeting(mid, T0 + 20 * MIN, closed=True)
    store.close()

    assert update_meeting_meta(db, mid, "  Sprint review  ", "  Acordamos v6  ") is True
    assert update_meeting_meta(db, 999, "Nope", None) is False
    with pytest.raises(ValueError):
        update_meeting_meta(db, mid, "x" * 201, None)
    with pytest.raises(ValueError):
        update_meeting_meta(db, mid, None, "y" * 10_001)

    r = Reader(db)
    m = r.meeting_by_id(mid)
    assert m is not None
    assert m.service == "Google Meet"
    assert m.title == "Sprint review"
    assert m.notes == "Acordamos v6"
    assert [x.id for x in r.meetings_recent(limit=10)] == [mid]
    r.close()

    # Empty whitespace clears title/notes to None.
    assert update_meeting_meta(db, mid, "   ", "") is True
    r = Reader(db)
    m2 = r.meeting_by_id(mid)
    assert m2 is not None and m2.title is None and m2.notes is None
    r.close()


def test_schema_v6_to_v7_idempotent(tmp_path):
    db = tmp_path / "v6.db"
    conn = connect(db)
    for v in range(1, 7):
        if v == 6:
            _migrate_v6(conn)
        else:
            conn.executescript(f"BEGIN;\n{MIGRATIONS[v]}\nPRAGMA user_version={v};\nCOMMIT;")
    # Pre-add one column to verify _migrate_v7 is idempotent via PRAGMA table_info.
    conn.execute("ALTER TABLE audio_segments ADD COLUMN speaker_confidence REAL")
    conn.commit()
    assert migrate(conn) == SCHEMA_VERSION == 9
    _migrate_v7(conn)  # calling again is a safe no-op
    _migrate_v8(conn)  # calling again is a safe no-op
    cols = {r[1] for r in conn.execute("PRAGMA table_info(audio_segments)").fetchall()}
    assert {"speaker_id", "speaker_confidence", "speaker_manual", "embedding"} <= cols
    tables = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    }
    assert {"speakers", "speaker_samples", "semantic_embeddings"} <= tables
    conn.close()
