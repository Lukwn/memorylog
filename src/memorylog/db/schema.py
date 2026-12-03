"""SQLite schema, migrations and connection helpers.

All timestamps are INTEGER milliseconds since the Unix epoch (UTC).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

STATES = ("active", "idle", "locked", "paused", "excluded")

MIGRATIONS: dict[int, str] = {
    1: f"""
    CREATE TABLE window_sessions (
        id INTEGER PRIMARY KEY,
        start_ts INTEGER NOT NULL,
        end_ts INTEGER NOT NULL,
        state TEXT NOT NULL CHECK (state IN {STATES!r}),
        process_name TEXT,
        exe_path TEXT,
        window_title TEXT,
        closed INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX ix_ws_start ON window_sessions (start_ts);
    CREATE INDEX ix_ws_end ON window_sessions (end_ts, id);

    CREATE TABLE screenshots (
        id INTEGER PRIMARY KEY,
        ts INTEGER NOT NULL,
        monitor INTEGER NOT NULL,
        file_path TEXT,
        phash TEXT NOT NULL,
        window_session_id INTEGER REFERENCES window_sessions (id),
        ocr_text TEXT
    );
    CREATE INDEX ix_ss_ts ON screenshots (ts);

    CREATE TABLE cursors (
        name TEXT PRIMARY KEY,
        last_ts INTEGER NOT NULL,
        last_id INTEGER NOT NULL DEFAULT 0
    );
    INSERT INTO cursors (name, last_ts, last_id) VALUES ('claude', 0, 0);

    CREATE VIRTUAL TABLE search_fts USING fts5 (
        kind UNINDEXED,
        ref_id UNINDEXED,
        ts UNINDEXED,
        text,
        tokenize = 'unicode61 remove_diacritics 2'
    );
    """,
    2: """
    CREATE TABLE audio_segments (
        id INTEGER PRIMARY KEY,
        start_ts INTEGER NOT NULL,
        end_ts INTEGER NOT NULL,
        source TEXT NOT NULL CHECK (source IN ('system', 'mic')),
        source_process TEXT,
        transcript TEXT NOT NULL,
        language TEXT,
        confidence REAL,
        chunk_key TEXT NOT NULL,
        UNIQUE (chunk_key, start_ts)
    );
    CREATE INDEX ix_as_start ON audio_segments (start_ts);
    CREATE INDEX ix_as_end ON audio_segments (end_ts);

    ALTER TABLE cursors ADD COLUMN last_audio_id INTEGER NOT NULL DEFAULT 0;
    """,
    3: """
    -- none: taken before OCR existed; pending -> done | same | missing | error
    ALTER TABLE screenshots ADD COLUMN ocr_state TEXT NOT NULL DEFAULT 'none';
    CREATE INDEX ix_ss_ocr ON screenshots (ocr_state, id);
    """,
    4: """
    -- Calls detected by the meeting detector (app name only, never a title).
    CREATE TABLE meetings (
        id INTEGER PRIMARY KEY,
        start_ts INTEGER NOT NULL,
        end_ts INTEGER NOT NULL,
        app TEXT NOT NULL,
        closed INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX ix_meetings_start ON meetings (start_ts);
    """,
    5: """
    -- Direct FTS5 rowid link for O(1) echo deletion + hot-path indexes.
    ALTER TABLE audio_segments ADD COLUMN fts_rowid INTEGER;
    CREATE INDEX IF NOT EXISTS ix_ws_open ON window_sessions (start_ts) WHERE closed = 0;
    CREATE INDEX IF NOT EXISTS ix_ss_file_ts ON screenshots (ts) WHERE file_path IS NOT NULL;
    CREATE INDEX IF NOT EXISTS ix_ss_ocr_ts ON screenshots (ocr_state, ts);
    CREATE INDEX IF NOT EXISTS ix_ss_mon_ocr ON screenshots (monitor, ocr_state, id);
    CREATE INDEX IF NOT EXISTS ix_as_src_end ON audio_segments (source, end_ts, start_ts);
    CREATE INDEX IF NOT EXISTS ix_meetings_open ON meetings (start_ts) WHERE closed = 0;
    CREATE INDEX IF NOT EXISTS ix_meetings_end ON meetings (end_ts);
    """,
    6: """
    -- Meeting metadata: browser service label + user-editable title and notes.
    ALTER TABLE meetings ADD COLUMN service TEXT;
    ALTER TABLE meetings ADD COLUMN title TEXT;
    ALTER TABLE meetings ADD COLUMN notes TEXT;
    """,
    7: """
    -- Voice identification: speaker profiles, enrollment samples, per-segment embeddings.
    CREATE TABLE IF NOT EXISTS speakers (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE COLLATE NOCASE,
        centroid BLOB,
        sample_count INTEGER NOT NULL DEFAULT 0,
        model TEXT,
        created_ts INTEGER NOT NULL,
        updated_ts INTEGER NOT NULL
    );
    CREATE TABLE IF NOT EXISTS speaker_samples (
        id INTEGER PRIMARY KEY,
        speaker_id INTEGER NOT NULL REFERENCES speakers (id) ON DELETE CASCADE,
        embedding BLOB NOT NULL,
        duration_ms INTEGER NOT NULL DEFAULT 0,
        source_segment_id INTEGER REFERENCES audio_segments (id) ON DELETE SET NULL,
        created_ts INTEGER NOT NULL
    );
    CREATE INDEX IF NOT EXISTS ix_spksamp_speaker ON speaker_samples (speaker_id);
    ALTER TABLE audio_segments
        ADD COLUMN speaker_id INTEGER REFERENCES speakers (id) ON DELETE SET NULL;
    ALTER TABLE audio_segments ADD COLUMN speaker_confidence REAL;
    ALTER TABLE audio_segments ADD COLUMN speaker_manual INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE audio_segments ADD COLUMN embedding BLOB;
    CREATE INDEX IF NOT EXISTS ix_as_speaker
        ON audio_segments (speaker_id) WHERE speaker_id IS NOT NULL;
    """,
    8: """
    -- Local semantic search: dense vector embeddings for audio segments and meetings.
    CREATE TABLE IF NOT EXISTS semantic_embeddings (
        kind TEXT NOT NULL CHECK (kind IN ('audio', 'meeting')),
        ref_id INTEGER NOT NULL,
        ts INTEGER NOT NULL,
        model TEXT NOT NULL,
        embedding BLOB NOT NULL,
        PRIMARY KEY (kind, ref_id)
    );
    CREATE INDEX IF NOT EXISTS ix_sem_ts ON semantic_embeddings (ts);
    CREATE INDEX IF NOT EXISTS ix_sem_kind_ts ON semantic_embeddings (kind, ts);
    """,
    9: """
    -- Foreign keys are enforced: without this index every session DELETE (purge)
    -- scanned all screenshots.
    CREATE INDEX IF NOT EXISTS ix_shots_session ON screenshots (window_session_id);
    -- Meeting titles/notes become keyword-searchable (FTS kind 'meeting').
    DELETE FROM search_fts WHERE kind = 'meeting';
    INSERT INTO search_fts (kind, ref_id, ts, text)
        SELECT 'meeting', id, start_ts, trim(coalesce(title, '') || char(10) || coalesce(notes, ''))
        FROM meetings
        WHERE coalesce(title, '') <> '' OR coalesce(notes, '') <> '';
    """,
}

OCR_STATES = ("none", "pending", "done", "same", "missing", "error")

SCHEMA_VERSION = max(MIGRATIONS)


def connect(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        conn = sqlite3.connect(
            path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5, check_same_thread=False
        )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=5, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA cache_size=-16000")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.row_factory = sqlite3.Row
    return conn


def _migrate_v6(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(meetings)").fetchall()}
    with conn:
        for col in ("service", "title", "notes"):
            if col not in cols:
                conn.execute(f"ALTER TABLE meetings ADD COLUMN {col} TEXT")
        conn.execute("PRAGMA user_version=6")


def _migrate_v7(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(audio_segments)").fetchall()}
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS speakers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                centroid BLOB,
                sample_count INTEGER NOT NULL DEFAULT 0,
                model TEXT,
                created_ts INTEGER NOT NULL,
                updated_ts INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS speaker_samples (
                id INTEGER PRIMARY KEY,
                speaker_id INTEGER NOT NULL REFERENCES speakers (id) ON DELETE CASCADE,
                embedding BLOB NOT NULL,
                duration_ms INTEGER NOT NULL DEFAULT 0,
                source_segment_id INTEGER REFERENCES audio_segments (id) ON DELETE SET NULL,
                created_ts INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_spksamp_speaker ON speaker_samples (speaker_id)"
        )
        alter_cols = (
            ("speaker_id", "INTEGER REFERENCES speakers (id) ON DELETE SET NULL"),
            ("speaker_confidence", "REAL"),
            ("speaker_manual", "INTEGER NOT NULL DEFAULT 0"),
            ("embedding", "BLOB"),
        )
        for col, spec in alter_cols:
            if col not in cols:
                conn.execute(f"ALTER TABLE audio_segments ADD COLUMN {col} {spec}")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_as_speaker ON audio_segments (speaker_id)"
            " WHERE speaker_id IS NOT NULL"
        )
        conn.execute("PRAGMA user_version=7")


def _migrate_v8(conn: sqlite3.Connection) -> None:
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS semantic_embeddings (
                kind TEXT NOT NULL CHECK (kind IN ('audio', 'meeting')),
                ref_id INTEGER NOT NULL,
                ts INTEGER NOT NULL,
                model TEXT NOT NULL,
                embedding BLOB NOT NULL,
                PRIMARY KEY (kind, ref_id)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS ix_sem_ts ON semantic_embeddings (ts)")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_sem_kind_ts ON semantic_embeddings (kind, ts)")
        conn.execute("PRAGMA user_version=8")


def migrate(conn: sqlite3.Connection) -> int:
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    for version in sorted(v for v in MIGRATIONS if v > current):
        if version == 6:
            _migrate_v6(conn)
        elif version == 7:
            _migrate_v7(conn)
        elif version == 8:
            _migrate_v8(conn)
        else:
            try:
                conn.executescript(
                    "BEGIN;\n" + MIGRATIONS[version] + f"\nPRAGMA user_version={version};\nCOMMIT;"
                )
            except sqlite3.Error:
                # executescript leaves a failed script's transaction open: undo it so the
                # DB stays at the previous version instead of half-migrated.
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
    return conn.execute("PRAGMA user_version").fetchone()[0]
