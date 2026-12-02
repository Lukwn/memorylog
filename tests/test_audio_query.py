import sqlite3
from datetime import date

from conftest import MIN, T0

from memorylog.config import TimelineConfig
from memorylog.db.queries import Reader, advance_cursor
from memorylog.db.schema import MIGRATIONS, SCHEMA_VERSION, connect, migrate
from memorylog.db.store import Store
from memorylog.export_md import export_day
from memorylog.mcp_server import Tools
from memorylog.models import Activity
from memorylog.timeutil import iso


def add_audio(store, start_min, end_min, text, process="ms-teams.exe", source="system"):
    start, end = T0 + int(start_min * MIN), T0 + int(end_min * MIN)
    store.add_audio_segments(f"{start}-{source}", source, process, "es", [(start, end, text, 0.9)])


def tools(store, **cfg):
    return Tools(db_path=store.db_path, cfg=TimelineConfig(min_block_s=0, **cfg), excerpt_chars=40)


def test_migration_v1_to_v2_keeps_data(tmp_path):
    db = tmp_path / "v1.db"
    conn = connect(db)
    conn.executescript("BEGIN;" + MIGRATIONS[1] + "PRAGMA user_version=1; COMMIT;")
    conn.execute(
        "INSERT INTO window_sessions (start_ts, end_ts, state, process_name, window_title, closed)"
        " VALUES (1, 2, 'active', 'code.exe', 'a.py', 1)"
    )
    conn.execute("UPDATE cursors SET last_ts = 2, last_id = 1 WHERE name = 'claude'")
    conn.commit()
    assert migrate(conn) == SCHEMA_VERSION
    conn.close()
    r = Reader(db)
    assert r.sessions_between(0, 10)[0].window_title == "a.py"
    assert r.cursor("claude") == (2, 1) and r.audio_cursor("claude") == 0
    r.close()


def test_reader_tolerates_unmigrated_v1_database(tmp_path):
    db = tmp_path / "v1.db"
    conn = connect(db)
    conn.executescript("BEGIN;" + MIGRATIONS[1] + "PRAGMA user_version=1; COMMIT;")
    conn.close()
    r = Reader(db)
    assert r.audio_between(0, 10**15) == [] and r.pending_audio(0, 0, 10) == []
    r.close()
    assert advance_cursor(db, "claude", 5, 10) == 5


def test_audio_cursor_handles_late_transcription(store):
    add_audio(store, 0, 1, "uno")
    add_audio(store, 1, 2, "dos")
    now = T0 + 60 * MIN
    advance_cursor(store.db_path, "claude", T0 + 2 * MIN, now)
    add_audio(store, 1.5, 1.8, "tarde")  # transcribed after the cursor moved past it
    text = tools(store).get_pending()
    assert "tarde" in text and "uno" not in text and "dos" not in text


def test_audio_cursor_uses_contiguous_prefix(store):
    add_audio(store, 0, 10, "largo", source="mic", process=None)  # id 1, ends late
    add_audio(store, 1, 2, "corto")  # id 2, ends early
    advance_cursor(store.db_path, "claude", T0 + 5 * MIN, T0 + 60 * MIN)
    r = Reader(store.db_path)
    assert r.audio_cursor("claude") == 0  # id 1 not finished by the target: nothing skipped
    r.close()
    advance_cursor(store.db_path, "claude", T0 + 10 * MIN, T0 + 60 * MIN)
    r = Reader(store.db_path)
    assert r.audio_cursor("claude") == 2
    r.close()


def test_audio_cursor_not_blocked_by_open_session(store):
    store.open_session(T0, Activity("active", "ms-teams.exe", None, "Reunión"))  # stays open
    add_audio(store, 1, 2, "primera parte")
    advance_cursor(store.db_path, "claude", T0 + 3 * MIN, T0 + 60 * MIN)
    assert "primera parte" not in tools(store).get_pending()


def test_get_pending_includes_audio_excerpts(store):
    s = store.open_session(T0, Activity("active", "ms-teams.exe", None, "Reunión semanal"))
    store.close_session(s, T0 + 10 * MIN)
    add_audio(store, 1, 2, "Buenos días, repasamos el estado del proyecto memorylog y los riesgos")
    text = tools(store).get_pending()
    assert "Audio nuevo: 1 segmento en 1 tramo" in text
    assert "1 cambio de ventana en 1 bloque" in text
    assert "09:01–09:02 1m ♪ ms-teams.exe (es): «Buenos días, repasamos el estado del pr…»" in text
    assert "get_audio_transcript" in text
    assert f"up_to: {iso(T0 + 10 * MIN)}" in text


def test_get_audio_transcript_merges_close_segments(store):
    add_audio(store, 0, 0.5, "Primera frase.")
    add_audio(store, 0.51, 1, "Segunda frase.")
    add_audio(store, 5, 6, "Otra conversación.", source="mic", process=None)
    text = tools(store).get_audio_transcript("2026-09-30")
    lines = text.splitlines()
    assert lines[0] == "3 segmentos de audio"
    assert lines[1] == "09:00:00–09:01:00 ms-teams.exe (es): Primera frase. Segunda frase."
    assert lines[2] == "09:05:00–09:06:00 micrófono (es): Otra conversación."


def test_timeline_interleaves_audio(store):
    s = store.open_session(T0, Activity("active", "code.exe", None, "a.py"))
    store.close_session(s, T0 + 10 * MIN)
    add_audio(store, 2, 3, "Hablando de otra cosa")
    text = tools(store).get_timeline("2026-09-30")
    lines = text.splitlines()
    assert lines[1].startswith("09:00–09:10 10m code.exe")
    assert lines[2] == "09:02–09:03 1m ♪ ms-teams.exe (es): «Hablando de otra cosa»"
    assert lines[-1] == "Audio: 1m de voz transcrita"


def test_search_finds_audio(store):
    add_audio(store, 2, 3, "Revisamos el presupuesto de la campaña")
    text = tools(store).search("presupuesto")
    assert "♪ ms-teams.exe" in text and "[presupuesto]" in text


def test_markdown_has_audio_section(store, tmp_path):
    add_audio(store, 2, 3, "Revisamos el presupuesto")
    dest = export_day(store.db_path, tmp_path, date(2026, 9, 30), TimelineConfig())
    text = dest.read_text(encoding="utf-8")
    assert "## Audio" in text and "> Revisamos el presupuesto" in text


def test_add_audio_segments_is_idempotent(tmp_path):
    store = Store(tmp_path / "x.db")
    rows = [(T0, T0 + 1000, "hola", 0.9)]
    assert store.add_audio_segments("k", "system", None, "es", rows) == 1
    assert store.add_audio_segments("k", "system", None, "es", rows) == 0
    conn = sqlite3.connect(store.db_path)
    assert conn.execute("SELECT count(*) FROM search_fts").fetchone()[0] == 1
    conn.close()
    store.close()
