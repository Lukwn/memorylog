import anyio
from conftest import MIN, T0

from memorylog.config import Settings, TimelineConfig
from memorylog.mcp_server import NO_DATA, Tools, _fts_query, build_server
from memorylog.models import Activity


def seed(store):
    for i, (proc, title) in enumerate(
        [("code.exe", "timeline.py - memorylog"), ("chrome.exe", "Documentación FTS5")]
    ):
        sid = store.open_session(T0 + i * 10 * MIN, Activity("active", proc, None, title))
        store.close_session(sid, T0 + (i + 1) * 10 * MIN)


def tools_for(store):
    return Tools(db_path=store.db_path, cfg=TimelineConfig())


def test_get_timeline_whole_day(store):
    seed(store)
    text = tools_for(store).get_timeline("2026-09-30")
    assert "09:00–09:10 10m code.exe — timeline.py - memorylog" in text
    assert "Totales: code.exe 10m · chrome.exe 10m" in text


def test_get_timeline_iso_range_and_bad_range(store):
    seed(store)
    t = tools_for(store)
    text = t.get_timeline("2026-09-30T09:10", "2026-09-30T09:20")
    assert "code.exe" not in text.splitlines()[1] and "chrome.exe" in text
    assert "Rango vacío" in t.get_timeline("2026-09-30T10:00", "2026-09-30T09:00")


def test_search_is_accent_insensitive_and_safe(store):
    seed(store)
    t = tools_for(store)
    assert "chrome.exe" in t.search("documentacion")
    assert "code.exe" in t.search("timel*")
    assert t.search('"; DROP TABLE x --') == "Sin resultados."
    assert t.search("timeline", start="2026-10-01") == "Sin resultados."


def _walk_pages(call):
    """Follow the 'Hay más ... after=...' hints; return the lines of every page."""
    import re

    pages, after = [], None
    for _ in range(50):
        text = call(after)
        pages.append(text)
        m = re.search(r"after='([^']+)'\) para la página siguiente", text)
        if not m:
            return pages
        after = m.group(1)
    raise AssertionError("pagination did not end")


def test_timeline_paginates_long_ranges(store):
    for i in range(300):
        sid = store.open_session(
            T0 + i * MIN, Activity("active", f"app{i % 2}.exe", None, f"documento {i} " + "x" * 80)
        )
        store.close_session(sid, T0 + (i + 1) * MIN)
    t = Tools(db_path=store.db_path, cfg=TimelineConfig(min_block_s=0, max_output_chars=2500))
    pages = _walk_pages(lambda after: t.get_timeline("2026-09-30", after=after))
    assert len(pages) > 3 and all(len(p) <= 2500 for p in pages)
    blocks = [ln for p in pages for ln in p.splitlines() if " app" in ln and "—" in ln]
    assert len(blocks) == 300 and len(set(blocks)) == 300  # every block exactly once
    assert "continuación desde" in pages[1]
    assert "get_timeline(start='2026-09-30', after=" in pages[0]


def test_screen_text_paginates(store, tmp_path):
    for i in range(60):
        shot = store.add_screenshot(T0 + i * MIN, 1, f"x{i}.jpg", "0" * 16, None, ocr_pending=True)
        store.set_ocr_result(shot, "done", f"pantalla número {i}\n" + "texto " * 80)
    t = Tools(db_path=store.db_path, cfg=TimelineConfig(max_output_chars=3000))
    pages = _walk_pages(lambda after: t.get_screen_text("2026-09-30", after=after))
    lines = [ln for p in pages for ln in p.splitlines() if " m1 " in ln]
    assert len(pages) > 2 and len(lines) == 60


def test_search_kind_filter_and_grouping(store):
    for i in range(5):  # the same title matched in 5 short sessions
        sid = store.open_session(
            T0 + i * MIN, Activity("active", "chrome.exe", None, "AcmeSync ticket")
        )
        store.close_session(sid, T0 + i * MIN + 30_000)
    store.add_audio_segments(
        "k", "system", "ms-teams.exe", "es", [(T0, T0 + 5000, "revisamos AcmeSync", 0.9)]
    )
    t = tools_for(store)
    text = t.search("acmesync")
    lines = text.splitlines()
    assert lines[0].startswith("2 resultados (6 coincidencias")
    assert "🪟 chrome.exe (2m) ×5 — [AcmeSync] ticket" in text
    assert "♪ ms-teams.exe" in text
    assert "🪟" not in t.search("acmesync", kind="audio")
    assert "♪" not in t.search("acmesync", kind="title")
    assert t.search("acmesync", kind="screen") == "Sin resultados."
    assert "Tipo no válido" in t.search("x", kind="video")


def test_fts_query_quoting():
    assert _fts_query('foo "bar" baz*') == '"foo" """bar""" "baz"*'
    assert _fts_query("   ") == '""'


def test_missing_database(tmp_path):
    t = Tools(db_path=tmp_path / "none.db", cfg=TimelineConfig())
    assert t.get_pending() == NO_DATA
    assert t.mark_processed("2026-09-30T10:00") == NO_DATA
    assert not (tmp_path / "none.db").exists()


def test_server_registers_tools(settings: Settings):
    server = build_server(settings)

    async def names():
        return sorted(t.name for t in await server.list_tools())

    assert anyio.run(names) == [
        "get_audio_transcript",
        "get_pending",
        "get_screen_text",
        "get_timeline",
        "mark_processed",
        "search",
    ]
