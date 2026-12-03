import anyio
import numpy as np
from conftest import MIN, T0

from memorylog.audio.spool import ChunkMeta, Spool
from memorylog.cli import _parser
from memorylog.config import Settings, TimelineConfig
from memorylog.db.queries import update_meeting_meta
from memorylog.mcp_server import NO_DATA, Tools, _fts_query, build_server
from memorylog.models import Activity
from memorylog.timeutil import iso, now_ms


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
    # Quoted phrases stay intact for FTS5; operators & unmatched quotes are safely quoted.
    assert _fts_query('foo "bar baz" qux*') == '"foo" "bar baz" "qux"*'
    assert _fts_query('"exact phr"*') == '"exact phr"*'
    assert _fts_query('foo "unclosed') == '"foo" "unclosed"'
    assert _fts_query("a OR b NOT c") == '"a" "OR" "b" "NOT" "c"'
    assert _fts_query("   ") == '""'


def test_missing_database(tmp_path):
    t = Tools(db_path=tmp_path / "none.db", cfg=TimelineConfig())
    assert t.get_pending() == NO_DATA
    assert t.mark_processed("2026-09-30T10:00") == NO_DATA
    assert not (tmp_path / "none.db").exists()


EXPECTED_TOOLS = [
    "get_audio_transcript",
    "get_context",
    "get_meeting_transcript",
    "get_meetings",
    "get_pending",
    "get_screen_text",
    "get_screenshot",
    "get_screenshot_ocr",
    "get_speakers",
    "get_stats",
    "get_status",
    "get_timeline",
    "get_unidentified_voices",
    "label_speaker",
    "mark_processed",
    "rename_speaker",
    "search",
    "update_meeting",
]


def test_server_registers_tools_sync(settings: Settings):
    server = build_server(settings, cursor="antigravity")
    names = sorted(t.name for t in server._tool_manager.list_tools())
    assert names == EXPECTED_TOOLS


def test_server_registers_tools(settings: Settings):
    server = build_server(settings)

    async def names():
        return sorted(t.name for t in await server.list_tools())

    assert anyio.run(names) == EXPECTED_TOOLS


def test_get_meetings_and_meeting_transcript(store, tmp_path):
    m1 = store.open_meeting(T0, "Teams")
    store.touch_meeting(m1, T0 + 20 * MIN, closed=True)
    m2 = store.open_meeting(T0 + 30 * MIN, "Zoom")
    store.touch_meeting(m2, T0 + 40 * MIN, closed=False)
    store.add_audio_segments(
        "k1",
        "system",
        "ms-teams.exe",
        "es",
        [
            (T0 + 1 * MIN, T0 + 2 * MIN, "Arrancamos la reunión semanal.", 0.9),
            (T0 + 5 * MIN, T0 + 6 * MIN, "Revisamos el despliegue de la v5.", 0.9),
        ],
    )
    t = tools_for(store)
    listing = t.get_meetings("2026-09-30")
    assert "2 reuniones · duración total 30m" in listing
    assert f"#{m1} 2026-09-30 09:00–09:20 (20m) 📞 Teams" in listing
    assert "2 segmentos" in listing and "Arrancamos la reunión semanal." in listing
    assert (
        f"#{m2} 2026-09-30 09:30–09:40 (10m) 📞 Zoom (en curso) · sin audio transcrito" in listing
    )

    tr = t.get_meeting_transcript(m1)
    assert f"Reunión #{m1}" in tr
    assert "Arrancamos la reunión semanal." in tr
    assert "Revisamos el despliegue de la v5." in tr
    assert "Sin audio transcrito" in t.get_meeting_transcript(m2)
    assert "No existe la reunión #999" in t.get_meeting_transcript(999)


def test_get_context_and_get_screenshot_ocr(store):
    sid = store.open_session(T0, Activity("active", "code.exe", None, "queries.py - memorylog"))
    store.close_session(sid, T0 + 15 * MIN)
    m = store.open_meeting(T0 + 2 * MIN, "Teams")
    store.touch_meeting(m, T0 + 12 * MIN, closed=True)
    store.add_audio_segments(
        "k",
        "system",
        "ms-teams.exe",
        "es",
        [(T0 + 5 * MIN, T0 + 6 * MIN, "Revisar el índice SQL", 0.9)],
    )
    long_ocr = "Línea de error: " + ("detalle " * 120)
    sh1 = store.add_screenshot(T0 + 4 * MIN, 1, "a.jpg", "0" * 16, sid, ocr_pending=True)
    store.set_ocr_result(sh1, "done", long_ocr)
    sh2 = store.add_screenshot(T0 + 5 * MIN, 1, "b.jpg", "0" * 16, sid, ocr_pending=True)
    store.set_ocr_result(sh2, "same")
    sh3 = store.add_screenshot(T0 + 6 * MIN, 1, "c.jpg", "0" * 16, sid, ocr_pending=True)

    t = tools_for(store)
    ctx = t.get_context(iso(T0 + 5 * MIN), minutes=3)
    assert "Reuniones:" in ctx and "Teams" in ctx
    assert "Ventanas:" in ctx and "code.exe" in ctx
    assert "Audio:" in ctx and "Revisar el índice SQL" in ctx
    assert f"#{sh1}" in ctx and "get_screenshot_ocr" in ctx
    assert "no válida" in t.get_context("not-a-date")

    # Full untruncated OCR via get_screenshot_ocr
    full = t.get_screenshot_ocr(sh1)
    assert long_ocr in full and f"Captura #{sh1}" in full
    same = t.get_screenshot_ocr(sh2)
    assert "Igual que la captura anterior" in same and long_ocr in same
    assert "pendiente" in t.get_screenshot_ocr(sh3)
    assert "No existe la captura #999" in t.get_screenshot_ocr(999)


def test_get_stats_by_app_day_and_hour(store):
    s1 = store.open_session(T0, Activity("active", "Code.exe", None, "a.py"))
    store.close_session(s1, T0 + 40 * MIN)
    s2 = store.open_session(T0 + 40 * MIN, Activity("active", "code.exe", None, "b.py"))
    store.close_session(s2, T0 + 50 * MIN)
    s3 = store.open_session(T0 + 50 * MIN, Activity("active", "chrome.exe", None, "docs"))
    store.close_session(s3, T0 + 70 * MIN)
    m = store.open_meeting(T0 + 50 * MIN, "Teams")
    store.touch_meeting(m, T0 + 65 * MIN, closed=True)
    store.add_audio_segments(
        "k", "system", "ms-teams.exe", "es", [(T0 + 51 * MIN, T0 + 56 * MIN, "charla", 0.9)]
    )

    t = tools_for(store)
    by_app = t.get_stats("2026-09-30", group_by="app")
    assert "Por aplicación:" in by_app
    assert "Code.exe: 50m (71%)" in by_app
    assert "chrome.exe: 20m (29%)" in by_app
    assert "1 reunión (15m)" in by_app

    by_day = t.get_stats("2026-09-30", group_by="day")
    assert "Por día:" in by_day and "2026-09-30 (09:00–10:10)" in by_day

    by_hour = t.get_stats("2026-09-30", group_by="hour")
    assert "Por hora" in by_hour and "09:00–10:00" in by_hour and "10:00–11:00" in by_hour
    assert "Agrupación no válida" in t.get_stats("2026-09-30", group_by="month")


def test_get_status_and_spool_backlog_notice(store, tmp_path):
    now = now_ms()
    sid = store.open_session(now - 5_000, Activity("active", "code.exe", None, "main.py"))
    store.touch_session(sid, now)
    m = store.open_meeting(now - 30_000, "Teams")
    store.touch_meeting(m, now, closed=False)
    sh = store.add_screenshot(now - 2_000, 1, "x.jpg", "0" * 16, sid, ocr_pending=True)
    store.set_ocr_result(sh, "done", "hola")

    spool_dir = tmp_path / "audio_spool"
    spool = Spool(spool_dir)
    spool.write_chunk(
        ChunkMeta(
            key="chunk1",
            start_ts=now - 10_000,
            end_ts=now,
            source="system",
            source_process="ms-teams.exe",
        ),
        np.zeros(16000 * 10, dtype=np.float32),
    )

    t = Tools(
        db_path=store.db_path, cfg=TimelineConfig(), cursor="antigravity", spool_dir=spool_dir
    )
    status = t.get_status()
    assert "Colector: en marcha (activo)" in status
    assert f"Reunión en curso: #{m} Teams" in status
    assert "Cola de audio: 1 trozo pendientes (10s)" in status
    assert "cursor 'antigravity'" in status

    transcript = t.get_audio_transcript("2026-09-30")
    assert "Sin audio transcrito" in transcript
    assert "Aviso: hay 1 trozo de audio (10s) pendientes de transcribir" in transcript


def test_batched_search_mixed_kinds(store):
    s = store.open_session(T0, Activity("active", "code.exe", None, "despliegue aurora"))
    store.close_session(s, T0 + 5 * MIN)
    store.add_audio_segments(
        "k", "system", "ms-teams.exe", "es", [(T0 + 2 * MIN, T0 + 3 * MIN, "proyecto aurora", 0.9)]
    )
    sh = store.add_screenshot(T0 + 4 * MIN, 1, "a.jpg", "0" * 16, s, ocr_pending=True)
    store.set_ocr_result(sh, "done", "panel aurora operativo")

    text = tools_for(store).search("aurora")
    assert "🪟 code.exe" in text
    assert "♪ ms-teams.exe" in text
    assert "🖼 code.exe" in text


def test_cli_parser_new_options():
    p = _parser()
    mcp_args = p.parse_args(["mcp", "--cursor", "antigravity"])
    assert mcp_args.cursor == "antigravity"
    bench_args = p.parse_args(
        ["audio", "benchmark", "clip.wav", "--model", "large-v3-turbo", "--threads", "6"]
    )
    assert bench_args.model == "large-v3-turbo" and bench_args.threads == 6
    tl_args = p.parse_args(["timeline", "2026-09-30", "--all", "--after", "2026-09-30T10:00"])
    assert tl_args.all is True and tl_args.after == "2026-09-30T10:00"
    purge_args = p.parse_args(
        ["purge", "--from", "2026-09-30", "--process", "chrome.exe", "--apply"]
    )
    assert purge_args.from_ts == "2026-09-30" and purge_args.apply is True
    assert p.parse_args(["db", "stats"]).db_command == "stats"
    assert p.parse_args(["db", "vacuum"]).db_command == "vacuum"
    assert p.parse_args(["doctor"]).command == "doctor"
    assert p.parse_args(["mcp-config"]).command == "mcp-config"


def test_search_phrase_app_filter_bm25_and_pagination(store):
    # Newer single-mention hit in chrome, older high-density hit in code, plus audio.
    s_old = store.open_session(
        T0, Activity("active", "code.exe", None, "presupuesto anual presupuesto anual detalle")
    )
    store.close_session(s_old, T0 + 5 * MIN)
    s_split = store.open_session(
        T0 + 10 * MIN, Activity("active", "chrome.exe", None, "presupuesto del cierre anual")
    )
    store.close_session(s_split, T0 + 15 * MIN)
    s_new = store.open_session(
        T0 + 20 * MIN, Activity("active", "chrome.exe", None, "presupuesto anual")
    )
    store.close_session(s_new, T0 + 25 * MIN)
    store.add_audio_segments(
        "k",
        "system",
        "ms-teams.exe",
        "es",
        [(T0 + 30 * MIN, T0 + 31 * MIN, "presupuesto anual", 0.9)],
    )

    t = tools_for(store)
    # Exact quoted phrase excludes "presupuesto del cierre anual".
    phrase = t.search('"presupuesto anual"')
    assert "cierre" not in phrase and "3 resultados" in phrase

    # App filter (case-insensitive)
    only_code = t.search("presupuesto", app="CODE.EXE")
    assert "code.exe" in only_code and "chrome.exe" not in only_code and "ms-teams" not in only_code

    # BM25 relevance puts the higher-density hit (code.exe) before the newer chrome hit.
    rel = t.search('"presupuesto anual"', kind="title", sort="relevance")
    assert "por relevancia" in rel
    assert rel.index("code.exe") < rel.index("chrome.exe")

    # Pagination via `after` in both recent and relevance modes.
    for i in range(25):
        sid = store.open_session(
            T0 + (40 + i) * MIN,
            Activity("active", "code.exe", None, f"paginacion item {i} " + "z" * 40),
        )
        store.close_session(sid, T0 + (41 + i) * MIN)
    t_small = Tools(db_path=store.db_path, cfg=TimelineConfig(max_output_chars=700))
    p1 = t_small.search("paginacion", sort="recent")
    assert "Hay más resultados" in p1
    marker = "after='"
    after_val = p1[p1.index(marker) + len(marker) : p1.index("')", p1.index(marker))]
    p2 = t_small.search("paginacion", sort="recent", after=after_val)
    assert "paginacion" in p2 and p2 != p1

    r1 = t_small.search("paginacion", sort="relevance")
    assert "Hay más resultados" in r1 and "sort='relevance'" in r1
    after_off = r1[r1.index(marker) + len(marker) : r1.index("')", r1.index(marker))]
    assert int(after_off) > 0
    r2 = t_small.search("paginacion", sort="relevance", after=after_off)
    assert "paginacion" in r2 and r2 != r1


def test_meetings_mcp_shows_service_title_and_notes(store):
    m = store.open_meeting(T0, "chrome", service="Google Meet")
    store.touch_meeting(m, T0 + 15 * MIN, closed=True)
    update_meeting_meta(store.db_path, m, "Retrospectiva", "Mejorar tiempos de despliegue")
    t = tools_for(store)
    assert "Google Meet · chrome — Retrospectiva" in t.get_meetings("2026-09-30")
    tr = t.get_meeting_transcript(m)
    assert "Google Meet · chrome — Retrospectiva" in tr
    assert "Notas: Mejorar tiempos de despliegue" in tr


def test_recent_meetings_and_speaker_filter(store):
    m1 = store.open_meeting(T0, "Teams")
    store.touch_meeting(m1, T0 + 20 * MIN, closed=True)
    m2 = store.open_meeting(T0 + 30 * MIN, "Zoom")
    store.touch_meeting(m2, T0 + 40 * MIN, closed=True)
    store.add_audio_segments(
        "k1",
        "system",
        "ms-teams.exe",
        "es",
        [(T0 + 1 * MIN, T0 + 2 * MIN, "Lo que dice el resto del equipo.", 0.9)],
    )
    store.add_audio_segments(
        "k2", "mic", None, "es", [(T0 + 3 * MIN, T0 + 4 * MIN, "Esto lo digo yo.", 0.9)]
    )
    t = tools_for(store)
    recent = t.get_meetings(limit=1)
    assert "Últimas 1 reunión" in recent and f"#{m2}" in recent and f"#{m1}" not in recent
    assert f"#{m1}" in t.get_meetings(limit=5)

    mine = t.get_meeting_transcript(m1, speaker="Tú")
    assert "Esto lo digo yo." in mine and "resto del equipo" not in mine
    assert "Sin intervenciones de 'Nadie'" in t.get_meeting_transcript(m1, speaker="Nadie")


def test_get_screenshot_returns_downscaled_jpeg(store, tmp_path):
    from PIL import Image

    sid = store.open_session(T0, Activity("active", "code.exe", None, "editor"))
    rel = "screenshots/2026-09-30/x.jpg"
    path = store.db_path.parent / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (3000, 1500), (10, 20, 30)).save(path, "JPEG")
    shot = store.add_screenshot(T0 + MIN, 1, rel, "0" * 16, sid)
    t = tools_for(store)
    head, data = t.get_screenshot(shot)
    assert f"Captura #{shot}" in head and data is not None
    from io import BytesIO

    with Image.open(BytesIO(data)) as img:
        assert max(img.size) == 1280
    path.unlink()
    head, data = t.get_screenshot(shot)
    assert data is None and "ya no existe" in head
    assert t.get_screenshot(999)[1] is None
