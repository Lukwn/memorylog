from datetime import date

from conftest import MIN, T0

from memorylog.config import TimelineConfig
from memorylog.db.queries import MeetingRow
from memorylog.models import AudioSegmentRow, SessionRow
from memorylog.timeline import (
    build_blocks,
    render_header,
    render_meeting_line,
    render_timeline,
    totals,
)
from memorylog.timeutil import day_bounds, to_local

CFG = TimelineConfig()
_ids = iter(range(1, 10_000))


def row(start_min, end_min, state="active", proc=None, title=None, closed=True):
    return SessionRow(
        id=next(_ids),
        start_ts=T0 + int(start_min * MIN),
        end_ts=T0 + int(end_min * MIN),
        state=state,
        process_name=proc,
        exe_path=None,
        window_title=title,
        closed=closed,
    )


def test_consecutive_sessions_of_same_app_merge():
    rows = [
        row(0, 10, proc="Code.exe", title="a.py"),
        row(10, 30, proc="code.exe", title="b.py"),
        row(30, 40, proc="chrome.exe", title="docs"),
        row(40, 45, proc="Code.exe", title="a.py"),
    ]
    blocks = build_blocks(rows, 15_000)
    assert [(b.process, b.duration_ms // MIN) for b in blocks] == [
        ("Code.exe", 30),
        ("chrome.exe", 10),
        ("Code.exe", 5),
    ]
    assert blocks[0].titles.most_common(1)[0][0] == "b.py"


def test_brief_blocks_are_grouped():
    rows = [
        row(0, 10, proc="code.exe", title="a"),
        row(10, 10.1, proc="explorer.exe", title="x"),
        row(10.1, 10.2, proc="chrome.exe", title="y"),
        row(10.2, 20, proc="code.exe", title="a"),
    ]
    blocks = build_blocks(rows, 15_000)
    assert [b.kind for b in blocks] == ["app", "brief", "app"]
    assert blocks[1].apps == ["explorer.exe", "chrome.exe"]


def test_gaps_are_shown_and_break_merging():
    rows = [row(0, 10, proc="code.exe"), row(30, 40, proc="code.exe")]
    blocks = build_blocks(rows, 15_000)
    assert [b.state for b in blocks] == ["active", "gap", "active"]


def test_totals_by_app_and_state():
    rows = [
        row(0, 10, proc="code.exe"),
        row(10, 15, state="idle"),
        row(15, 20, proc="code.exe"),
        row(20, 22, state="excluded"),
    ]
    apps, states = totals(rows)
    assert apps == {"code.exe": 15 * MIN}
    assert states == {"active": 15 * MIN, "idle": 5 * MIN, "excluded": 2 * MIN}


def test_render_is_compact_and_clipped():
    rows = [
        row(-30, 10, proc="code.exe", title="memorylog - store.py"),
        row(10, 12, state="excluded"),
        row(12, 20, proc="chrome.exe", title="Docs", closed=False),
    ]
    text = render_timeline(rows, T0, T0 + 20 * MIN, CFG)
    lines = text.splitlines()
    assert lines[0].startswith("2026-09-30 09:00–09:20 · activo 18m")
    assert lines[1] == "09:00–09:10 10m code.exe — memorylog - store.py"
    assert lines[2] == "09:10–09:12 2m [actividad excluida]"
    assert lines[3].endswith("chrome.exe — Docs (en curso)")
    assert lines[-1] == "Totales: code.exe 10m · chrome.exe 8m"


def test_long_titles_truncated_and_output_capped():
    title = "x" * 200
    rows = [row(i, i + 1, proc=f"app{i % 2}.exe", title=title) for i in range(300)]
    cfg = TimelineConfig(max_output_chars=2000)
    text = render_timeline(rows, T0, T0 + 300 * MIN, cfg)
    assert len(text) <= 2000
    assert "Hay más desde" in text
    assert "x" * 61 not in text


def test_totals_merges_app_casing_and_keeps_dominant():
    rows = [
        row(0, 5, proc="code.exe"),
        row(5, 25, proc="Code.exe"),
        row(25, 30, proc="CODE.EXE"),
    ]
    apps, states = totals(rows)
    assert apps == {"Code.exe": 30 * MIN}
    assert states == {"active": 30 * MIN}


def test_render_timeline_honors_excerpt_chars():
    long_speech = "palabra " * 30
    audio = [
        AudioSegmentRow(
            id=1,
            start_ts=T0,
            end_ts=T0 + MIN,
            source="system",
            source_process="ms-teams.exe",
            transcript=long_speech.strip(),
            language="es",
            confidence=0.9,
        )
    ]
    short_out = render_timeline([], T0, T0 + 5 * MIN, CFG, audio=audio, excerpt_chars=40)
    long_out = render_timeline([], T0, T0 + 5 * MIN, CFG, audio=audio, excerpt_chars=200)
    assert len(long_out) > len(short_out) + 100


def test_render_meeting_line_marks_open():
    closed = MeetingRow(1, T0, T0 + 15 * MIN, "Teams", True)
    running = MeetingRow(2, T0, T0 + 15 * MIN, "Teams", False)
    assert "(en curso)" not in render_meeting_line(closed)
    assert render_meeting_line(running).endswith("(en curso)")


def test_to_local_is_tz_aware_and_handles_epoch_zero():
    dt0 = to_local(0)
    assert dt0.tzinfo is not None
    dt_ms = to_local(T0 + 456)
    assert dt_ms.microsecond == 456_000


def test_render_header_whole_day_on_dst_fallback():
    start, end = day_bounds(date(2026, 10, 25))
    assert render_header(start, end, {}) == "2026-10-25 00:00–24:00"


def test_micro_switch_folding_merges_brief_glances_but_never_states():
    rows = [
        row(0, 10, proc="code.exe", title="a.py"),
        row(10, 10.1, proc="chrome.exe", title="docs"),  # 6 s < 15 s
        row(10.1, 20, proc="code.exe", title="b.py"),
        row(20, 20.1, proc="WindowsTerminal.exe", title="pwsh"),  # 6 s < 15 s
        row(20.1, 30, proc="code.exe", title="a.py"),
    ]
    folded = build_blocks(rows, 15_000, fold_micro_switches=True)
    assert len(folded) == 1
    assert folded[0].process == "code.exe"
    assert folded[0].duration_ms == 30 * MIN

    unfolded = build_blocks(rows, 15_000, fold_micro_switches=False)
    assert [b.kind for b in unfolded] == ["app", "brief", "app", "brief", "app"]

    # Excluded / idle states must NEVER be absorbed into surrounding app blocks.
    with_excl = [
        row(0, 10, proc="code.exe", title="a.py"),
        row(10, 10.1, state="excluded"),
        row(10.1, 20, proc="code.exe", title="a.py"),
    ]
    kept = build_blocks(with_excl, 15_000, fold_micro_switches=True)
    assert [b.kind for b in kept] == ["app", "brief", "app"]
    assert kept[1].apps == ["[actividad excluida]"]


def test_render_timeline_collapses_meeting_audio_under_meeting_line():
    m = MeetingRow(
        id=7,
        start_ts=T0,
        end_ts=T0 + 20 * MIN,
        app="chrome",
        closed=True,
        service="Google Meet",
        title="Planificación Q4",
    )
    in_meeting = [
        AudioSegmentRow(
            1, T0 + 1 * MIN, T0 + 2 * MIN, "system", "chrome.exe", "Hola equipo", "es", 0.9
        ),
        AudioSegmentRow(
            2, T0 + 2 * MIN, T0 + 3 * MIN, "mic", None, "Buenos días a todos", "es", 0.9
        ),
    ]
    outside = [
        AudioSegmentRow(
            3, T0 + 30 * MIN, T0 + 31 * MIN, "system", "vlc.exe", "Vídeo suelto", "es", 0.9
        )
    ]
    text = render_timeline([], T0, T0 + 40 * MIN, CFG, audio=in_meeting + outside, meetings=[m])
    lines = text.splitlines()
    meet_lines = [ln for ln in lines if "📞" in ln]
    standalone_audio = [ln for ln in lines if "♪" in ln and "📞" not in ln]
    assert len(meet_lines) == 1
    assert "reunión (Google Meet · chrome) — Planificación Q4" in meet_lines[0]
    assert "get_meeting_transcript(7)" in meet_lines[0]
    assert "Hola equipo" in meet_lines[0]
    assert len(standalone_audio) == 1 and "Vídeo suelto" in standalone_audio[0]
