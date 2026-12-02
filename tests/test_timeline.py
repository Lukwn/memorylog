from conftest import MIN, T0

from memorylog.config import TimelineConfig
from memorylog.models import SessionRow
from memorylog.timeline import build_blocks, render_timeline, totals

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
