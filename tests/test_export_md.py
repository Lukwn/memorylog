from datetime import date

from conftest import MIN, T0

from memorylog.config import TimelineConfig
from memorylog.export_md import export_day, md_escape
from memorylog.models import Activity


def test_export_day_writes_timeline_and_totals(store, tmp_path):
    a = store.open_session(T0, Activity("active", "code.exe", None, "store.py - memorylog"))
    store.close_session(a, T0 + 30 * MIN)
    b = store.open_session(T0 + 30 * MIN, Activity.blank("idle"))
    store.close_session(b, T0 + 40 * MIN)
    out = tmp_path / "md"

    dest = export_day(store.db_path, out, date(2026, 9, 30), TimelineConfig())

    assert dest == out / "2026-09-30.md"
    text = dest.read_text(encoding="utf-8")
    assert text.startswith("# Actividad 2026-09-30")
    assert "| code.exe | 30m |" in text
    assert "- **09:00–09:30** (30m) code.exe — store.py - memorylog" in text
    assert "(10m) \\[inactivo\\]" in text
    assert not list(out.glob("*.tmp"))


def test_export_regenerates_whole_file(store, tmp_path):
    out = tmp_path / "md"
    day = date(2026, 9, 30)
    export_day(store.db_path, out, day, TimelineConfig())
    assert "Sin actividad" in (out / "2026-09-30.md").read_text(encoding="utf-8")
    a = store.open_session(T0, Activity("active", "code.exe", None, "x"))
    store.close_session(a, T0 + MIN)
    export_day(store.db_path, out, day, TimelineConfig())
    text = (out / "2026-09-30.md").read_text(encoding="utf-8")
    assert "Sin actividad" not in text and "code.exe" in text


def test_md_escape():
    assert md_escape("a|b *c* [d]") == "a\\|b \\*c\\* \\[d\\]"
