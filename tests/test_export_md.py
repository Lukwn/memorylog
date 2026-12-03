from datetime import date

from conftest import MIN, T0

from memorylog.config import TimelineConfig
from memorylog.db.queries import update_meeting_meta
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
    assert text.startswith("---\nfecha: 2026-09-30\n")
    assert "\n# Actividad 2026-09-30\n" in text
    assert "tiempo_activo: 30m" in text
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
    assert md_escape("a|b *c* [d]", table=False) == "a|b \\*c\\* \\[d\\]"
    # Readable titles: no escaping for intraword underscores or a mid-line '#'.
    assert md_escape("file_name.py - issue #12", table=False) == "file_name.py - issue #12"
    assert md_escape("_draft_ notes", table=False) == "\\_draft\\_ notes"
    assert md_escape("# heading", table=False) == "\\# heading"


def test_export_groups_audio_by_meeting_and_keeps_notes_markdown(store, tmp_path):
    m = store.open_meeting(T0, "Teams")
    store.touch_meeting(m, T0 + 20 * MIN, closed=True)
    update_meeting_meta(store.db_path, m, "Sprint review", "- **Decisión**: lanzar v2")
    store.add_audio_segments(
        "k1",
        "system",
        "ms-teams.exe",
        "es",
        [
            (T0 + 1 * MIN, T0 + 2 * MIN, "Empezamos la revisión del sprint.", 0.9),
            (T0 + 60 * MIN, T0 + 61 * MIN, "Un vídeo fuera de la reunión.", 0.9),
        ],
    )
    text = export_day(store.db_path, tmp_path / "md", date(2026, 9, 30), TimelineConfig())
    text = text.read_text(encoding="utf-8")
    assert "## Transcripciones de reuniones" in text
    assert "### 📞 09:00–09:20 Teams — Sprint review" in text
    meeting_part = text.split("### 📞")[1].split("## Audio")[0]
    assert "Empezamos la revisión" in meeting_part and "fuera de la reunión" not in meeting_part
    assert "fuera de la reunión" in text.split("## Audio")[1]
    assert "  > - **Decisión**: lanzar v2" in text  # notes are not escaped


def test_export_includes_meetings_and_keeps_pipes_outside_tables(store, tmp_path):
    a = store.open_session(T0, Activity("active", "code.exe", None, "a.py"))
    store.close_session(a, T0 + 10 * MIN)
    b = store.open_session(T0 + 10 * MIN, Activity("active", "code.exe", None, "b.py"))
    store.close_session(b, T0 + 25 * MIN)
    m1 = store.open_meeting(T0 + 5 * MIN, "Teams")
    store.touch_meeting(m1, T0 + 20 * MIN, closed=True)
    m2 = store.open_meeting(T0 + 30 * MIN, "Zoom")
    store.touch_meeting(m2, T0 + 40 * MIN, closed=False)

    dest = export_day(store.db_path, tmp_path / "md", date(2026, 9, 30), TimelineConfig())
    text = dest.read_text(encoding="utf-8")

    assert "## Reuniones" in text
    assert "2 reuniones · total 25m" in text
    assert "📞 Teams" in text
    assert "📞 Zoom *(en curso)*" in text
    assert "📞 reunión (Teams)" in text
    # Multiple titles in timeline bullet use unescaped ` | ` (not ` \| `).
    assert "b.py | a.py" in text
    assert "b.py \\| a.py" not in text


def test_export_day_with_only_meetings(store, tmp_path):
    m = store.open_meeting(T0, "chrome", service="Google Meet")
    store.touch_meeting(m, T0 + 15 * MIN, closed=True)
    update_meeting_meta(store.db_path, m, "Revisión semanal", "Punto 1\nPunto 2")
    dest = export_day(store.db_path, tmp_path / "md", date(2026, 9, 30), TimelineConfig())
    text = dest.read_text(encoding="utf-8")
    assert "## Reuniones" in text
    assert "📞 Google Meet · chrome — Revisión semanal" in text
    assert "  > Punto 1" in text and "  > Punto 2" in text
    assert "Sin actividad registrada." not in text
