import pytest
from conftest import MIN, T0

from memorylog.db.queries import Reader, update_meeting_meta
from memorylog.models import Activity
from memorylog.timeutil import to_local


def test_prune_ocr_text_removes_old_text_and_fts_only(store):
    s_old = store.open_session(T0, Activity("active", "code.exe", None, "old.py"))
    store.close_session(s_old, T0 + 5 * MIN)
    s_new = store.open_session(T0 + 60 * MIN, Activity("active", "code.exe", None, "new.py"))
    store.close_session(s_new, T0 + 65 * MIN)

    sh_old = store.add_screenshot(T0 + 1 * MIN, 1, "old.jpg", "0" * 16, s_old, ocr_pending=True)
    store.set_ocr_result(sh_old, "done", "secreto antiguo ocr")
    sh_new = store.add_screenshot(T0 + 61 * MIN, 1, "new.jpg", "0" * 16, s_new, ocr_pending=True)
    store.set_ocr_result(sh_new, "done", "texto reciente ocr")

    pruned = store.prune_ocr_text(T0 + 30 * MIN)
    assert pruned == 1

    r = Reader(store.db_path)
    try:
        old_row = r.screenshot(sh_old)
        new_row = r.screenshot(sh_new)
        assert old_row is not None and old_row.ocr_text is None and old_row.ocr_state == "none"
        assert new_row is not None and new_row.ocr_text == "texto reciente ocr"
        assert r.search("antiguo", None, None, 10) == []
        assert len(r.search("reciente", None, None, 10)) == 1
    finally:
        r.close()


def test_purge_requires_filter_and_valid_range(store):
    with pytest.raises(ValueError):
        store.purge()
    with pytest.raises(ValueError):
        store.purge(start_ms=T0 + 10 * MIN, end_ms=T0)


def test_purge_dry_run_and_apply_across_tables_fts_and_files(store, tmp_path):
    root = tmp_path / "data"
    day_str = f"{to_local(T0):%Y-%m-%d}"
    jpg_bad = root / "screenshots" / day_str / "bad.jpg"
    jpg_ok = root / "screenshots" / day_str / "ok.jpg"
    jpg_bad.parent.mkdir(parents=True, exist_ok=True)
    jpg_bad.write_bytes(b"jpg-bad")
    jpg_ok.write_bytes(b"jpg-ok")

    wav_bad = root / "audio" / day_str / "k_bad.wav"
    wav_ok = root / "audio" / day_str / "k_ok.wav"
    wav_bad.parent.mkdir(parents=True, exist_ok=True)
    wav_bad.write_bytes(b"wav-bad")
    wav_ok.write_bytes(b"wav-ok")

    # Matching records (bank / confidential)
    s_bad = store.open_session(T0, Activity("active", "chrome.exe", None, "Banca Secreta"))
    store.close_session(s_bad, T0 + 10 * MIN)
    sh_bad = store.add_screenshot(
        T0 + 2 * MIN,
        1,
        f"screenshots/{day_str}/bad.jpg",
        "0" * 16,
        s_bad,
        ocr_pending=True,
    )
    store.set_ocr_result(sh_bad, "done", "IBAN Banca Secreta 1234")
    store.add_audio_segments(
        "k_bad",
        "system",
        "chrome.exe",
        "es",
        [(T0 + 3 * MIN, T0 + 4 * MIN, "clave de banca secreta", 0.9)],
    )
    m_bad = store.open_meeting(T0 + 1 * MIN, "chrome", service="Google Meet")
    store.touch_meeting(m_bad, T0 + 9 * MIN, closed=True)
    update_meeting_meta(store.db_path, m_bad, "Banca Secreta", "nota privada")

    # Unrelated records (must survive untouched)
    s_ok = store.open_session(T0 + 30 * MIN, Activity("active", "code.exe", None, "memorylog"))
    store.close_session(s_ok, T0 + 40 * MIN)
    sh_ok = store.add_screenshot(
        T0 + 32 * MIN,
        1,
        f"screenshots/{day_str}/ok.jpg",
        "1" * 16,
        s_ok,
        ocr_pending=True,
    )
    store.set_ocr_result(sh_ok, "done", "def main(): pass")
    store.add_audio_segments(
        "k_ok",
        "system",
        "ms-teams.exe",
        "es",
        [(T0 + 33 * MIN, T0 + 34 * MIN, "hablando de código", 0.9)],
    )
    m_ok = store.open_meeting(T0 + 31 * MIN, "Teams")
    store.touch_meeting(m_ok, T0 + 39 * MIN, closed=True)

    # Dry run must report exact counts without deleting anything.
    dry = store.purge(pattern="(?i)banca secreta", dry_run=True, data_root=root)
    assert dry.dry_run is True
    assert dry.sessions == 1
    assert dry.screenshots == 1
    assert dry.audio_segments == 1
    assert dry.meetings == 1
    assert dry.fts_rows == 4  # title, ocr, audio and the meeting title (v9)
    assert dry.files_removed == 2
    assert jpg_bad.exists() and wav_bad.exists()

    assert dry.days == (to_local(T0).date(),)

    # An existing Markdown export of that day still quotes the purged data...
    from memorylog.config import TimelineConfig
    from memorylog.export_md import export_day, refresh_exports

    out_dir = tmp_path / "daily"
    md = export_day(store.db_path, out_dir, to_local(T0).date(), TimelineConfig())
    assert "Banca Secreta" in md.read_text(encoding="utf-8")

    # Apply removes matched DB rows, FTS rows, and disk files, preserving unrelated data.
    applied = store.purge(pattern="(?i)banca secreta", dry_run=False, data_root=root)
    # ...until it is regenerated from the purged DB.
    assert refresh_exports(store.db_path, out_dir, applied.days, TimelineConfig()) == 1
    assert "Banca Secreta" not in md.read_text(encoding="utf-8")
    assert list(out_dir.glob("*.tmp")) == []
    assert applied.dry_run is False
    assert applied.sessions == 1
    assert applied.screenshots == 1
    assert applied.audio_segments == 1
    assert applied.meetings == 1
    assert applied.files_removed == 2
    assert not jpg_bad.exists() and not wav_bad.exists()
    assert jpg_ok.exists() and wav_ok.exists()

    r = Reader(store.db_path)
    try:
        assert r.search("secreta", None, None, 10) == []
        assert len(r.sessions_between(0, T0 + 100 * MIN)) == 1
        assert len(r.screenshots_between(0, T0 + 100 * MIN)) == 1
        assert len(r.audio_between(0, T0 + 100 * MIN)) == 1
        assert [m.id for m in r.meetings_between(0, T0 + 100 * MIN)] == [m_ok]
    finally:
        r.close()
