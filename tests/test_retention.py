import sqlite3

from conftest import T0

from memorylog.collector.retention import purge_screenshots
from memorylog.models import Activity

DAY = 86_400_000


def _make_shot(store, root, ts, name):
    rel = f"screenshots/{name}.jpg"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(b"jpg")
    return store.add_screenshot(ts, 1, rel, "0" * 16, None)


def test_purge_deletes_old_images_but_keeps_rows(store, tmp_path):
    root = tmp_path
    sid = store.open_session(T0 - 10 * DAY, Activity("active", "code.exe", None, "old work"))
    store.close_session(sid, T0 - 10 * DAY + 60_000)
    old = _make_shot(store, root, T0 - 10 * DAY, "2026-09-20/old")
    new = _make_shot(store, root, T0 - 1 * DAY, "2026-09-29/new")
    orphan = root / "screenshots" / "2026-09-01" / "orphan.jpg"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"jpg")

    removed = purge_screenshots(store, root, days=7, now=T0)

    assert removed == 2
    assert not (root / "screenshots/2026-09-20/old.jpg").exists()
    assert not orphan.parent.exists()
    assert (root / "screenshots/2026-09-29/new.jpg").exists()
    conn = sqlite3.connect(store.db_path)
    paths = dict(conn.execute("SELECT id, file_path FROM screenshots").fetchall())
    titles = [r[0] for r in conn.execute("SELECT window_title FROM window_sessions")]
    conn.close()
    assert paths == {old: None, new: "screenshots/2026-09-29/new.jpg"}
    assert titles == ["old work"]


def test_purge_is_idempotent(store, tmp_path):
    _make_shot(store, tmp_path, T0 - 10 * DAY, "2026-09-20/old")
    assert purge_screenshots(store, tmp_path, days=7, now=T0) == 1
    assert purge_screenshots(store, tmp_path, days=7, now=T0) == 0


def test_purge_ocr_text_calls_store_and_respects_zero_days():
    from memorylog.collector.retention import purge_ocr_text

    seen = []

    class FakeStore:
        def prune_ocr_text(self, cutoff_ts: int) -> int:
            seen.append(cutoff_ts)
            return 7

    assert purge_ocr_text(FakeStore(), days=0, now=T0) == 0
    assert seen == []
    assert purge_ocr_text(FakeStore(), days=30, now=T0) == 7
    assert seen == [T0 - 30 * DAY]
    # Store without prune_ocr_text is a safe no-op
    assert purge_ocr_text(object(), days=30, now=T0) == 0


def test_maintenance_once_prunes_ocr_text_when_configured(tmp_path, caplog):
    import logging

    from conftest import FakeGrabber, FakeProbe

    from memorylog.collector.daemon import Collector
    from memorylog.config import Settings
    from memorylog.db.store import Store

    caplog.set_level(logging.INFO)
    s = Settings(storage={"data_dir": tmp_path / "data"}, export={"enabled": False})
    s.paths.ensure()
    store = Store(s.paths.db)
    pruned_cutoffs: list[int] = []
    store.prune_ocr_text = lambda cutoff: (pruned_cutoffs.append(cutoff), 4)[1]
    # Support both before and after RetentionConfig.ocr_text_days lands in config.py
    object.__setattr__(s.retention, "ocr_text_days", 14)

    collector = Collector(s, store, FakeProbe(), FakeGrabber, clock=lambda: T0)
    collector.maintenance_once(T0)
    assert pruned_cutoffs == [T0 - 14 * DAY]
    assert "ocr retention: 4 texts pruned" in caplog.text
    store.close()
