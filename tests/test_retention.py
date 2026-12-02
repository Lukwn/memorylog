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
