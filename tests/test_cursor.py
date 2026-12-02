from conftest import MIN, T0

from memorylog.config import TimelineConfig
from memorylog.db.queries import Reader, advance_cursor
from memorylog.mcp_server import Tools
from memorylog.models import Activity
from memorylog.timeutil import iso


def fill(store, n, start=T0, closed_last=True):
    ids = []
    for i in range(n):
        sid = store.open_session(start + i * MIN, Activity("active", f"app{i}.exe", None, f"t{i}"))
        if i < n - 1 or closed_last:
            store.close_session(sid, start + (i + 1) * MIN)
        ids.append(sid)
    return ids


def cursor(store):
    r = Reader(store.db_path)
    try:
        return r.cursor("claude")
    finally:
        r.close()


def test_advance_is_idempotent_and_never_goes_back(store):
    fill(store, 5)
    now = T0 + 60 * MIN
    assert advance_cursor(store.db_path, "claude", T0 + 3 * MIN, now) == T0 + 3 * MIN
    assert advance_cursor(store.db_path, "claude", T0 + 3 * MIN, now) == T0 + 3 * MIN
    assert advance_cursor(store.db_path, "claude", T0 + 1 * MIN, now) == T0 + 3 * MIN
    assert cursor(store) == (T0 + 3 * MIN, 3)


def test_advance_is_clamped_to_now_and_open_session(store):
    fill(store, 3, closed_last=False)  # third session (starts T0+2m) still open
    now = T0 + 10 * MIN
    assert advance_cursor(store.db_path, "claude", T0 + 99 * MIN, now) == T0 + 2 * MIN
    store.close_dangling()
    assert advance_cursor(store.db_path, "claude", T0 + 99 * MIN, now) == now


def test_get_pending_does_not_advance_and_paginates(store):
    fill(store, 10)
    tools = Tools(db_path=store.db_path, cfg=TimelineConfig(min_block_s=0))
    page1 = tools.get_pending(limit=4)
    assert cursor(store) == (0, 0)
    assert "app0.exe" in page1 and "app3.exe" in page1 and "app4.exe" not in page1
    after = iso(T0 + 4 * MIN)
    assert f"up_to: {after}" in page1
    assert f"get_pending(after='{after}')" in page1

    page2 = tools.get_pending(limit=4, after=after)
    assert "app4.exe" in page2 and "app3.exe" not in page2

    tools.mark_processed(after)
    again = tools.get_pending(limit=100)
    assert "app3.exe" not in again and "app4.exe" in again and "Hay más" not in again


def test_get_pending_excludes_open_session(store):
    fill(store, 3, closed_last=False)
    tools = Tools(db_path=store.db_path, cfg=TimelineConfig(min_block_s=0))
    text = tools.get_pending()
    assert "En curso desde" in text and "(no incluida)" in text
    assert f"up_to: {iso(T0 + 2 * MIN)}" in text


def test_get_pending_respects_output_budget(store):
    for i in range(200):
        sid = store.open_session(T0 + i * MIN, Activity("active", f"app{i}.exe", None, "x" * 50))
        store.close_session(sid, T0 + (i + 1) * MIN)
    tools = Tools(db_path=store.db_path, cfg=TimelineConfig(min_block_s=0, max_output_chars=1500))
    text = tools.get_pending(limit=200)
    assert len(text) <= 1500
    assert "Hay más pendiente" in text
