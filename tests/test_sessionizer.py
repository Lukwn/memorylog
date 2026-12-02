from conftest import MIN, T0, fg

from memorylog.collector.exclusions import ExclusionMatcher
from memorylog.collector.sessionizer import Sessionizer, classify
from memorylog.config import ExclusionConfig
from memorylog.db.queries import Reader
from memorylog.models import Activity


def active(proc: str, title: str) -> Activity:
    return Activity("active", proc, f"C:/{proc}", title)


def sessions(store):
    r = Reader(store.db_path)
    try:
        return r.sessions_between(0, 2**62)
    finally:
        r.close()


def test_one_row_per_session_not_per_sample(store):
    s = Sessionizer(store, heartbeat_ms=10_000)
    for i in range(30):  # one minute of samples every 2 s
        s.observe(active("code.exe", "a.py"), T0 + i * 2000)
    rows = sessions(store)
    assert len(rows) == 1
    assert rows[0].end_ts >= T0 + 50_000  # heartbeats persisted the end


def test_title_and_process_changes_split_sessions(store):
    s = Sessionizer(store, heartbeat_ms=10_000)
    s.observe(active("code.exe", "a.py"), T0)
    s.observe(active("code.exe", "b.py"), T0 + MIN)
    s.observe(active("chrome.exe", "docs"), T0 + 2 * MIN)
    s.close(T0 + 3 * MIN)
    rows = sessions(store)
    assert [(r.process_name, r.window_title) for r in rows] == [
        ("code.exe", "a.py"),
        ("code.exe", "b.py"),
        ("chrome.exe", "docs"),
    ]
    assert rows[0].end_ts == rows[1].start_ts == T0 + MIN
    assert all(r.closed for r in rows)


def test_unknown_sample_keeps_current_session(store):
    s = Sessionizer(store, heartbeat_ms=10_000)
    s.observe(active("code.exe", "a.py"), T0)
    s.observe(None, T0 + 2000)
    assert len(sessions(store)) == 1


def test_idle_is_backdated_to_last_input(store):
    s = Sessionizer(store, heartbeat_ms=10_000)
    s.observe(active("code.exe", "a.py"), T0)
    last_input = T0 + 5 * MIN
    now = last_input + 5 * MIN  # threshold crossed 5 minutes later
    s.observe(Activity.blank("idle"), now, idle_since=last_input)
    s.close(now + MIN)
    work, idle = sessions(store)
    assert work.end_ts == last_input
    assert idle.state == "idle" and idle.start_ts == last_input
    assert idle.process_name is None and idle.window_title is None


def test_crash_recovery_closes_open_session_at_last_heartbeat(store):
    s = Sessionizer(store, heartbeat_ms=10_000)
    s.observe(active("code.exe", "a.py"), T0)
    s.observe(active("code.exe", "a.py"), T0 + 12_000)  # heartbeat persisted
    s.observe(active("code.exe", "a.py"), T0 + 14_000)  # lost in the "crash"
    assert store.close_dangling() == 1
    (row,) = sessions(store)
    assert row.closed and row.end_ts == T0 + 12_000


def test_classify_priorities():
    matcher = ExclusionMatcher(ExclusionConfig(processes=["keepass.exe"]))
    w = fg("KeePass.exe", "secret db")
    base = dict(paused=False, locked=False, idle_s=0, idle_threshold_s=300, fg=w, matcher=matcher)
    assert classify(**base).state == "excluded"
    assert classify(**{**base, "idle_s": 301}).state == "idle"
    assert classify(**{**base, "locked": True}).state == "locked"
    assert classify(**{**base, "paused": True, "locked": True}).state == "paused"
    assert classify(**{**base, "fg": None}) is None
    ok = classify(**{**base, "fg": fg("code.exe", "x")})
    assert ok == Activity("active", "code.exe", "C:/code.exe", "x")


def test_sleep_gap_closes_previous_session_at_last_sample(store):
    s = Sessionizer(store, heartbeat_ms=10_000, max_gap_ms=60_000)
    s.observe(active("code.exe", "a.py"), T0)
    s.observe(active("code.exe", "a.py"), T0 + 2000)
    wake = T0 + 2 * 60 * MIN  # 2 hours later (laptop sleep)
    s.observe(Activity.blank("locked"), wake)
    s.close(wake + 10_000)
    work, locked = sessions(store)
    assert work.process_name == "code.exe" and work.end_ts == T0 + 2000 and work.closed
    assert locked.state == "locked" and locked.start_ts == wake


def test_sleep_gap_same_window_opens_fresh_session(store):
    s = Sessionizer(store, heartbeat_ms=10_000, max_gap_ms=60_000)
    s.observe(active("code.exe", "a.py"), T0)
    s.observe(active("code.exe", "a.py"), T0 + 2000)
    wake = T0 + 60 * MIN  # 1 hour later, wakes straight to same window
    s.observe(active("code.exe", "a.py"), wake)
    s.close(wake + 10_000)
    first, second = sessions(store)
    assert first.end_ts == T0 + 2000 and first.closed
    assert second.start_ts == wake and second.end_ts == wake + 10_000


def test_sleep_gap_with_none_activity_still_closes_prior(store):
    s = Sessionizer(store, heartbeat_ms=10_000, max_gap_ms=60_000)
    s.observe(active("code.exe", "a.py"), T0)
    s.observe(None, T0 + 10 * MIN)
    (row,) = sessions(store)
    assert row.closed and row.end_ts == T0
