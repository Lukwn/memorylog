import logging
import sqlite3

import pytest
from conftest import T0, FakeGrabber, FakeProbe, fg, noise_image

from memorylog.collector.daemon import Collector
from memorylog.collector.exclusions import ExclusionMatcher
from memorylog.config import ExclusionConfig, Settings
from memorylog.db.store import Store

SECRET_TITLE = "Banco Ejemplo - Posición global - IBAN ES00"


def test_matcher_by_process_case_insensitive():
    m = ExclusionMatcher(ExclusionConfig(processes=["KeePassXC.exe"]))
    assert m.is_excluded("keepassxc.EXE", "anything")
    assert not m.is_excluded("code.exe", "keepassxc.exe")


def test_matcher_excludes_uwp_package_family_names():
    m = ExclusionMatcher(ExclusionConfig(processes=["ms-teams.exe", "Skype.exe", "app.exe"]))
    assert m.is_excluded_app("msteams_8wekyb3d8bbwe")
    assert m.is_excluded_app("microsoft.skypeapp_kzf8qxf38zg5c")
    assert m.is_excluded_app("ms-teams.exe")
    assert not m.is_excluded_app("zoom.exe")
    # Short 3-char process name must not spuriously match unrelated packages
    assert not m.is_excluded_app("microsoft.otherapp_12345")


def test_matcher_by_title_regex():
    m = ExclusionMatcher(ExclusionConfig(title_patterns=[r"(?i)banco|bank", r"^Private "]))
    assert m.is_excluded("chrome.exe", SECRET_TITLE)
    assert m.is_excluded("firefox.exe", "Private Browsing")
    assert not m.is_excluded("chrome.exe", "not private")
    assert not m.is_excluded(None, None)


@pytest.fixture
def excluding_settings(tmp_path):
    return Settings(
        storage={"data_dir": tmp_path / "data"},
        exclusions={"processes": ["KeePassXC.exe"], "title_patterns": ["(?i)banco"]},
    )


def _all_text(db_path) -> str:
    conn = sqlite3.connect(db_path)
    try:
        chunks = []
        for table in ("window_sessions", "screenshots", "search_fts"):
            for r in conn.execute(f"SELECT * FROM {table}"):
                chunks.append(" ".join(str(v) for v in r))
        return "\n".join(chunks)
    finally:
        conn.close()


def test_excluded_window_leaves_no_trace(excluding_settings, caplog):
    s = excluding_settings
    s.paths.ensure()
    store = Store(s.paths.db)
    probe = FakeProbe()
    grabber = FakeGrabber()
    collector = Collector(s, store, probe, lambda: grabber, clock=lambda: T0)
    caplog.set_level(logging.DEBUG)

    probe.fg = fg("chrome.exe", SECRET_TITLE, hwnd=7)
    for i in range(5):
        collector.sample_once(T0 + i * 2000)
        assert collector.screenshot_once(T0 + i * 2000) == 0
    probe.fg = fg("KeePassXC.exe", "Passwords.kdbx - KeePassXC", hwnd=8)
    collector.sample_once(T0 + 20_000)
    assert collector.screenshot_once(T0 + 20_000) == 0
    probe.fg = fg("code.exe", "notes.md", hwnd=9)
    collector.sample_once(T0 + 30_000)
    collector.sessionizer.close(T0 + 40_000)
    store.close()

    dump = _all_text(s.paths.db)
    assert "Banco" not in dump and "IBAN" not in dump
    assert "KeePass" not in dump and "kdbx" not in dump
    assert "excluded" in dump and "notes.md" in dump
    assert grabber.grabs == []
    assert not list((s.paths.root / "screenshots").rglob("*.jpg"))
    assert "Banco" not in caplog.text and "kdbx" not in caplog.text


def test_window_switching_to_excluded_during_grab_is_discarded(excluding_settings):
    s = excluding_settings
    s.paths.ensure()
    store = Store(s.paths.db)
    probe = FakeProbe()

    class SwitchingGrabber(FakeGrabber):
        def grab(self, monitor):
            img = super().grab(monitor)
            probe.fg = fg("chrome.exe", SECRET_TITLE, hwnd=7)  # user switches mid-grab
            return img

    grabber = SwitchingGrabber()
    collector = Collector(s, store, probe, lambda: grabber, clock=lambda: T0)
    probe.fg = fg("code.exe", "notes.md", hwnd=9)
    collector.sample_once(T0)
    assert collector.screenshot_once(T0) == 0
    assert grabber.grabs == [1]
    assert not list((s.paths.root / "screenshots").rglob("*.jpg"))
    store.close()


def test_active_window_is_captured_and_indexed(settings):
    settings.paths.ensure()
    store = Store(settings.paths.db)
    probe = FakeProbe()
    grabber = FakeGrabber()
    collector = Collector(settings, store, probe, lambda: grabber, clock=lambda: T0)
    probe.fg = fg("code.exe", "notes.md", hwnd=9)
    collector.sample_once(T0)
    assert collector.screenshot_once(T0) == 1
    assert len(list((settings.paths.root / "screenshots").rglob("*.jpg"))) == 1
    store.close()
    assert "notes.md" in _all_text(settings.paths.db)


CHAT_TITLE = "Chat | Maialen que haceees | Timestamp"


def test_screen_excluded_app_keeps_time_but_no_title_or_screenshots(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    s = Settings(
        storage={"data_dir": tmp_path / "data"},
        exclusions={"screen_processes": ["ms-teams.exe"]},
    )
    s.paths.ensure()
    store = Store(s.paths.db)
    probe = FakeProbe()
    grabber = FakeGrabber()
    collector = Collector(s, store, probe, lambda: grabber, clock=lambda: T0)
    probe.fg = fg("ms-teams.exe", CHAT_TITLE, hwnd=3)
    for i in range(5):
        collector.sample_once(T0 + i * 2000)
        assert collector.screenshot_once(T0 + i * 2000) == 0
    probe.fg = fg("code.exe", "notes.md", hwnd=9)
    collector.sample_once(T0 + 60_000)
    collector.sessionizer.close(T0 + 70_000)
    store.close()

    conn = sqlite3.connect(s.paths.db)
    rows = conn.execute(
        "SELECT state, process_name, window_title, end_ts - start_ts FROM window_sessions"
        " ORDER BY start_ts"
    ).fetchall()
    conn.close()
    assert rows[0] == ("active", "ms-teams.exe", None, 60_000)  # time counted, no title
    assert grabber.grabs == []
    dump = _all_text(s.paths.db)
    assert "Maialen" not in dump and "haceees" not in dump
    assert "Maialen" not in caplog.text


def test_switching_to_screen_excluded_app_mid_grab_is_discarded(tmp_path):
    s = Settings(
        storage={"data_dir": tmp_path / "data"},
        exclusions={"screen_processes": ["ms-teams.exe"]},
    )
    s.paths.ensure()
    store = Store(s.paths.db)
    probe = FakeProbe()

    class SwitchingGrabber(FakeGrabber):
        def grab(self, monitor):
            img = super().grab(monitor)
            probe.fg = fg("ms-teams.exe", CHAT_TITLE, hwnd=3)
            return img

    grabber = SwitchingGrabber()
    collector = Collector(s, store, probe, lambda: grabber, clock=lambda: T0)
    probe.fg = fg("code.exe", "notes.md", hwnd=9)
    collector.sample_once(T0)
    assert collector.screenshot_once(T0) == 0
    assert not list((s.paths.root / "screenshots").rglob("*.jpg"))
    store.close()


def test_window_change_triggers_capture_after_settling(settings):
    settings.paths.ensure()
    store = Store(settings.paths.db)
    probe = FakeProbe()
    grabber = FakeGrabber()
    collector = Collector(settings, store, probe, lambda: grabber, clock=lambda: T0)
    probe.fg = fg("code.exe", "a.py", hwnd=1)
    collector.sample_once(T0)
    assert collector.screenshot_tick(T0) == 1  # first periodic capture
    probe.fg = fg("chrome.exe", "docs", hwnd=2)  # focus change
    grabber.image = noise_image(5)
    collector.sample_once(T0 + 4000)
    assert collector.screenshot_tick(T0 + 4500) == 0  # still settling (1.5 s)
    assert collector.screenshot_tick(T0 + 5600) == 1  # captured, before the 30 s period
    probe.window = (0, 0, 500, 400)  # resize
    grabber.image = noise_image(6)
    collector.sample_once(T0 + 6000)
    assert collector.screenshot_tick(T0 + 7600) == 0  # min gap of 3 s since the last one
    assert collector.screenshot_tick(T0 + 8700) == 1
    store.close()


def test_window_change_capture_can_be_disabled(settings):
    settings.screenshots.on_window_change = False
    settings.paths.ensure()
    store = Store(settings.paths.db)
    probe = FakeProbe()
    grabber = FakeGrabber()
    collector = Collector(settings, store, probe, lambda: grabber, clock=lambda: T0)
    probe.fg = fg("code.exe", "a.py", hwnd=1)
    collector.sample_once(T0)
    collector.screenshot_tick(T0)
    probe.fg = fg("chrome.exe", "docs", hwnd=2)
    collector.sample_once(T0 + 4000)
    assert collector.screenshot_tick(T0 + 6000) == 0
    store.close()


def test_paused_collector_does_not_probe_or_capture(settings):
    settings.paths.ensure()
    store = Store(settings.paths.db)
    probe = FakeProbe()
    grabber = FakeGrabber()
    collector = Collector(settings, store, probe, lambda: grabber, clock=lambda: T0)
    probe.fg = fg("code.exe", "notes.md")
    collector.set_paused(True)
    calls = probe.calls
    collector.sample_once(T0 + 2000)
    assert collector.screenshot_once(T0 + 2000) == 0
    assert probe.calls == calls and grabber.grabs == []
    store.close()
    assert "paused" in _all_text(settings.paths.db)


def test_monitors_all_skips_excluded_and_screen_excluded_non_foreground(tmp_path):
    from memorylog.collector.probe import Rect, VisibleWindow

    m1, m2 = Rect(0, 0, 1920, 1080), Rect(1920, 0, 1920, 1080)
    s = Settings(
        storage={"data_dir": tmp_path / "data"},
        screenshots={"monitors": "all"},
        exclusions={"processes": ["KeePassXC.exe"], "screen_processes": ["ms-teams.exe"]},
    )
    s.paths.ensure()
    store = Store(s.paths.db)

    class MultiProbe(FakeProbe):
        def __init__(self):
            super().__init__()
            self.windows = []

        def visible_windows(self):
            return list(self.windows)

    probe = MultiProbe()
    probe.fg = fg("code.exe", "notes.md", hwnd=9)
    probe.windows = [
        VisibleWindow(9, "code.exe", "notes.md", m1),
        VisibleWindow(10, "KeePassXC.exe", "Passwords", m2),
    ]
    grabber = FakeGrabber()
    collector = Collector(s, store, probe, lambda: grabber, clock=lambda: T0)
    collector.sample_once(T0)
    assert collector.screenshot_once(T0) == 1
    assert grabber.grabs == [1]

    # Same for screen_processes on monitor 2
    grabber.grabs.clear()
    grabber.image = noise_image(2)
    probe.windows = [
        VisibleWindow(9, "code.exe", "notes.md", m1),
        VisibleWindow(11, "ms-teams.exe", CHAT_TITLE, m2),
    ]
    assert collector.screenshot_once(T0 + 5000) == 1
    assert grabber.grabs == [1]
    store.close()


def test_monitors_all_fails_closed_when_window_list_fails(tmp_path):
    from memorylog.collector.probe import Rect

    m1 = Rect(0, 0, 1920, 1080)
    s = Settings(
        storage={"data_dir": tmp_path / "data"},
        screenshots={"monitors": "all"},
        exclusions={"processes": ["KeePassXC.exe"]},
    )
    s.paths.ensure()
    store = Store(s.paths.db)

    class BrokenProbe(FakeProbe):
        def visible_windows(self):
            raise OSError("EnumWindows failed")

    probe = BrokenProbe()
    probe.fg = fg("code.exe", "notes.md", hwnd=9)
    grabber = FakeGrabber()
    collector = Collector(s, store, probe, lambda: grabber, clock=lambda: T0)
    collector.sample_once(T0)
    assert collector._excluded_monitors([m1]) == {1}
    assert collector.screenshot_once(T0) == 0
    assert grabber.grabs == []
    store.close()


def test_monitors_all_discards_monitor_becoming_excluded_mid_grab(tmp_path):
    from memorylog.collector.probe import Rect, VisibleWindow

    m1, m2 = Rect(0, 0, 1920, 1080), Rect(1920, 0, 1920, 1080)
    s = Settings(
        storage={"data_dir": tmp_path / "data"},
        screenshots={"monitors": "all"},
        exclusions={"processes": ["KeePassXC.exe"]},
    )
    s.paths.ensure()
    store = Store(s.paths.db)

    class MultiProbe(FakeProbe):
        def __init__(self):
            super().__init__()
            self.windows = [
                VisibleWindow(9, "code.exe", "notes.md", m1),
                VisibleWindow(12, "notepad.exe", "todo.txt", m2),
            ]

        def visible_windows(self):
            return list(self.windows)

    probe = MultiProbe()

    class MidGrabPopup(FakeGrabber):
        def grab(self, monitor):
            img = super().grab(monitor)
            if monitor == 2:
                probe.windows.append(VisibleWindow(10, "KeePassXC.exe", "Vault", m2))
            return img

    grabber = MidGrabPopup()
    collector = Collector(s, store, probe, lambda: grabber, clock=lambda: T0)
    probe.fg = fg("code.exe", "notes.md", hwnd=9)
    collector.sample_once(T0)
    assert collector.screenshot_once(T0) == 1  # only monitor 1 saved, monitor 2 discarded
    shots = list((s.paths.root / "screenshots").rglob("*.jpg"))
    assert len(shots) == 1 and "_m1.jpg" in shots[0].name
    store.close()


def test_meeting_respects_exclusions_and_locked_state(tmp_path):
    from memorylog.audio.meeting import MeetingDetector
    from memorylog.config import AudioConfig

    s = Settings(
        storage={"data_dir": tmp_path / "data"},
        exclusions={"processes": ["zoom.exe"]},
    )
    s.paths.ensure()
    store = Store(s.paths.db)
    users = ["zoom.exe"]
    meetings = MeetingDetector(
        AudioConfig(meeting_grace_s=20),
        mic_users=lambda: list(users),
        window_titles=lambda _: [],
    )
    probe = FakeProbe()
    probe.fg = fg("code.exe", "a.py")
    badge_events: list[bool] = []
    collector = Collector(s, store, probe, FakeGrabber, clock=lambda: T0, meetings=meetings)
    collector.on_meeting_changed = badge_events.append

    # Excluded meeting app: never recorded, mic not allowed, badge stays off
    collector.sample_once(T0)
    assert not collector.audio_allowed("mic")
    assert badge_events == []
    conn = sqlite3.connect(store.db_path)
    assert conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0] == 0

    # Non-excluded meeting app: recorded, then closed immediately on screen lock
    users[:] = ["msteams_8wekyb3d8bbwe"]
    collector.sample_once(T0 + 4000)
    assert collector.audio_allowed("mic")
    assert badge_events == [True]
    probe.locked = True
    collector.sample_once(T0 + 8000)
    assert not collector.audio_allowed("mic")
    assert badge_events == [True, False]
    rows = conn.execute("SELECT start_ts, end_ts, app, closed FROM meetings").fetchall()
    assert len(rows) == 1 and rows[0][2:] == ("Teams", 1) and rows[0][1] == T0 + 8000

    # While still locked, no new meeting row is opened
    collector.sample_once(T0 + 12_000)
    assert conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0] == 1
    conn.close()
    store.close()


def test_uwp_teams_meeting_excluded_by_ms_teams_exe(tmp_path):
    from memorylog.audio.meeting import MeetingDetector
    from memorylog.config import AudioConfig

    s = Settings(
        storage={"data_dir": tmp_path / "data"},
        exclusions={"processes": ["ms-teams.exe"]},
    )
    s.paths.ensure()
    store = Store(s.paths.db)
    meetings = MeetingDetector(
        AudioConfig(meeting_grace_s=20),
        mic_users=lambda: ["msteams_8wekyb3d8bbwe"],
        window_titles=lambda _: [],
    )
    probe = FakeProbe()
    probe.fg = fg("code.exe", "a.py")
    badge_events: list[bool] = []
    collector = Collector(s, store, probe, FakeGrabber, clock=lambda: T0, meetings=meetings)
    collector.on_meeting_changed = badge_events.append

    collector.sample_once(T0)
    assert not collector.audio_allowed("mic")
    assert badge_events == []
    conn = sqlite3.connect(store.db_path)
    assert conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0] == 0
    conn.close()
    store.close()


def test_window_change_capture_retries_when_sampler_lags(settings):
    settings.paths.ensure()
    store = Store(settings.paths.db)
    probe = FakeProbe()
    grabber = FakeGrabber()
    collector = Collector(settings, store, probe, lambda: grabber, clock=lambda: T0)
    probe.fg = fg("code.exe", "a.py", hwnd=1)
    collector.sample_once(T0)
    assert collector.screenshot_tick(T0) == 1

    # Window changes and sampler schedules capture for T0 + 5500
    probe.fg = fg("chrome.exe", "tab1", hwnd=2)
    grabber.image = noise_image(5)
    collector.sample_once(T0 + 4000)

    # Just before screenshot_tick fires, foreground shifts to tab2 before next sample_once
    probe.fg = fg("chrome.exe", "tab2", hwnd=2)
    assert collector.screenshot_tick(T0 + 5600) == 0  # deferred, NOT lost!

    # Once sampler catches up, next tick captures promptly without waiting 30 s
    collector.sample_once(T0 + 6000)
    assert collector.screenshot_tick(T0 + 7600) == 1
    store.close()


def test_collector_stop_closes_session_and_meeting_before_audio_teardown(settings):
    from memorylog.audio.meeting import MeetingDetector
    from memorylog.config import AudioConfig

    settings.paths.ensure()
    store = Store(settings.paths.db)
    meetings = MeetingDetector(
        AudioConfig(), mic_users=lambda: ["msteams_8wekyb3d8bbwe"], window_titles=lambda _: []
    )
    probe = FakeProbe()
    probe.fg = fg("code.exe", "a.py")
    collector = Collector(
        settings, store, probe, FakeGrabber, clock=lambda: T0 + 5000, meetings=meetings
    )
    collector.sample_once(T0)

    seen_closed = {}

    class SpyAudio:
        def stop(self):
            conn = sqlite3.connect(store.db_path)
            seen_closed["sessions"] = conn.execute("SELECT closed FROM window_sessions").fetchall()
            seen_closed["meetings"] = conn.execute("SELECT closed FROM meetings").fetchall()
            conn.close()

    collector.audio = SpyAudio()
    collector.stop()
    assert seen_closed == {"sessions": [(1,)], "meetings": [(1,)]}
    store.close()


def test_maintenance_calls_optimize_and_exports_yesterday(tmp_path):
    from datetime import timedelta

    from memorylog.models import Activity
    from memorylog.timeutil import to_local

    s = Settings(storage={"data_dir": tmp_path / "data"})
    s.paths.ensure()
    store = Store(s.paths.db)
    optimized = []
    store.optimize = lambda: optimized.append(True)

    day_ms = 86_400_000
    yesterday_ts = T0 - day_ms + 3_600_000
    sid = store.open_session(yesterday_ts, Activity("active", "code.exe", None, "old.py"))
    store.close_session(sid, yesterday_ts + 60_000)

    collector = Collector(s, store, FakeProbe(), FakeGrabber, clock=lambda: T0)
    collector.maintenance_once(T0)
    assert optimized == [True]

    today = to_local(T0).date()
    yesterday = today - timedelta(days=1)
    assert (s.export_dir / f"{yesterday.isoformat()}.md").is_file()
    assert (s.export_dir / f"{today.isoformat()}.md").is_file()
    store.close()


def test_timed_pause_auto_resumes_and_manual_resume_cancels_timer(settings):
    import threading

    settings.paths.ensure()
    store = Store(settings.paths.db)
    probe = FakeProbe()
    probe.fg = fg("code.exe", "a.py")
    resumed = threading.Event()
    notes: list[str] = []
    collector = Collector(settings, store, probe, FakeGrabber, clock=lambda: T0)
    collector.on_notify = notes.append
    collector.on_pause_changed = lambda: None if collector.paused else resumed.set()

    collector.pause_for(0.08)
    assert collector.paused and collector.pause_until is not None
    assert resumed.wait(timeout=2.0)
    assert not collector.paused and collector.pause_until is None
    assert any("reanudada automáticamente" in n for n in notes)

    # Manual resume cancels any pending timer
    collector.pause_for(30.0)
    assert collector.paused and collector.pause_until is not None
    collector.set_paused(False)
    assert not collector.paused and collector.pause_until is None
    collector.stop()
    store.close()
