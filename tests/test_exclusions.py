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
