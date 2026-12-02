"""Collector daemon: sampling, screenshots and maintenance threads plus the tray icon."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import threading
from collections.abc import Callable
from datetime import date
from pathlib import Path

from memorylog.collector import retention
from memorylog.collector.exclusions import ExclusionMatcher
from memorylog.collector.probe import Foreground, WindowProbe
from memorylog.collector.screenshots import (
    ScreenGrabber,
    ScreenshotWriter,
    capture_monitors,
    pick_monitor,
)
from memorylog.collector.sessionizer import Sessionizer, classify
from memorylog.config import Settings
from memorylog.db.store import Store
from memorylog.export_md import export_day
from memorylog.logging_setup import describe_error
from memorylog.models import Activity
from memorylog.ocr.engine import OcrEngine
from memorylog.ocr.worker import OcrWorker
from memorylog.timeutil import now_ms, to_local

log = logging.getLogger(__name__)

_DAY_MS = 86_400_000
_MAINTENANCE_TICK_S = 60
_OCR_TICK_S = 5
_SCREENSHOT_TICK_S = 0.5
_SETTLE_MS = 1500  # wait after a window change before capturing it


class Collector:
    """Capture logic, independent of tray and hotkey so it can be tested with fakes."""

    def __init__(
        self,
        settings: Settings,
        store: Store,
        probe: WindowProbe,
        grabber_factory: Callable[[], ScreenGrabber],
        clock: Callable[[], int] = now_ms,
        ocr_factory: Callable[[], OcrEngine] | None = None,
        paused: bool = False,
        meetings=None,  # MeetingDetector: records calls; may also gate the microphone
        mic_gated: bool | None = None,  # mic only during calls (default: if meetings given)
    ) -> None:
        self.meetings = meetings
        self.mic_gated = (meetings is not None) if mic_gated is None else mic_gated
        self._meeting_id: int | None = None
        self._meeting_touch = 0
        self.settings = settings
        self.store = store
        self.probe = probe
        self.clock = clock
        self.ocr = (
            OcrWorker(store, settings.paths.root, settings.ocr, ocr_factory)
            if ocr_factory is not None and settings.ocr.enabled
            else None
        )
        self.matcher = ExclusionMatcher(settings.exclusions)
        self.sessionizer = Sessionizer(store, int(settings.collector.heartbeat_s * 1000))
        self.stop_event = threading.Event()
        self.on_pause_changed: Callable[[], None] | None = None
        self._grabber_factory = grabber_factory
        self._grabber: ScreenGrabber | None = None
        self._writer: ScreenshotWriter | None = None
        self._lock = threading.RLock()
        self._paused = paused
        self._threads: list[threading.Thread] = []
        self._last_retention = 0
        self._last_export = 0
        self._last_export_day: date | None = None
        self._last_state: str | None = None
        self._window_key: tuple | None = None
        self._capture_due: int | None = None
        self._last_capture = 0
        self.audio = None  # AudioService, attached by run_daemon

    # -- pause -------------------------------------------------------------

    @property
    def paused(self) -> bool:
        return self._paused

    def audio_allowed(self, kind: str = "system") -> bool:
        """Audio is captured while active or idle, never paused or locked; with
        meeting detection, the microphone only during calls."""
        base = not self._paused and self._last_state != "locked"
        if kind == "mic" and self.mic_gated and self.meetings is not None:
            return base and self.meetings.state.active
        return base

    def set_paused(self, value: bool) -> None:
        if value == self._paused:
            return
        self._paused = value
        log.info("capture %s", "paused" if value else "resumed")
        self.sample_once()
        if self.on_pause_changed:
            self.on_pause_changed()

    def toggle_pause(self) -> None:
        self.set_paused(not self._paused)

    # -- sampling ----------------------------------------------------------

    def _classify_now(self) -> tuple[Activity | None, Foreground | None, float]:
        fg: Foreground | None = None
        locked = False
        idle = 0.0
        if not self._paused:
            try:
                locked = self.probe.is_locked()
                idle = self.probe.idle_seconds()
                fg = self.probe.foreground()
            except Exception as exc:
                log.warning("probe failed: %s", describe_error(exc))
                return None, None, 0.0
        activity = classify(
            paused=self._paused,
            locked=locked,
            idle_s=idle,
            idle_threshold_s=self.settings.collector.idle_threshold_s,
            fg=fg,
            matcher=self.matcher,
        )
        return activity, fg, idle

    def sample_once(self, now: int | None = None) -> None:
        activity, fg, idle = self._classify_now()
        with self._lock:
            now = now if now is not None else self.clock()
            idle_since = now - int(idle * 1000) if activity and activity.state == "idle" else None
            self.sessionizer.observe(activity, now, idle_since)
            if activity is not None and activity.state != self._last_state:
                log.debug("state -> %s", activity.state)
                self._last_state = activity.state
            self._note_window_change(activity, fg, now)
        if self.meetings is not None and not self._paused:
            self.meetings.update(now)
        self._record_meeting(now)

    def _record_meeting(self, now: int) -> None:
        """Persist detected calls as meetings rows (start, last mic use, app name)."""
        if self.meetings is None:
            return
        from memorylog.audio.meeting import meeting_label

        state = self.meetings.state
        active = state.active and not self._paused
        last_seen = self.meetings.last_seen or now
        try:
            if active and self._meeting_id is None:
                start = self.meetings.started_at or now
                self._meeting_id = self.store.open_meeting(start, meeting_label(state.app))
                self._meeting_touch = now
            elif active and now - self._meeting_touch >= self.settings.collector.heartbeat_s * 1000:
                self.store.touch_meeting(self._meeting_id, last_seen)
                self._meeting_touch = now
            elif not active and self._meeting_id is not None:
                end = now if self._paused else last_seen
                self.store.touch_meeting(self._meeting_id, end, closed=True)
                self._meeting_id = None
        except Exception as exc:
            log.warning("could not record a meeting: %s", describe_error(exc))

    def _note_window_change(self, activity: Activity | None, fg: Foreground | None, now: int):
        """Schedule an extra screenshot when the active window changes, moves or resizes.

        It is taken SETTLE_MS later, so the window has finished drawing; a window
        being dragged keeps pushing the moment back until it stops.
        """
        if not self.settings.screenshots.on_window_change:
            return
        if activity is None or activity.state != "active" or fg is None:
            self._window_key = None
            return
        try:
            rect = self.probe.window_rect(fg.hwnd)
        except Exception:
            rect = None
        key = (self.sessionizer.current_id, fg.hwnd, rect)
        if key != self._window_key:
            if self._window_key is not None:
                self._capture_due = now + _SETTLE_MS
            self._window_key = key

    def screenshot_tick(self, now: int | None = None) -> int:
        """Called every half second: periodic screenshots plus window-change ones."""
        cfg = self.settings.screenshots
        if not cfg.enabled:
            return 0
        now = now if now is not None else self.clock()
        with self._lock:
            since_last = now - self._last_capture
            due_event = self._capture_due is not None and now >= self._capture_due
            if not due_event and since_last < cfg.interval_s * 1000:
                return 0
            if since_last < cfg.min_gap_s * 1000:
                return 0  # an event capture waits for the minimum gap
            self._capture_due = None
            self._last_capture = now
        return self.screenshot_once(now)

    # -- screenshots -------------------------------------------------------

    def screenshot_once(self, now: int | None = None) -> int:
        cfg = self.settings.screenshots
        if not cfg.enabled:
            return 0
        activity, fg, _ = self._classify_now()
        if activity is None or activity.state != "active" or fg is None:
            return 0
        if self.matcher.is_screen_excluded(fg.process_name, fg.title):
            return 0  # "no screen" app: time is tracked, nothing visual is stored
        with self._lock:
            if self.sessionizer.current != activity:
                return 0  # window changed after the last sample; wait for the sampler
            session_id = self.sessionizer.current_id
        if self._grabber is None:
            self._grabber = self._grabber_factory()
            self._writer = ScreenshotWriter(
                self.store,
                self.settings.paths.root,
                cfg,
                ocr_pending=self.ocr is not None,
                on_saved=self.ocr.submit if self.ocr is not None else None,
            )
        grabber, writer = self._grabber, self._writer
        rects = grabber.monitors()
        if cfg.monitors == "all":
            monitors = list(range(1, len(rects) + 1))
        else:
            monitors = [pick_monitor(rects, self.probe.monitor_rect(fg.hwnd))]

        def still_valid() -> bool:
            again, fg2, _ = self._classify_now()
            return (
                again == activity
                and fg2 is not None
                and fg2.hwnd == fg.hwnd
                and not self.matcher.is_screen_excluded(fg2.process_name, fg2.title)
            )

        ts = now if now is not None else self.clock()
        return capture_monitors(grabber, writer, monitors, ts, session_id, still_valid)

    def ocr_once(self) -> int:
        return self.ocr.run_once() if self.ocr is not None else 0

    # -- maintenance -------------------------------------------------------

    def maintenance_once(self, now: int | None = None) -> None:
        now = now if now is not None else self.clock()
        if now - self._last_retention >= _DAY_MS:
            removed = retention.purge_screenshots(
                self.store, self.settings.paths.root, self.settings.retention.screenshot_days, now
            )
            log.info("retention: %d screenshot files removed", removed)
            if self.settings.audio.keep_raw_audio:
                removed = retention.purge_day_dirs(
                    self.settings.paths.audio_archive,
                    self.settings.audio.raw_audio_days,
                    now,
                    (".wav",),
                )
                log.info("retention: %d raw audio files removed", removed)
            self._last_retention = now
        export = self.settings.export
        if export.enabled and now - self._last_export >= export.interval_min * 60_000:
            self.export_now(now)

    def export_now(self, now: int | None = None) -> None:
        now = now if now is not None else self.clock()
        today = to_local(now).date()
        days = [today]
        if self._last_export_day is not None and self._last_export_day != today:
            days.insert(0, self._last_export_day)
        for day in days:
            try:
                export_day(
                    self.store.db_path, self.settings.export_dir, day, self.settings.timeline
                )
            except Exception as exc:
                log.warning("markdown export failed: %s", describe_error(exc))
        self._last_export = now
        self._last_export_day = today

    # -- lifecycle ---------------------------------------------------------

    def _loop(self, fn: Callable[[], object], interval_s: float, initial_delay_s: float) -> None:
        if self.stop_event.wait(initial_delay_s):
            return
        while not self.stop_event.is_set():
            try:
                fn()
            except Exception as exc:
                log.error("%s failed: %s", getattr(fn, "__name__", "task"), describe_error(exc))
            self.stop_event.wait(interval_s)

    def start(self) -> None:
        closed = self.store.close_dangling()
        if closed:
            log.info("closed %d sessions left open by a previous run", closed)
        c = self.settings
        specs = [
            ("sampler", self.sample_once, c.collector.sample_interval_s, 0),
            ("screenshots", self.screenshot_tick, _SCREENSHOT_TICK_S, 5),
            ("maintenance", self.maintenance_once, _MAINTENANCE_TICK_S, 10),
        ]
        if self.ocr is not None:
            specs.append(("ocr", self.ocr_once, _OCR_TICK_S, 15))
        for name, fn, interval, delay in specs:
            t = threading.Thread(
                target=self._loop, args=(fn, interval, delay), name=name, daemon=True
            )
            t.start()
            self._threads.append(t)
        if self.audio is not None:
            try:
                self.audio.start()
            except Exception as exc:
                log.error("audio service failed to start: %s", describe_error(exc))
        log.info("collector started")

    def stop(self) -> None:
        self.stop_event.set()
        for t in self._threads:
            t.join(timeout=5)
        if self.audio is not None:
            self.audio.stop()
        with self._lock:
            self.sessionizer.close(self.clock())
            if self._meeting_id is not None and self.meetings is not None:
                end = self.meetings.last_seen or self.clock()
                self.store.touch_meeting(self._meeting_id, end, closed=True)
                self._meeting_id = None
        if self.settings.export.enabled:
            self.export_now()
        log.info("collector stopped")


def _acquire_single_instance(data_root: Path) -> object | None:
    """One daemon per data directory (so test instances can run beside the real one)."""
    key = hashlib.sha1(str(data_root.resolve()).lower().encode()).hexdigest()[:12]
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.CreateMutexW(None, False, f"Local\\memorylog-daemon-{key}")
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        return None
    return handle


def _message_box(text: str) -> None:
    ctypes.windll.user32.MessageBoxW(None, text, "memorylog", 0x40)


def run_daemon(settings: Settings, config_path: Path) -> int:
    from memorylog.collector.app import DaemonApp, build_collector_factory
    from memorylog.collector.hotkey import HotkeyListener
    from memorylog.collector.probe import enable_dpi_awareness
    from memorylog.collector.tray import Tray
    from memorylog.logging_setup import setup_logging
    from memorylog.ui.launcher import open_ui

    paths = settings.paths
    paths.ensure()
    setup_logging(paths.logs, "daemon.log")
    mutex = _acquire_single_instance(paths.root)
    if mutex is None:
        # Launched again (e.g. from the Start menu) while running: behave like an
        # app that is already open and show its window, i.e. the web UI.
        log.info("daemon already running: opening the UI instead")
        try:
            from memorylog.ui.launcher import open_ui

            open_ui(settings, config_path)
        except Exception as exc:
            log.warning("could not open the UI: %s", describe_error(exc))
            _message_box("memorylog ya se está ejecutando.")
        return 0
    enable_dpi_awareness()

    app: DaemonApp | None = None
    tray = Tray(
        is_paused=lambda: app is not None and app.is_paused(),
        toggle_pause=lambda: app.toggle_pause(),
        export_now=lambda: app.export_now(),
        open_ui=lambda: open_ui(app.settings, config_path, notify=tray.notify),
        data_dir=str(paths.root),
        config_path=str(config_path),
        on_quit=lambda: None,
    )
    app = DaemonApp(
        settings,
        config_path,
        tray,
        build_collector_factory(config_path, tray),
        hotkey_factory=HotkeyListener,
    )

    shutdown_done = threading.Event()
    console_handler = _install_console_handler(tray.stop, shutdown_done)
    try:
        tray.run(app.start)
    finally:
        app.stop()
        shutdown_done.set()
        ctypes.windll.kernel32.SetConsoleCtrlHandler(console_handler, False)
    return 0


_CTRL_C_EVENT, _CTRL_BREAK_EVENT, _CTRL_CLOSE_EVENT = 0, 1, 2
_CTRL_LOGOFF_EVENT, _CTRL_SHUTDOWN_EVENT = 5, 6


def _install_console_handler(request_stop: Callable[[], None], done: threading.Event) -> object:
    """Make Ctrl+C (and closing the console) shut the daemon down cleanly.

    The main thread sits in the tray's Win32 message loop, where Python's own
    SIGINT handling never runs, so a console control handler is used instead.
    Windows calls it on its own thread; the returned object must be kept alive.
    """
    routine = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)

    def handler(event: int) -> int:
        if event not in (
            _CTRL_C_EVENT,
            _CTRL_BREAK_EVENT,
            _CTRL_CLOSE_EVENT,
            _CTRL_LOGOFF_EVENT,
            _CTRL_SHUTDOWN_EVENT,
        ):
            return 0
        log.info("console control event %d: shutting down", event)
        request_stop()
        if event not in (_CTRL_C_EVENT, _CTRL_BREAK_EVENT):
            # The process is killed as soon as this returns: wait for the cleanup.
            done.wait(4)
        return 1

    callback = routine(handler)
    ctypes.windll.kernel32.SetConsoleCtrlHandler(callback, True)
    return callback
