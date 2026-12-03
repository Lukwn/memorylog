"""Collector daemon: sampling, screenshots and maintenance threads plus the tray icon."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import threading
import time
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

from memorylog.collector import retention
from memorylog.collector.exclusions import ExclusionMatcher
from memorylog.collector.probe import Foreground, Rect, WindowProbe
from memorylog.collector.screenshots import (
    ScreenGrabber,
    ScreenshotWriter,
    capture_monitors,
    pick_monitor,
)
from memorylog.collector.sessionizer import Sessionizer, classify
from memorylog.config import Settings
from memorylog.db.queries import Reader
from memorylog.db.store import Store
from memorylog.export_md import export_day
from memorylog.logging_setup import describe_error
from memorylog.models import Activity
from memorylog.ocr.engine import OcrEngine
from memorylog.ocr.worker import OcrWorker
from memorylog.timeutil import day_bounds, now_ms, to_local

log = logging.getLogger(__name__)

_DAY_MS = 86_400_000
_MAINTENANCE_TICK_S = 60
_OCR_TICK_S = 5
_SCREENSHOT_TICK_S = 0.5
_SETTLE_MS = 1500  # wait after a window change before capturing it
_FIRST_MAINTENANCE_DELAY_MS = 15 * 60_000
_FIRST_SEMANTIC_DELAY_MS = 5 * 60_000
_SEMANTIC_BATCH = 400  # items embedded per background run
_THREAD_PRIORITY_BELOW_NORMAL = -1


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
        self._meeting_closed_at = 0
        self.settings = settings
        self.store = store
        self.probe = probe
        self.clock = clock
        self._ocr_factory = ocr_factory
        self.ocr = (
            OcrWorker(store, settings.paths.root, settings.ocr, ocr_factory)
            if ocr_factory is not None and settings.ocr.enabled
            else None
        )
        self.matcher = ExclusionMatcher(settings.exclusions)
        heartbeat_ms, max_gap_ms = self._session_timings(settings)
        self.sessionizer = Sessionizer(store, heartbeat_ms, max_gap_ms=max_gap_ms)
        self.stop_event = threading.Event()
        self.on_pause_changed: Callable[[], None] | None = None
        self.on_meeting_changed: Callable[[bool], None] | None = None
        self.on_notify: Callable[[str], None] | None = None
        self._build_audio: Callable[[Settings, Collector], object | None] | None = None
        self._build_ocr: Callable[[Settings], Callable[[], OcrEngine] | None] | None = None
        self._build_meetings: Callable[[Settings], object] | None = None
        self._grabber_factory = grabber_factory
        self._grabber: ScreenGrabber | None = None
        self._writer: ScreenshotWriter | None = None
        self._lock = threading.RLock()
        self._paused = paused
        self._pause_timer: threading.Timer | None = None
        self._pause_until: int | None = None
        self._meeting_active = False
        self._running = False
        self._threads: list[threading.Thread] = []
        self._ocr_thread: threading.Thread | None = None
        self._ocr_stop = threading.Event()
        self._last_retention = 0
        self._last_semantic = 0
        self._semantic_thread: threading.Thread | None = None
        self._last_export = 0
        self._last_export_day: date | None = None
        self._last_state: str | None = None
        self._window_key: tuple | None = None
        self._capture_due: int | None = None
        self._last_capture = 0
        self.audio = None  # AudioService, attached by run_daemon

    @staticmethod
    def _session_timings(settings: Settings) -> tuple[int, int]:
        heartbeat_ms = int(settings.collector.heartbeat_s * 1000)
        max_gap_ms = max(
            60_000,
            int(settings.collector.sample_interval_s * 1000 * 30),
            heartbeat_ms * 6,
        )
        return heartbeat_ms, max_gap_ms

    def apply_settings(
        self,
        new: Settings,
        *,
        restart_audio: bool = False,
        restart_ocr: bool = False,
    ) -> None:
        """Apply updated settings in place, restarting only the subsystems that need it."""
        with self._lock:
            old = self.settings
            self.settings = new
            self.matcher = ExclusionMatcher(new.exclusions)
            heartbeat_ms, max_gap_ms = self._session_timings(new)
            self.sessionizer.update_config(heartbeat_ms, max_gap_ms)
            if not new.screenshots.on_window_change:
                self._capture_due = None
                self._window_key = None
            if self._writer is not None:
                self._writer.update_config(new.screenshots)
            if restart_audio:
                self.mic_gated = (
                    new.audio.enabled and new.audio.capture_mic and new.audio.mic_mode == "meetings"
                )
                meeting_fields_changed = (
                    new.audio.meeting_apps != old.audio.meeting_apps
                    or new.audio.meeting_browsers != old.audio.meeting_browsers
                    or new.audio.meeting_title_patterns != old.audio.meeting_title_patterns
                    or new.audio.meeting_grace_s != old.audio.meeting_grace_s
                )
                if meeting_fields_changed and self._build_meetings is not None:
                    self.meetings = self._build_meetings(new)
            if self._meeting_id is not None and self.meetings is not None:
                self._record_meeting(self.clock())
            running = self._running
            old_audio = self.audio if restart_audio else None

        if restart_audio:
            if old_audio is not None:
                try:
                    old_audio.stop()
                except Exception as exc:
                    log.warning("audio service stop failed: %s", describe_error(exc))
            if self._build_audio is not None:
                new_audio = self._build_audio(new, self)
                self.audio = new_audio
                if running and new_audio is not None:
                    try:
                        new_audio.start()
                    except Exception as exc:
                        log.error("audio service failed to start: %s", describe_error(exc))
            elif not new.audio.enabled:
                self.audio = None

        if restart_ocr:
            self._stop_ocr_thread()
            if self._build_ocr is not None:
                ocr_factory = self._build_ocr(new)
            else:
                ocr_factory = self._ocr_factory if new.ocr.enabled else None
            new_ocr = (
                OcrWorker(self.store, new.paths.root, new.ocr, ocr_factory)
                if ocr_factory is not None and new.ocr.enabled
                else None
            )
            with self._lock:
                self.ocr = new_ocr
                if self._writer is not None:
                    self._writer.update_config(
                        new.screenshots,
                        ocr_pending=new_ocr is not None,
                        on_saved=new_ocr.submit if new_ocr is not None else None,
                        update_ocr=True,
                    )
            if running and new_ocr is not None:
                self._start_ocr_thread(initial_delay_s=0)

    # -- pause -------------------------------------------------------------

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def pause_until(self) -> int | None:
        return self._pause_until

    def _cancel_pause_timer(self) -> None:
        with self._lock:
            timer = self._pause_timer
            self._pause_timer = None
            self._pause_until = None
        if timer is not None:
            timer.cancel()

    def pause_for(self, seconds: float | None) -> None:
        """Pause capture indefinitely (None) or for `seconds`, then auto-resume."""
        self._cancel_pause_timer()
        if seconds is not None and seconds > 0:
            with self._lock:
                self._pause_until = self.clock() + int(seconds * 1000)
                timer = threading.Timer(seconds, self._auto_resume)
                timer.daemon = True
                self._pause_timer = timer
            timer.start()
        self.set_paused(True, _keep_timer=True)

    def _auto_resume(self) -> None:
        with self._lock:
            self._pause_timer = None
            self._pause_until = None
            if self.stop_event.is_set() or not self._paused:
                return
        self.set_paused(False)
        if self.on_notify:
            self.on_notify("Captura reanudada automáticamente.")

    def audio_allowed(self, kind: str = "system") -> bool:
        """Audio is captured while active or idle, never paused or locked; with
        meeting detection, the microphone only during non-excluded calls."""
        base = not self._paused and self._last_state != "locked"
        if kind == "mic" and self.mic_gated and self.meetings is not None:
            app = self.meetings.state.app
            if self.matcher.is_excluded_app(app):
                return False
            return base and self.meetings.state.active
        return base

    def set_paused(self, value: bool, *, _keep_timer: bool = False) -> None:
        if not _keep_timer:
            self._cancel_pause_timer()
        if value == self._paused:
            if _keep_timer and self.on_pause_changed:
                self.on_pause_changed()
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
            locked = self._last_state == "locked"
            # Under the lock: apply_settings may swap self.meetings and also calls
            # _record_meeting; racing it could open the same meeting twice.
            meetings = self.meetings
            if meetings is not None and not self._paused and not locked:
                meetings.update(now)
            self._record_meeting(now)

    def _set_meeting_active(self, active: bool) -> None:
        if active == self._meeting_active:
            return
        self._meeting_active = active
        if self.on_meeting_changed:
            self.on_meeting_changed(active)

    def _record_meeting(self, now: int) -> None:
        """Persist detected calls as meetings rows (start, last mic use, app name)."""
        if self.meetings is None:
            return
        from memorylog.audio.meeting import meeting_label

        state = self.meetings.state
        locked = self._last_state == "locked"
        excluded = self.matcher.is_excluded_app(state.app)
        active = state.active and not self._paused and not locked and not excluded
        last_seen = self.meetings.last_seen or now
        try:
            if active and self._meeting_id is None:
                start = min(now, max(self._meeting_closed_at, self.meetings.started_at or now))
                self._meeting_id = self.store.open_meeting(start, meeting_label(state.app))
                self._meeting_touch = now
            elif active and now - self._meeting_touch >= self.settings.collector.heartbeat_s * 1000:
                self.store.touch_meeting(self._meeting_id, last_seen)
                self._meeting_touch = now
            elif not active and self._meeting_id is not None:
                end = now if (self._paused or locked or excluded) else last_seen
                self.store.touch_meeting(self._meeting_id, end, closed=True)
                self._meeting_closed_at = end
                self._meeting_id = None
        except Exception as exc:
            log.warning("could not record a meeting: %s", describe_error(exc))
        self._set_meeting_active(active)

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
            due = self._capture_due
            due_event = due is not None and now >= due
            if not due_event and since_last < cfg.interval_s * 1000:
                return 0
            if since_last < cfg.min_gap_s * 1000:
                return 0  # an event capture waits for the minimum gap
        saved, deferred = self._screenshot_once_detail(now)
        if not deferred:
            with self._lock:
                # Preserve any newer window-change schedule created during capture.
                if self._capture_due == due:
                    self._capture_due = None
                self._last_capture = now
        return saved

    # -- screenshots -------------------------------------------------------

    def _excluded_monitors(self, rects: list[Rect]) -> set[int]:
        """Monitors currently displaying an excluded or screen-excluded window."""
        visible_fn = getattr(self.probe, "visible_windows", None)
        if visible_fn is None or not rects:
            return set()
        try:
            windows = visible_fn()
        except Exception as exc:
            # Fail closed: without the window list we cannot tell whether an excluded
            # window is on screen, so no monitor may be captured this time.
            log.warning("visible_windows failed: %s", describe_error(exc))
            return set(range(1, len(rects) + 1))
        blocked: set[int] = set()
        for w in windows:
            if self.matcher.is_excluded(w.process_name, w.title) or self.matcher.is_screen_excluded(
                w.process_name, w.title
            ):
                m = pick_monitor(rects, w.monitor)
                if m:
                    blocked.add(m)
        return blocked

    def screenshot_once(self, now: int | None = None) -> int:
        return self._screenshot_once_detail(now)[0]

    def _screenshot_once_detail(self, now: int | None = None) -> tuple[int, bool]:
        """Return (saved_count, deferred). `deferred` is True when the foreground
        changed relative to the last sample or mid-grab so a pending trigger should retry."""
        cfg = self.settings.screenshots
        if not cfg.enabled:
            return 0, False
        activity, fg, _ = self._classify_now()
        if activity is None or activity.state != "active" or fg is None:
            return 0, False
        if self.matcher.is_screen_excluded(fg.process_name, fg.title):
            return 0, False  # "no screen" app: time is tracked, nothing visual is stored
        with self._lock:
            if self.sessionizer.current != activity:
                return 0, True  # window changed after the last sample; wait for the sampler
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
        if not rects:
            return 0, False
        allowed_after: Callable[[], set[int]] | None = None
        if cfg.monitors == "all":
            excluded = self._excluded_monitors(rects)
            monitors = [m for m in range(1, len(rects) + 1) if m not in excluded]
            if not monitors:
                return 0, False
            allowed_after = lambda: set(monitors) - self._excluded_monitors(rects)  # noqa: E731
        else:
            mon = pick_monitor(rects, self.probe.monitor_rect(fg.hwnd))
            if not mon:
                return 0, False
            monitors = [mon]

        invalidated = False

        def still_valid() -> bool:
            nonlocal invalidated
            again, fg2, _ = self._classify_now()
            ok = (
                again == activity
                and fg2 is not None
                and fg2.hwnd == fg.hwnd
                and not self.matcher.is_screen_excluded(fg2.process_name, fg2.title)
            )
            if not ok:
                invalidated = True
            return ok

        ts = now if now is not None else self.clock()
        saved = capture_monitors(
            grabber, writer, monitors, ts, session_id, still_valid, allowed_after
        )
        return saved, invalidated

    def ocr_once(self) -> int:
        return self.ocr.run_once() if self.ocr is not None else 0

    # -- maintenance -------------------------------------------------------

    def maintenance_once(self, now: int | None = None) -> None:
        now = now if now is not None else self.clock()
        if now - self._last_retention >= _DAY_MS:
            # Set first: a failing step must not make this run again every minute.
            self._last_retention = now
            try:
                removed = retention.purge_screenshots(
                    self.store,
                    self.settings.paths.root,
                    self.settings.retention.screenshot_days,
                    now,
                )
                log.info("retention: %d screenshot files removed", removed)
            except Exception as exc:
                log.warning("screenshot retention failed: %s", describe_error(exc))
            if self.settings.audio.keep_raw_audio:
                try:
                    removed = retention.purge_day_dirs(
                        self.settings.paths.audio_archive,
                        self.settings.audio.raw_audio_days,
                        now,
                        (".wav",),
                    )
                    log.info("retention: %d raw audio files removed", removed)
                except Exception as exc:
                    log.warning("raw audio retention failed: %s", describe_error(exc))
            ocr_days = getattr(self.settings.retention, "ocr_text_days", 0)
            if ocr_days > 0:
                try:
                    pruned = retention.purge_ocr_text(self.store, ocr_days, now)
                    log.info("ocr retention: %d texts pruned", pruned)
                except Exception as exc:
                    log.warning("ocr retention failed: %s", describe_error(exc))
            try:
                clips_removed = retention.purge_voice_clips(
                    self.settings.paths.voice_clips,
                    self.settings.speakers.clip_cache_hours,
                    now,
                )
                if clips_removed:
                    log.info("retention: %d voice clips removed", clips_removed)
            except Exception as exc:
                log.warning("voice clip retention failed: %s", describe_error(exc))
            optimize = getattr(self.store, "optimize", None)
            if callable(optimize):
                try:
                    optimize()
                except Exception as exc:
                    log.warning("db optimize failed: %s", describe_error(exc))
        export = self.settings.export
        if export.enabled and now - self._last_export >= export.interval_min * 60_000:
            self.export_now(now)
        self.semantic_index_tick(now)

    # -- semantic index ----------------------------------------------------

    def semantic_index_tick(self, now: int | None = None) -> bool:
        """Start a background incremental semantic indexing run when due.

        Returns True if a run was started. Without this, semantic/hybrid search only
        saw what a manual `memorylog search index` (or the UI button) had embedded.
        """
        cfg = self.settings.semantic
        interval_min = int(getattr(cfg, "auto_index_min", 0) or 0)
        if not cfg.enabled or interval_min <= 0:
            return False
        now = now if now is not None else self.clock()
        if now - self._last_semantic < interval_min * 60_000:
            return False
        if self._semantic_thread is not None and self._semantic_thread.is_alive():
            return False
        self._last_semantic = now
        t = threading.Thread(target=self._semantic_index_run, name="semantic-index", daemon=True)
        self._semantic_thread = t
        t.start()
        return True

    def _semantic_index_run(self) -> None:
        from memorylog import search_semantic

        cfg = self.settings.semantic
        models_root = self.settings.paths.models
        if not search_semantic.is_semantic_model_present(models_root, cfg.model):
            return
        try:
            from memorylog.audio.power import get_power_status

            if not get_power_status().on_ac:
                log.debug("semantic index skipped: on battery")
                return
        except Exception:
            pass
        _lower_thread_priority()
        embedder = None
        try:
            embedder = search_semantic.OnnxTextEmbedder(
                search_semantic.semantic_model_dir(models_root, cfg.model),
                cfg.model,
                cpu_threads=1,
            )
            counts = search_semantic.index_semantic_db(
                self.store.db_path, embedder, max_items=_SEMANTIC_BATCH
            )
            if counts["total"]:
                log.info(
                    "semantic index: %d audio segments, %d meetings embedded",
                    counts["audio"],
                    counts["meeting"],
                )
        except Exception as exc:
            log.warning("semantic indexing failed: %s", describe_error(exc))
        finally:
            # Release the ONNX session (~100 MB) until the next run.
            del embedder

    def _yesterday_needs_export(self, yesterday: date) -> bool:
        """True if yesterday has recorded activity and its Markdown file is missing or stale."""
        start, end = day_bounds(yesterday)
        try:
            reader = Reader(self.store.db_path)
            try:
                has_data = bool(
                    reader.sessions_between(start, end) or reader.audio_between(start, end)
                )
            finally:
                reader.close()
        except Exception as exc:
            log.warning("yesterday export check failed: %s", describe_error(exc))
            return False
        if not has_data:
            return False
        dest = self.settings.export_dir / f"{yesterday.isoformat()}.md"
        if not dest.exists():
            return True
        try:
            return int(dest.stat().st_mtime * 1000) < end
        except OSError:
            return True

    def export_now(self, now: int | None = None) -> None:
        now = now if now is not None else self.clock()
        today = to_local(now).date()
        days = [today]
        if self._last_export_day is not None and self._last_export_day != today:
            days.insert(0, self._last_export_day)
        elif self._last_export_day is None:
            yesterday = today - timedelta(days=1)
            if self._yesterday_needs_export(yesterday):
                days.insert(0, yesterday)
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

    def _loop(
        self,
        fn: Callable[[], object],
        interval_s: float | Callable[[], float],
        initial_delay_s: float,
    ) -> None:
        if self.stop_event.wait(initial_delay_s):
            return
        while not self.stop_event.is_set():
            try:
                fn()
            except Exception as exc:
                log.error("%s failed: %s", getattr(fn, "__name__", "task"), describe_error(exc))
            wait_s = interval_s() if callable(interval_s) else interval_s
            self.stop_event.wait(wait_s)

    def _ocr_loop(self, ocr: OcrWorker, stop: threading.Event, initial_delay_s: float) -> None:
        try:
            # Wait briefly on startup unless a new screenshot arrives immediately.
            if initial_delay_s > 0:
                ocr.wait(initial_delay_s)
            while not self.stop_event.is_set() and not stop.is_set():
                try:
                    ocr.run_once()
                except Exception as exc:
                    log.error("ocr_once failed: %s", describe_error(exc))
                if self.stop_event.is_set() or stop.is_set():
                    break
                ocr.wait(_OCR_TICK_S)
        finally:
            ocr.close()

    def _start_ocr_thread(self, initial_delay_s: float = 0.0) -> None:
        if self.ocr is None:
            return
        self._ocr_stop = threading.Event()
        t = threading.Thread(
            target=self._ocr_loop,
            args=(self.ocr, self._ocr_stop, initial_delay_s),
            name="ocr",
            daemon=True,
        )
        t.start()
        self._ocr_thread = t

    def _stop_ocr_thread(self, timeout: float = 3.0) -> None:
        self._ocr_stop.set()
        if self.ocr is not None:
            self.ocr.wake()
        t = self._ocr_thread
        self._ocr_thread = None
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        if self.ocr is not None:
            self.ocr.close()

    def start(self) -> None:
        closed = self.store.close_dangling()
        if closed:
            log.info("closed %d sessions left open by a previous run", closed)
        # First daily maintenance (FTS optimize, OCR pruning) 15 min after start, not
        # 10 s: it holds the DB lock and would stall capture right after log-on.
        if self._last_retention == 0:
            self._last_retention = self.clock() - _DAY_MS + _FIRST_MAINTENANCE_DELAY_MS
        if self._last_semantic == 0:
            interval = int(getattr(self.settings.semantic, "auto_index_min", 0) or 0) * 60_000
            self._last_semantic = self.clock() - interval + _FIRST_SEMANTIC_DELAY_MS
        self._running = True
        specs: list[tuple[str, Callable[[], object], float | Callable[[], float], float]] = [
            ("sampler", self.sample_once, lambda: self.settings.collector.sample_interval_s, 0),
            ("screenshots", self.screenshot_tick, _SCREENSHOT_TICK_S, 5),
            ("maintenance", self.maintenance_once, _MAINTENANCE_TICK_S, 10),
        ]
        for name, fn, interval, delay in specs:
            t = threading.Thread(
                target=self._loop, args=(fn, interval, delay), name=name, daemon=True
            )
            t.start()
            self._threads.append(t)
        if self.ocr is not None:
            self._start_ocr_thread(initial_delay_s=15)
        if self.audio is not None:
            try:
                self.audio.start()
            except Exception as exc:
                log.error("audio service failed to start: %s", describe_error(exc))
        log.info("collector started")

    def stop(self) -> None:
        self._running = False
        self._cancel_pause_timer()
        self._ocr_stop.set()
        self.stop_event.set()
        if self.ocr is not None:
            self.ocr.wake()
        # Stop sampler and flush active session/meeting first so shutdown/logoff
        # leaves the DB clean even if slow audio teardown is cut short.
        for t in self._threads:
            if t.name == "sampler":
                t.join(timeout=1.0)
        # Every step is guarded: a failure (e.g. "database is locked") must not skip
        # stopping audio or the final export.
        with self._lock:
            self._guard("close session", lambda: self.sessionizer.close(self.clock()))
            if self._meeting_id is not None and self.meetings is not None:
                end = self.meetings.last_seen or self.clock()
                meeting_id = self._meeting_id
                self._meeting_id = None
                self._guard(
                    "close meeting",
                    lambda: self.store.touch_meeting(meeting_id, end, closed=True),
                )
        self._guard("meeting state", lambda: self._set_meeting_active(False))
        deadline = time.monotonic() + 3.0
        to_join = [t for t in self._threads if t.name != "sampler"]
        if self._ocr_thread is not None:
            to_join.append(self._ocr_thread)
            self._ocr_thread = None
        for t in to_join:
            if t.is_alive():
                t.join(timeout=max(0.1, deadline - time.monotonic()))
        if self.ocr is not None:
            self._guard("ocr close", self.ocr.close)
        if self.audio is not None:
            self._guard("audio stop", self.audio.stop)
        if self.settings.export.enabled:
            self._guard("final export", self.export_now)
        log.info("collector stopped")

    @staticmethod
    def _guard(what: str, fn: Callable[[], object]) -> None:
        try:
            fn()
        except Exception as exc:
            log.error("shutdown step failed (%s): %s", what, describe_error(exc))


def _lower_thread_priority() -> None:
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentThread.restype = wintypes.HANDLE
        kernel32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
        kernel32.SetThreadPriority.restype = wintypes.BOOL
        kernel32.SetThreadPriority(kernel32.GetCurrentThread(), _THREAD_PRIORITY_BELOW_NORMAL)
    except (AttributeError, OSError):
        pass


def _acquire_single_instance(data_root: Path) -> object | None:
    """One daemon per data directory (so test instances can run beside the real one)."""
    key = hashlib.sha1(str(data_root.resolve()).lower().encode()).hexdigest()[:12]
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.CreateMutexW(None, False, f"Local\\memorylog-daemon-{key}")
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        return None
    return handle


_START_FAILED_MSG = (
    "memorylog no ha podido arrancar la captura. Los detalles están en logs/daemon.log "
    "(ejecuta `memorylog doctor` para un diagnóstico)."
)


def _message_box(text: str) -> None:
    ctypes.windll.user32.MessageBoxW(None, text, "memorylog", 0x40)


def run_daemon(settings: Settings, config_path: Path) -> int:
    from memorylog.collector import autostart
    from memorylog.collector.app import DaemonApp, build_collector_factory
    from memorylog.collector.hotkey import HotkeyListener
    from memorylog.collector.probe import enable_dpi_awareness
    from memorylog.collector.resources import ResourceSampler
    from memorylog.collector.tray import Tray
    from memorylog.logging_setup import install_excepthooks, setup_logging
    from memorylog.ui.launcher import UiSupervisor, open_ui

    paths = settings.paths
    paths.ensure()
    setup_logging(paths.logs, "daemon.log")
    install_excepthooks()
    mutex = _acquire_single_instance(paths.root)
    if mutex is None:
        # Launched again (e.g. from the Start menu) while running: behave like an
        # app that is already open and show its window, i.e. the web UI.
        log.info("daemon already running: opening the UI instead")
        try:
            open_ui(settings, config_path)
        except Exception as exc:
            log.warning("could not open the UI: %s", describe_error(exc))
            _message_box("memorylog ya se está ejecutando.")
        return 0
    enable_dpi_awareness()

    def _toggle_autostart() -> bool:
        if autostart.is_enabled():
            autostart.disable()
            return False
        autostart.enable()
        return True

    app: DaemonApp | None = None
    tray = Tray(
        is_paused=lambda: app is not None and app.is_paused(),
        toggle_pause=lambda: app.toggle_pause(),
        pause_for=lambda secs: app.pause_for(secs),
        resume=lambda: app.resume(),
        export_now=lambda: app.export_now(),
        open_ui=lambda: open_ui(app.settings, config_path, notify=tray.notify),
        data_dir=str(paths.root),
        config_path=str(config_path),
        on_quit=lambda: None,
        is_autostart=autostart.is_enabled,
        toggle_autostart=_toggle_autostart,
    )
    try:
        app = DaemonApp(
            settings,
            config_path,
            tray,
            build_collector_factory(config_path, tray),
            hotkey_factory=HotkeyListener,
            resource_sampler=ResourceSampler(),
            ui_supervisor=UiSupervisor(config_path),
        )
    except Exception as exc:
        # E.g. the DB cannot be opened or migrated. Under pythonw nobody sees stderr.
        log.critical("daemon failed to initialise: %s", describe_error(exc))
        _message_box(_START_FAILED_MSG)
        return 1

    def _start() -> None:
        # Runs on pystray's setup thread: an exception here would otherwise leave a
        # tray icon that looks alive while nothing is captured.
        try:
            app.start()
        except Exception as exc:
            log.critical("daemon failed to start: %s", describe_error(exc))
            _message_box(_START_FAILED_MSG)
            tray.stop()

    shutdown_done = threading.Event()
    console_handler = _install_console_handler(tray.stop, shutdown_done)
    _install_session_end_hook(tray, app.stop)
    try:
        tray.run(_start)
    finally:
        app.stop()
        shutdown_done.set()
        ctypes.windll.kernel32.SetConsoleCtrlHandler(console_handler, False)
    return 0


_WM_QUERYENDSESSION, _WM_ENDSESSION = 0x0011, 0x0016


def _install_session_end_hook(tray, shutdown: Callable[[], None]) -> bool:
    """Shut down cleanly on log-off / shutdown / restart.

    Autostart runs under pythonw (no console), so the console control handler never
    fires there. Windows sends WM_QUERYENDSESSION / WM_ENDSESSION to top-level
    windows; pystray's hidden tray window is one, but its dispatcher answers unknown
    messages with 0 (which for WM_QUERYENDSESSION means "block the shutdown").
    The process may be terminated as soon as WM_ENDSESSION returns, so the cleanup
    runs synchronously inside the handler.
    """
    icon = getattr(tray, "icon", None)
    handlers = getattr(icon, "_message_handlers", None)
    if not isinstance(handlers, dict):
        log.info("session end hook unavailable (tray backend without message handlers)")
        return False

    def _query(_wparam, _lparam) -> int:
        return 1  # never block log-off

    def _end(wparam, _lparam) -> int:
        if wparam:
            log.info("session ending: shutting down")
            try:
                shutdown()
            except Exception as exc:
                log.error("shutdown on session end failed: %s", describe_error(exc))
            try:
                tray.stop()
            except Exception:
                pass
        return 0

    handlers[_WM_QUERYENDSESSION] = _query
    handlers[_WM_ENDSESSION] = _end
    return True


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
