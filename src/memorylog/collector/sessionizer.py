"""Turns periodic samples into contiguous window sessions."""

from __future__ import annotations

from typing import Protocol

from memorylog.collector.exclusions import ExclusionMatcher
from memorylog.collector.probe import Foreground
from memorylog.models import Activity


class SessionStore(Protocol):
    def open_session(self, start_ts: int, activity: Activity) -> int: ...
    def touch_session(self, session_id: int, end_ts: int) -> None: ...
    def close_session(self, session_id: int, end_ts: int) -> None: ...


def classify(
    *,
    paused: bool,
    locked: bool,
    idle_s: float,
    idle_threshold_s: float,
    fg: Foreground | None,
    matcher: ExclusionMatcher,
) -> Activity | None:
    """Decide the activity for one sample. None means 'unknown, keep current'."""
    if paused:
        return Activity.blank("paused")
    if locked:
        return Activity.blank("locked")
    if idle_s >= idle_threshold_s:
        return Activity.blank("idle")
    if fg is None:
        return None
    if matcher.is_excluded(fg.process_name, fg.title):
        return Activity.blank("excluded")
    if matcher.is_screen_excluded(fg.process_name, fg.title):
        return Activity("active", fg.process_name, fg.exe_path, None)  # time only, no title
    return Activity("active", fg.process_name, fg.exe_path, fg.title)


class Sessionizer:
    """Opens a session on every change of state, process or title; closes the previous one.

    While a session stays unchanged its end is persisted every `heartbeat_ms`,
    so a crash loses at most one heartbeat.
    """

    def __init__(self, store: SessionStore, heartbeat_ms: int) -> None:
        self._store = store
        self._heartbeat_ms = heartbeat_ms
        self.current: Activity | None = None
        self.current_id: int | None = None
        self._start = 0
        self._last_flush = 0

    def observe(self, activity: Activity | None, now: int, idle_since: int | None = None) -> None:
        if activity is None or activity == self.current:
            if self.current_id is not None and now - self._last_flush >= self._heartbeat_ms:
                self._store.touch_session(self.current_id, now)
                self._last_flush = now
            return

        boundary = now
        entering_idle = (
            activity.state == "idle" and self.current is not None and self.current.state != "idle"
        )
        if entering_idle and idle_since is not None:
            # The previous activity really ended at the last input, not when the
            # idle threshold was crossed.
            boundary = max(self._start, min(now, idle_since))

        if self.current_id is not None:
            self._store.close_session(self.current_id, boundary)
        self.current_id = self._store.open_session(boundary, activity)
        self.current = activity
        self._start = boundary
        self._last_flush = boundary

    def close(self, now: int) -> None:
        if self.current_id is not None:
            self._store.close_session(self.current_id, now)
        self.current = None
        self.current_id = None
