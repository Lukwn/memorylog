"""Meeting detection, to open the microphone only during calls.

Signal: Windows records which apps are using the microphone right now (the same
record behind the taskbar's "microphone in use" icon). Teams, Zoom & co. hold
the microphone for the whole call, even when muted. A browser using the
microphone counts only if one of its windows has a meeting-like title (Google
Meet, Zoom, Teams web...).
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from memorylog.config import AudioConfig
from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

_CONSENT_KEY = (
    r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
)


def _own_executables() -> set[str]:
    """This process's interpreter (and its pythonw twin): our own mic use is not a meeting."""
    names = set()
    for exe in {sys.executable, getattr(sys, "_base_executable", sys.executable)}:
        p = Path(exe)
        names.add(str(p).lower())
        names.add(str(p.with_name("pythonw.exe")).lower())
        names.add(str(p.with_name("python.exe")).lower())
    return names


def mic_users_from_registry() -> list[str]:
    """Apps using the microphone now: package family names and exe names, lowercase."""
    import winreg

    users: list[str] = []
    own = _own_executables()

    def in_use(key) -> bool:
        try:
            stop, _ = winreg.QueryValueEx(key, "LastUsedTimeStop")
        except OSError:
            return False
        return stop == 0

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _CONSENT_KEY) as root:
        for i in range(winreg.QueryInfoKey(root)[0]):
            name = winreg.EnumKey(root, i)
            with winreg.OpenKey(root, name) as sub:
                if name == "NonPackaged":
                    for j in range(winreg.QueryInfoKey(sub)[0]):
                        app = winreg.EnumKey(sub, j)
                        path = app.replace("#", "\\").lower()
                        if path in own:
                            continue
                        with winreg.OpenKey(sub, app) as k:
                            if in_use(k):
                                users.append(Path(path).name)
                elif in_use(sub):
                    users.append(name.lower())
    return users


def browser_window_titles(browsers: Iterable[str]) -> list[str]:
    """Visible top-level window titles of the given browser processes (in memory only)."""
    import psutil
    import win32gui
    import win32process

    wanted = {b.lower() for b in browsers}
    titles: list[str] = []
    names: dict[int, str] = {}

    def callback(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd)
        if not title:
            return True
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        if pid not in names:
            try:
                names[pid] = psutil.Process(pid).name().lower()
            except (psutil.Error, OSError):
                names[pid] = ""
        if names[pid] in wanted:
            titles.append(title)
        return True

    win32gui.EnumWindows(callback, None)
    return titles


_KNOWN_APPS = {
    "teams": "Teams",
    "zoom": "Zoom",
    "webex": "Webex",
    "skype": "Skype",
    "slack": "Slack",
}


def meeting_label(app: str | None) -> str:
    """'msteams_8wekyb3d8bbwe' -> 'Teams', 'chrome.exe' -> 'chrome'."""
    if not app:
        return "reunión"
    low = app.lower()
    for key, label in _KNOWN_APPS.items():
        if key in low:
            return label
    return low.removesuffix(".exe")


@dataclass(frozen=True)
class MeetingState:
    active: bool
    app: str | None  # e.g. "msteams_8wekyb3d8bbwe", "chrome.exe"


class MeetingDetector:
    """Polled by the sampler (every ~2 s); keeps the result for `meeting_grace_s` after
    the call ends so the last words are not cut off."""

    def __init__(
        self,
        cfg: AudioConfig,
        mic_users: Callable[[], list[str]] = mic_users_from_registry,
        window_titles: Callable[[Iterable[str]], list[str]] = browser_window_titles,
    ) -> None:
        self._apps = [a.lower() for a in cfg.meeting_apps]
        self._browsers = [b.lower() for b in cfg.meeting_browsers]
        self._patterns = [re.compile(p) for p in cfg.meeting_title_patterns]
        self._grace_ms = int(cfg.meeting_grace_s * 1000)
        self._mic_users = mic_users
        self._window_titles = window_titles
        self._last_seen = None
        self._app: str | None = None
        self.state = MeetingState(False, None)
        self.started_at: int | None = None  # first detection of the current meeting

    @property
    def last_seen(self) -> int | None:
        """Last time a meeting app held the microphone (the meeting's real end)."""
        return self._last_seen

    def detect(self) -> str | None:
        """The app holding a meeting right now, or None."""
        users = self._mic_users()
        for user in users:
            if any(app in user for app in self._apps):
                return user
        browsers = [u for u in users if u in self._browsers]
        if browsers:
            titles = self._window_titles(browsers)
            if any(p.search(t) for p in self._patterns for t in titles):
                return browsers[0]
        return None

    def update(self, now: int) -> MeetingState:
        try:
            app = self.detect()
        except Exception as exc:
            log.warning("meeting detection failed: %s", describe_error(exc))
            app = None
        if app is not None:
            self._last_seen = now
            self._app = app
        active = self._last_seen is not None and now - self._last_seen <= self._grace_ms
        if active != self.state.active:
            if active:
                self.started_at = now
                log.info("meeting detected (%s)", self._app)
            else:
                log.info("meeting ended")
        self.state = MeetingState(active, self._app if active else None)
        return self.state
