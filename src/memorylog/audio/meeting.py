"""Meeting detection, to open the microphone only during calls.

Signal: Windows records which apps are using the microphone right now (the same
record behind the taskbar's "microphone in use" icon). Teams, Zoom & co. hold
the microphone for the whole call, even when muted. A browser using the
microphone counts only if one of its windows has a meeting-like title (Google
Meet, Zoom, Teams web...).
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from memorylog.config import AudioConfig
from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

_CONSENT_KEY = (
    r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
)
_E_CAPTURE, _DEVICE_STATE_ACTIVE, _SESSION_STATE_ACTIVE = 1, 1, 1
_wasapi_local = threading.local()


def _own_executables() -> set[str]:
    """This interpreter and its twins: our own mic use is never a meeting."""
    names = set()
    for exe in {sys.executable, getattr(sys, "_base_executable", sys.executable)}:
        p = Path(exe)
        names.add(str(p).lower())
        names.add(str(p.with_name("pythonw.exe")).lower())
        names.add(str(p.with_name("python.exe")).lower())
        names.add(str(p.with_name("memorylog.exe")).lower())
    return names


def _live_processes() -> tuple[set[str], set[str]] | None:
    """Lowercase (process names, exe paths) of currently running processes, or None on error."""
    try:
        import psutil

        names: set[str] = set()
        exes: set[str] = set()
        for proc in psutil.process_iter(["name", "exe"]):
            try:
                info = proc.info
            except (psutil.Error, OSError):
                continue
            name = info.get("name")
            if name:
                names.add(name.lower())
            exe = info.get("exe")
            if exe:
                exes.add(exe.lower())
        return names, exes
    except Exception:
        return None


def _norm_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def filter_alive_users(
    users: Iterable[str], live_names: set[str], live_exes: set[str]
) -> list[str]:
    """Drop stale ConsentStore entries whose process is no longer running (e.g. after a crash)."""
    norm_names = {_norm_token(n.removesuffix(".exe")) for n in live_names}
    alive: list[str] = []
    for user in users:
        low = user.lower()
        if low.endswith(".exe"):
            if low in live_names:
                alive.append(low)
            continue
        # Packaged (UWP/MSIX) family name, e.g. "msteams_8wekyb3d8bbwe" -> "ms-teams.exe".
        pkg = low.split("_", 1)[0]
        if any(pkg in exe or low in exe for exe in live_exes):
            alive.append(low)
            continue
        tokens = [
            _norm_token(part)
            for part in pkg.split(".")
            if part not in ("microsoft", "windows") and len(_norm_token(part)) >= 4
        ] or [_norm_token(pkg)]
        if any(
            tok and any(tok in name or name in tok for name in norm_names if name) for tok in tokens
        ):
            alive.append(low)
    return alive


def mic_users_from_registry(
    live_processes: Callable[[], tuple[set[str], set[str]] | None] = _live_processes,
) -> list[str]:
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
    if users:
        live = live_processes()
        if live is not None:
            users = filter_alive_users(users, *live)
    return users


def _exe_from_session_id(session_id: str | None) -> str | None:
    """Extract lowercase executable name from a WASAPI session identifier string."""
    if not session_id or "|" not in session_id:
        return None
    tail = session_id.split("|", 1)[1].split("%b", 1)[0].strip()
    if not tail or tail.startswith("#"):
        return None
    low = tail.lower()
    if not low.endswith(".exe"):
        return None
    return Path(low).name.lower()


def mic_users_from_wasapi() -> list[str]:
    """Executable names (lowercase) holding an active WASAPI eCapture session right now."""
    import comtypes
    import psutil
    from pycaw.pycaw import AudioUtilities, IAudioSessionControl2, IAudioSessionManager2

    enum = getattr(_wasapi_local, "enum", None)
    if enum is None:
        comtypes.CoInitialize()
        enum = _wasapi_local.enum = AudioUtilities.GetDeviceEnumerator()

    own = _own_executables()
    my_pid = os.getpid()
    seen: set[str] = set()
    users: list[str] = []

    collection = enum.EnumAudioEndpoints(_E_CAPTURE, _DEVICE_STATE_ACTIVE)
    count = collection.GetCount()
    for i in range(count):
        try:
            dev = collection.Item(i)
            mgr = dev.Activate(
                IAudioSessionManager2._iid_, comtypes.CLSCTX_ALL, None
            ).QueryInterface(IAudioSessionManager2)
            sess_enum = mgr.GetSessionEnumerator()
            sess_count = sess_enum.GetCount()
        except Exception:
            continue
        for j in range(sess_count):
            try:
                ctl = sess_enum.GetSession(j).QueryInterface(IAudioSessionControl2)
                if ctl.GetState() != _SESSION_STATE_ACTIVE:
                    continue
                pid = int(ctl.GetProcessId())
                if pid <= 0 or pid == my_pid:
                    continue
                exe_name: str | None = None
                exe_path: str | None = None
                try:
                    proc = psutil.Process(pid)
                    exe_name = proc.name().lower()
                    exe_path = proc.exe().lower()
                except (psutil.Error, OSError):
                    exe_name = None
                if exe_path and exe_path in own:
                    continue
                if not exe_name:
                    exe_name = _exe_from_session_id(ctl.GetSessionIdentifier())
                if exe_name and exe_name not in seen:
                    seen.add(exe_name)
                    users.append(exe_name)
            except Exception:
                continue
    return users


def active_mic_users(
    wasapi_fn: Callable[[], list[str]] = mic_users_from_wasapi,
    registry_fn: Callable[[], list[str]] = mic_users_from_registry,
) -> list[str]:
    """Return active microphone user executables/packages from WASAPI and ConsentStore."""
    seen: set[str] = set()
    merged: list[str] = []
    for name, fn in (("wasapi", wasapi_fn), ("registry", registry_fn)):
        try:
            items = fn()
        except Exception as exc:
            log.debug("%s mic check failed: %s", name, describe_error(exc))
            items = []
        for item in items:
            low = item.lower()
            if low and low not in seen:
                seen.add(low)
                merged.append(low)
    return merged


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
    "discord": "Discord",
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
        mic_users: Callable[[], list[str]] = active_mic_users,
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
        self._latched_browser: str | None = None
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
            # Once a browser meeting is detected, keep it active while that browser
            # still holds the microphone even if the user switches to another tab.
            if self._latched_browser and self._latched_browser in browsers:
                return self._latched_browser
        return None

    def update(self, now: int) -> MeetingState:
        failed = False
        try:
            app = self.detect()
        except Exception as exc:
            log.warning("meeting detection failed: %s", describe_error(exc))
            app = None
            failed = True
        if app is not None:
            self._last_seen = now
            self._app = app
            self._latched_browser = app if app in self._browsers else None
        elif not failed:
            self._latched_browser = None
        active = self._last_seen is not None and now - self._last_seen <= self._grace_ms
        if not active:
            self._latched_browser = None
        if active != self.state.active:
            if active:
                self.started_at = now
                log.info("meeting detected (%s)", self._app)
            else:
                log.info("meeting ended")
        self.state = MeetingState(active, self._app if active else None)
        return self.state
