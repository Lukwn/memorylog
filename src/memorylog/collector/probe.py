"""Access to the foreground window, input idleness and session lock state."""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Protocol

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Foreground:
    hwnd: int
    pid: int
    process_name: str | None
    exe_path: str | None
    title: str


@dataclass(frozen=True)
class Rect:
    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True)
class VisibleWindow:
    hwnd: int
    process_name: str | None
    title: str
    monitor: Rect | None


class WindowProbe(Protocol):
    def foreground(self) -> Foreground | None: ...
    def idle_seconds(self) -> float: ...
    def is_locked(self) -> bool: ...
    def monitor_rect(self, hwnd: int) -> Rect | None: ...
    def window_rect(self, hwnd: int) -> tuple[int, int, int, int] | None: ...


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


_WTS_CURRENT_SERVER_HANDLE = 0
_WTS_CURRENT_SESSION = 0xFFFFFFFF
_WTS_SESSION_INFO_EX = 25
_WTS_SESSIONSTATE_LOCK = 0
_MONITOR_DEFAULTTONEAREST = 2
_DWMWA_CLOAKED = 14
_LOCK_PROCESSES = {"lockapp.exe", "logonui.exe"}
_UWP_HOST = "applicationframehost.exe"


class Win32Probe:
    """Real implementation. Windows only."""

    def __init__(self) -> None:
        import psutil
        import win32gui
        import win32process

        self._psutil = psutil
        self._win32gui = win32gui
        self._win32process = win32process
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._wtsapi32 = ctypes.WinDLL("wtsapi32", use_last_error=True)
        self._user32.MonitorFromWindow.restype = wintypes.HMONITOR
        self._user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        self._user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
        self._kernel32.GetTickCount.restype = wintypes.DWORD
        self._wtsapi32.WTSQuerySessionInformationW.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(wintypes.DWORD),
        ]
        self._wtsapi32.WTSQuerySessionInformationW.restype = wintypes.BOOL
        self._wtsapi32.WTSFreeMemory.argtypes = [ctypes.c_void_p]
        try:
            self._dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
            self._dwmapi.DwmGetWindowAttribute.argtypes = [
                wintypes.HWND,
                wintypes.DWORD,
                ctypes.c_void_p,
                wintypes.DWORD,
            ]
            self._dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
        except OSError:
            self._dwmapi = None
        self._proc_lock = threading.Lock()
        self._proc_cache: dict[int, tuple[float, str | None, str | None]] = {}

    def foreground(self) -> Foreground | None:
        hwnd = self._win32gui.GetForegroundWindow()
        if not hwnd:
            return None
        title = self._win32gui.GetWindowText(hwnd) or ""
        _, pid = self._win32process.GetWindowThreadProcessId(hwnd)
        name, exe = self._process_info(pid)
        if name and name.lower() == _UWP_HOST:
            child_pid = self._uwp_child_pid(hwnd, pid)
            if child_pid:
                pid = child_pid
                name, exe = self._process_info(pid)
        return Foreground(hwnd=hwnd, pid=pid, process_name=name, exe_path=exe, title=title)

    def _uwp_child_pid(self, hwnd: int, host_pid: int) -> int | None:
        found: list[int] = []

        def _cb(child: int, _: object) -> bool:
            _, cpid = self._win32process.GetWindowThreadProcessId(child)
            if cpid != host_pid:
                found.append(cpid)
                return False
            return True

        try:
            self._win32gui.EnumChildWindows(hwnd, _cb, None)
        except Exception:  # EnumChildWindows raises when the callback stops early
            pass
        return found[0] if found else None

    def _process_info(self, pid: int) -> tuple[str | None, str | None]:
        now = time.monotonic()
        with self._proc_lock:
            cached = self._proc_cache.get(pid)
            if cached and now - cached[0] < 60:
                return cached[1], cached[2]
        name = exe = None
        try:
            proc = self._psutil.Process(pid)
            name = proc.name()
            try:
                exe = proc.exe()
            except (self._psutil.AccessDenied, OSError):
                exe = None
        except (self._psutil.NoSuchProcess, self._psutil.AccessDenied, OSError):
            pass
        with self._proc_lock:
            if len(self._proc_cache) > 512:
                self._proc_cache.clear()
            self._proc_cache[pid] = (now, name, exe)
        return name, exe

    def _is_cloaked(self, hwnd: int) -> bool:
        if self._dwmapi is None:
            return False
        cloaked = wintypes.DWORD(0)
        try:
            hr = self._dwmapi.DwmGetWindowAttribute(
                hwnd, _DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
            )
            return hr == 0 and cloaked.value != 0
        except Exception:
            return False

    def visible_windows(self) -> list[VisibleWindow]:
        """Visible, non-minimized, non-cloaked top-level windows with their monitor."""
        windows: list[VisibleWindow] = []

        def _cb(hwnd: int, _: object) -> bool:
            try:
                if not self._win32gui.IsWindowVisible(hwnd) or self._win32gui.IsIconic(hwnd):
                    return True
                if self._is_cloaked(hwnd):
                    return True
                rect = self._win32gui.GetWindowRect(hwnd)
                if rect[2] <= rect[0] or rect[3] <= rect[1]:
                    return True
                title = self._win32gui.GetWindowText(hwnd) or ""
                _, pid = self._win32process.GetWindowThreadProcessId(hwnd)
                name, _ = self._process_info(pid)
                if name and name.lower() == _UWP_HOST:
                    child_pid = self._uwp_child_pid(hwnd, pid)
                    if child_pid:
                        name, _ = self._process_info(child_pid)
                if not name and not title:
                    return True
                windows.append(
                    VisibleWindow(
                        hwnd=hwnd,
                        process_name=name,
                        title=title,
                        monitor=self.monitor_rect(hwnd),
                    )
                )
            except Exception:
                failures[0] += 1
            return True

        failures = [0]
        # Errors propagate: callers treat a failed enumeration as "unknown" and fail closed.
        self._win32gui.EnumWindows(_cb, None)
        if failures[0]:
            log.debug("visible_windows: %d windows could not be inspected", failures[0])
        return windows

    def idle_seconds(self) -> float:
        info = _LASTINPUTINFO(cbSize=ctypes.sizeof(_LASTINPUTINFO))
        if not self._user32.GetLastInputInfo(ctypes.byref(info)):
            return 0.0
        elapsed = (self._kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF
        return elapsed / 1000.0

    def is_locked(self) -> bool:
        buf = ctypes.c_void_p()
        size = wintypes.DWORD()
        ok = self._wtsapi32.WTSQuerySessionInformationW(
            _WTS_CURRENT_SERVER_HANDLE,
            _WTS_CURRENT_SESSION,
            _WTS_SESSION_INFO_EX,
            ctypes.byref(buf),
            ctypes.byref(size),
        )
        if ok and buf.value:
            try:
                # WTSINFOEXW: DWORD Level; then (8-byte aligned, it holds LARGE_INTEGERs)
                # WTSINFOEX_LEVEL1_W { ULONG SessionId; INT SessionState; LONG SessionFlags; ...}
                if size.value >= 20 and ctypes.c_ulong.from_address(buf.value).value == 1:
                    flags = ctypes.c_long.from_address(buf.value + 16).value
                    if flags == _WTS_SESSIONSTATE_LOCK:
                        return True
            finally:
                self._wtsapi32.WTSFreeMemory(buf)
        fg = self._win32gui.GetForegroundWindow()
        if fg:
            _, pid = self._win32process.GetWindowThreadProcessId(fg)
            name, _ = self._process_info(pid)
            return bool(name) and name.lower() in _LOCK_PROCESSES
        return False

    def window_rect(self, hwnd: int) -> tuple[int, int, int, int] | None:
        """(left, top, right, bottom) of a window; used to notice moves and resizes."""
        try:
            return tuple(self._win32gui.GetWindowRect(hwnd))
        except Exception:
            return None

    def monitor_rect(self, hwnd: int) -> Rect | None:
        hmon = self._user32.MonitorFromWindow(hwnd, _MONITOR_DEFAULTTONEAREST)
        if not hmon:
            return None
        info = _MONITORINFO(cbSize=ctypes.sizeof(_MONITORINFO))
        if not self._user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            return None
        r = info.rcMonitor
        return Rect(r.left, r.top, r.right - r.left, r.bottom - r.top)


def enable_dpi_awareness() -> None:
    """Use physical pixels so window/monitor rects match mss coordinates."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass
