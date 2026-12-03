"""Global hotkey via Win32 RegisterHotKey.

Unlike low-level keyboard hooks (pynput, keyboard), RegisterHotKey only
delivers the registered combination; no other keystroke is ever seen.
"""

from __future__ import annotations

import ctypes
import logging
import threading
from collections.abc import Callable
from ctypes import wintypes

from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

_MODIFIERS = {
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "alt": MOD_ALT,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
}
_NAMED_KEYS = {
    "space": 0x20,
    "pause": 0x13,
    "insert": 0x2D,
    "delete": 0x2E,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    **{f"f{i}": 0x70 + i - 1 for i in range(1, 25)},
}


def parse_hotkey(spec: str) -> tuple[int, int]:
    """'ctrl+alt+shift+p' -> (modifiers, virtual key code)."""
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    if not parts:
        raise ValueError("atajo vacío")
    mods = 0
    for p in parts[:-1]:
        if p not in _MODIFIERS:
            raise ValueError(f"modificador desconocido: {p}")
        mods |= _MODIFIERS[p]
    key = parts[-1]
    if key in _NAMED_KEYS:
        vk = _NAMED_KEYS[key]
    elif len(key) == 1 and key.isascii() and key.isalnum():
        vk = ord(key.upper())
    else:
        raise ValueError(f"tecla desconocida: {key}")
    if mods == 0:
        raise ValueError("el atajo necesita al menos un modificador")
    return mods, vk


class HotkeyListener(threading.Thread):
    def __init__(
        self, spec: str, on_press: Callable[[], None], on_error: Callable[[str], None]
    ) -> None:
        super().__init__(name="hotkey", daemon=True)
        self._spec = spec
        self._on_press = on_press
        self._on_error = on_error
        self._thread_id = 0
        self._ready = threading.Event()

    def run(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32")
        self._thread_id = kernel32.GetCurrentThreadId()
        try:
            mods, vk = parse_hotkey(self._spec)
        except ValueError as exc:
            self._ready.set()
            self._on_error(f"Atajo no válido ({exc})")
            return
        if not user32.RegisterHotKey(None, 1, mods | MOD_NOREPEAT, vk):
            self._ready.set()
            log.warning("RegisterHotKey failed, winerror=%d", ctypes.get_last_error())
            self._on_error(f"No se pudo registrar el atajo {self._spec}: puede que ya esté en uso")
            return
        self._ready.set()
        log.info("hotkey registered")
        msg = wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY:
                    try:
                        self._on_press()
                    except Exception as exc:
                        log.warning("hotkey callback failed: %s", describe_error(exc))
        finally:
            user32.UnregisterHotKey(None, 1)

    def stop(self) -> None:
        self._ready.wait(2)
        if self._thread_id:
            ctypes.WinDLL("user32").PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
