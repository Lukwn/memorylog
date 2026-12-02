"""System tray icon (pystray). Texts are in Spanish (user interface)."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from collections.abc import Callable

from PIL import Image, ImageDraw

from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

_SIZE = 64
MAX_TOOLTIP_LEN = 127  # Windows NOTIFYICONDATA.szTip limit (128 wchars incl. NUL)
_GUI_INMENUMODE = 0x4


def _tray_menu_open() -> bool:
    """Return True while a Win32 menu is currently open so update_menu() does not destroy it."""
    if sys.platform != "win32":
        return False
    try:
        from ctypes import wintypes

        class _GUITHREADINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("flags", wintypes.DWORD),
                ("hwndActive", wintypes.HWND),
                ("hwndFocus", wintypes.HWND),
                ("hwndCapture", wintypes.HWND),
                ("hwndMenuOwner", wintypes.HWND),
                ("hwndMoveSize", wintypes.HWND),
                ("hwndCaret", wintypes.HWND),
                ("rcCaret", wintypes.RECT),
            ]

        info = _GUITHREADINFO()
        info.cbSize = ctypes.sizeof(_GUITHREADINFO)
        ok = ctypes.windll.user32.GetGUIThreadInfo(0, ctypes.byref(info))
        return bool(ok and (info.flags & _GUI_INMENUMODE))
    except Exception:
        return False


def _safe(action: Callable[[], None], notify: Callable[[str], None]) -> None:
    try:
        action()
    except Exception:
        notify("No se pudo abrir la interfaz. Revisa logs\\ui.log.")


def make_icon(paused: bool, meeting: bool = False) -> Image.Image:
    img = Image.new("RGBA", (_SIZE, _SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if paused:
        d.ellipse((2, 2, _SIZE - 3, _SIZE - 3), fill=(120, 120, 120, 255))
        d.rectangle((20, 16, 28, 48), fill=(255, 255, 255, 255))
        d.rectangle((36, 16, 44, 48), fill=(255, 255, 255, 255))
    elif meeting:
        # Purple badge when a meeting / microphone capture is active.
        d.ellipse((2, 2, _SIZE - 3, _SIZE - 3), fill=(138, 75, 208, 255))
        d.ellipse((14, 14, 50, 50), outline=(255, 255, 255, 255), width=4)
        d.ellipse((24, 24, 40, 40), fill=(255, 255, 255, 255))
    else:
        d.ellipse((2, 2, _SIZE - 3, _SIZE - 3), fill=(34, 160, 80, 255))
        d.ellipse((22, 22, 42, 42), fill=(255, 255, 255, 255))
    return img


def format_tooltip(
    paused: bool,
    *,
    meeting: bool = False,
    audio_status: str | None = None,
    usage_text: str | None = None,
) -> str:
    title = "memorylog — en pausa" if paused else "memorylog — grabando"
    if meeting and not paused:
        title += " · reunión"
    if usage_text:
        title += f" · {usage_text}"
    if audio_status:
        title += f" · audio: {audio_status}"
    if len(title) > MAX_TOOLTIP_LEN:
        return title[: MAX_TOOLTIP_LEN - 1] + "…"
    return title


class Tray:
    def __init__(
        self,
        *,
        is_paused: Callable[[], bool],
        toggle_pause: Callable[[], None],
        export_now: Callable[[], None],
        open_ui: Callable[[], None],
        data_dir: str,
        config_path: str,
        on_quit: Callable[[], None],
        pause_for: Callable[[float | None], None] | None = None,
        resume: Callable[[], None] | None = None,
        is_autostart: Callable[[], bool] | None = None,
        toggle_autostart: Callable[[], bool] | None = None,
    ) -> None:
        import pystray

        self._pystray = pystray
        self._is_paused = is_paused
        self._toggle_pause = toggle_pause
        self._pause_for = pause_for or (lambda _s: toggle_pause())
        self._resume = resume or toggle_pause
        self._is_autostart = is_autostart
        self._toggle_autostart = toggle_autostart
        self._on_quit = on_quit
        self._audio_status: str | None = None
        self._meeting_active = False
        self._usage_tooltip: str | None = None
        self._usage_menu: str = "Consumo: midiendo…"
        item = pystray.MenuItem
        pause_menu = pystray.Menu(
            item("15 minutos", lambda: self._pause_for(15 * 60)),
            item("30 minutos", lambda: self._pause_for(30 * 60)),
            item("1 hora", lambda: self._pause_for(60 * 60)),
            item("Hasta reanudar", lambda: self._pause_for(None)),
        )
        entries = [
            item(lambda _: self._usage_menu, None, enabled=False),
            pystray.Menu.SEPARATOR,
            item("Abrir interfaz", lambda: _safe(open_ui, self.notify), default=True),
            item("Reanudar captura", lambda: self._resume(), visible=lambda _: self._is_paused()),
            item("Pausar", pause_menu, visible=lambda _: not self._is_paused()),
            item("Exportar Markdown ahora", lambda: export_now()),
        ]
        if is_autostart is not None and toggle_autostart is not None:
            entries.append(
                item(
                    "Arrancar con Windows",
                    lambda: self._on_toggle_autostart(),
                    checked=lambda _: self._autostart_checked(),
                )
            )
        entries.extend(
            [
                pystray.Menu.SEPARATOR,
                item("Abrir carpeta de datos", lambda: os.startfile(data_dir)),
                item("Abrir configuración", lambda: os.startfile(config_path)),
                pystray.Menu.SEPARATOR,
                item("Salir", self._quit),
            ]
        )
        menu = pystray.Menu(*entries)
        self.icon = pystray.Icon("memorylog", make_icon(False), self._title(), menu)

    def _autostart_checked(self) -> bool:
        if self._is_autostart is None:
            return False
        try:
            return bool(self._is_autostart())
        except Exception as exc:
            log.warning("autostart status check failed: %s", describe_error(exc))
            return False

    def _on_toggle_autostart(self) -> None:
        if self._toggle_autostart is None:
            return
        try:
            enabled = self._toggle_autostart()
            self.icon.update_menu()
            self.notify(
                "Arranque con Windows activado." if enabled else "Arranque con Windows desactivado."
            )
        except Exception as exc:
            log.warning("autostart toggle failed: %s", describe_error(exc))
            self.notify("No se pudo cambiar el arranque con Windows.")

    def _title(self) -> str:
        return format_tooltip(
            self._is_paused(),
            meeting=self._meeting_active,
            audio_status=self._audio_status,
            usage_text=self._usage_tooltip,
        )

    def refresh(self) -> None:
        self.icon.icon = make_icon(self._is_paused(), meeting=self._meeting_active)
        self.icon.title = self._title()
        self.icon.update_menu()

    def set_audio_status(self, status: str | None) -> None:
        self._audio_status = status
        try:
            self.icon.title = self._title()
        except Exception:
            pass

    def set_usage(self, tooltip_text: str | None, menu_text: str | None = None) -> None:
        tooltip_changed = tooltip_text != self._usage_tooltip
        new_menu = menu_text if menu_text is not None else self._usage_menu
        menu_changed = new_menu != self._usage_menu
        self._usage_tooltip = tooltip_text
        self._usage_menu = new_menu
        if tooltip_changed:
            try:
                self.icon.title = self._title()
            except Exception:
                pass
        if menu_changed and not _tray_menu_open():
            try:
                self.icon.update_menu()
            except Exception:
                pass

    def set_meeting_active(self, active: bool) -> None:
        if active == self._meeting_active:
            return
        self._meeting_active = active
        try:
            self.icon.icon = make_icon(self._is_paused(), meeting=self._meeting_active)
            self.icon.title = self._title()
        except Exception:
            pass

    def notify(self, message: str) -> None:
        try:
            self.icon.notify(message, "memorylog")
        except Exception:
            pass

    def _quit(self) -> None:
        self._on_quit()
        self.icon.stop()

    def stop(self) -> None:
        """Thread-safe: pystray posts a message to the tray's own loop."""
        self.icon.stop()

    def run(self, setup: Callable[[], None]) -> None:
        def _setup(icon) -> None:
            icon.visible = True
            setup()

        self.icon.run(setup=_setup)
