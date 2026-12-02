"""System tray icon (pystray). Texts are in Spanish (user interface)."""

from __future__ import annotations

import os
from collections.abc import Callable

from PIL import Image, ImageDraw

_SIZE = 64


def _safe(action: Callable[[], None], notify: Callable[[str], None]) -> None:
    try:
        action()
    except Exception:
        notify("No se pudo abrir la interfaz. Revisa logs\\ui.log.")


def make_icon(paused: bool) -> Image.Image:
    img = Image.new("RGBA", (_SIZE, _SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if paused:
        d.ellipse((2, 2, _SIZE - 3, _SIZE - 3), fill=(120, 120, 120, 255))
        d.rectangle((20, 16, 28, 48), fill=(255, 255, 255, 255))
        d.rectangle((36, 16, 44, 48), fill=(255, 255, 255, 255))
    else:
        d.ellipse((2, 2, _SIZE - 3, _SIZE - 3), fill=(34, 160, 80, 255))
        d.ellipse((22, 22, 42, 42), fill=(255, 255, 255, 255))
    return img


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
    ) -> None:
        import pystray

        self._pystray = pystray
        self._is_paused = is_paused
        self._toggle_pause = toggle_pause
        self._on_quit = on_quit
        item = pystray.MenuItem
        menu = pystray.Menu(
            item(
                lambda _: "Reanudar captura" if self._is_paused() else "Pausar captura",
                lambda: self._toggle_pause(),
                default=True,
            ),
            item("Abrir interfaz", lambda: _safe(open_ui, self.notify)),
            item("Exportar Markdown ahora", lambda: export_now()),
            item("Abrir carpeta de datos", lambda: os.startfile(data_dir)),
            item("Abrir configuración", lambda: os.startfile(config_path)),
            pystray.Menu.SEPARATOR,
            item("Salir", self._quit),
        )
        self._audio_status: str | None = None
        self.icon = pystray.Icon("memorylog", make_icon(False), self._title(), menu)

    def _title(self) -> str:
        title = "memorylog — en pausa" if self._is_paused() else "memorylog — grabando"
        if self._audio_status:
            title += f" · audio: {self._audio_status}"
        return title

    def refresh(self) -> None:
        self.icon.icon = make_icon(self._is_paused())
        self.icon.title = self._title()
        self.icon.update_menu()

    def set_audio_status(self, status: str) -> None:
        self._audio_status = status
        try:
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
