"""The running daemon: collector + audio + OCR, tray, hotkey and live config reload."""

from __future__ import annotations

import logging
import threading
import tomllib
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from memorylog.collector.daemon import Collector
from memorylog.config import Settings, load_settings
from memorylog.db.store import Store
from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

CONFIG_CHECK_S = 10.0


def summarise_config_error(exc: Exception) -> str:
    """Short Spanish description for the tray (never logged: it may quote values)."""
    if isinstance(exc, ValidationError):
        err = exc.errors()[0]
        where = ".".join(str(p) for p in err.get("loc", ()))
        return f"{where}: {err.get('msg', 'valor no válido')}"
    if isinstance(exc, tomllib.TOMLDecodeError):
        return "sintaxis TOML no válida"
    return type(exc).__name__


class DaemonApp:
    def __init__(
        self,
        settings: Settings,
        config_path: Path,
        tray,
        collector_factory: Callable[[Settings, Store, bool], Collector],
        hotkey_factory: Callable[[str, Callable[[], None], Callable[[str], None]], object]
        | None = None,
    ) -> None:
        self.settings = settings
        self.config_path = config_path
        self.tray = tray
        self.store = Store(settings.paths.db)
        self._collector_factory = collector_factory
        self._hotkey_factory = hotkey_factory
        self.collector: Collector | None = None
        self.hotkey = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._watcher: threading.Thread | None = None
        self._config_mtime = self._mtime()

    # -- helpers used by the tray (always target the current collector) -----

    def is_paused(self) -> bool:
        return self.collector is not None and self.collector.paused

    def toggle_pause(self) -> None:
        if self.collector is not None:
            self.collector.toggle_pause()

    def export_now(self) -> None:
        if self.collector is not None:
            self.collector.export_now()

    # -- lifecycle -------------------------------------------------------------

    def _mtime(self) -> tuple[int, int]:
        """Change marker for config.toml: (mtime in ns, size).

        Windows file times can tick at ~15.6 ms, so two quick saves may share an
        mtime; the size usually tells them apart.
        """
        try:
            st = self.config_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return (0, 0)

    def _start_hotkey(self) -> None:
        if self._hotkey_factory is None:
            return
        self.hotkey = self._hotkey_factory(
            self.settings.hotkey.pause, self.toggle_pause, self.tray.notify
        )
        self.hotkey.start()

    def start(self, watch_config: bool = True) -> None:
        with self._lock:
            self.collector = self._collector_factory(self.settings, self.store, False)
            self.collector.start()
            self._start_hotkey()
        if watch_config:
            self._watcher = threading.Thread(target=self._watch, name="config-watch", daemon=True)
            self._watcher.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            if self.hotkey is not None:
                self.hotkey.stop()
            if self.collector is not None:
                self.collector.stop()
            self.store.close()

    def _watch(self) -> None:
        while not self._stop.wait(CONFIG_CHECK_S):
            try:
                self.check_config()
            except Exception as exc:
                log.error("config watcher error: %s", describe_error(exc))

    def check_config(self) -> bool:
        """Reload if config.toml changed since the last check. Returns True if reloaded."""
        mtime = self._mtime()
        if mtime == self._config_mtime:
            return False
        self._config_mtime = mtime
        return self.reload()

    def reload(self) -> bool:
        try:
            new = load_settings(self.config_path, create=False)
        except (ValidationError, tomllib.TOMLDecodeError, OSError) as exc:
            log.warning("config reload rejected: %s", type(exc).__name__)
            self.tray.notify(
                f"config.toml no válido ({summarise_config_error(exc)}). "
                "Se mantiene la configuración anterior."
            )
            return False
        if new.paths.root != self.settings.paths.root:
            log.warning("config reload rejected: data_dir changed")
            self.tray.notify("Cambiar data_dir requiere reiniciar memorylog.")
            return False
        with self._lock:
            paused = self.is_paused()
            old_hotkey = self.settings.hotkey.pause
            if self.collector is not None:
                self.collector.stop()
            self.settings = new
            self.collector = self._collector_factory(new, self.store, paused)
            self.collector.start()
            if new.hotkey.pause != old_hotkey:
                if self.hotkey is not None:
                    self.hotkey.stop()
                self._start_hotkey()
        log.info("configuration reloaded")
        self.tray.refresh()
        self.tray.notify("Configuración aplicada.")
        return True


CollectorFactory = Callable[[Settings, Store, bool], Collector]


def _ocr_available(tray) -> bool:
    """Windows OCR needs at least one OCR language pack; without one, OCR is off
    (screenshots are not queued for it) and the user is told how to fix it."""
    try:
        from memorylog.ocr.engine import available_languages

        if available_languages():
            return True
        reason = "no hay ningún idioma de OCR instalado en Windows"
    except Exception as exc:
        reason = f"OCR de Windows no disponible ({type(exc).__name__})"
    log.warning("ocr disabled: %s", reason)
    tray.notify(
        f"Texto de pantalla desactivado: {reason}. Instálalo en Configuración → Hora e idioma"
        " → Idioma → tu idioma → Opciones → Reconocimiento óptico de caracteres."
    )
    return False


def build_collector_factory(config_path: Path, tray) -> CollectorFactory:
    """Real collector with Win32 probe, mss, Windows OCR and audio."""
    from memorylog.collector.probe import Win32Probe
    from memorylog.collector.screenshots import MssGrabber
    from memorylog.ocr.engine import WindowsOcr

    probe = Win32Probe()

    ocr_available = _ocr_available(tray)

    def factory(settings: Settings, store: Store, paused: bool) -> Collector:
        audio = settings.audio
        # Meetings are always detected (1-2 ms every 2 s) so they show in the timeline;
        # they gate the microphone only with mic_mode = "meetings".
        from memorylog.audio.meeting import MeetingDetector

        meetings = MeetingDetector(audio)
        mic_gated = audio.enabled and audio.capture_mic and audio.mic_mode == "meetings"
        collector = Collector(
            settings,
            store,
            probe,
            MssGrabber,
            ocr_factory=(lambda: WindowsOcr(settings.ocr.language)) if ocr_available else None,
            paused=paused,
            meetings=meetings,
            mic_gated=mic_gated,
        )
        collector.on_pause_changed = tray.refresh
        if settings.audio.enabled:
            from memorylog.audio.service import AudioService

            collector.audio = AudioService(
                settings,
                store,
                config_path,
                allowed=collector.audio_allowed,
                notify=tray.notify,
                on_status=tray.set_audio_status,
            )
        return collector

    return factory
