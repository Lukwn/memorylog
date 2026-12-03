"""The running daemon: collector + audio + OCR, tray, hotkey and live config reload."""

from __future__ import annotations

import logging
import threading
import time
import tomllib
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from memorylog.collector.daemon import Collector
from memorylog.collector.resources import format_usage_menu, format_usage_short
from memorylog.config import Settings, load_settings, summarise_config_error
from memorylog.db.store import Store
from memorylog.health import mark_stopped, write_status
from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

CONFIG_CHECK_S = 10.0
USAGE_CHECK_S = 5.0


def format_pause_message(seconds: float | None) -> str:
    """Short Spanish toast for pausing capture."""
    if seconds is None or seconds <= 0:
        return "Captura en pausa."
    minutes = round(seconds / 60)
    if minutes == 60:
        return "Captura en pausa durante 1 hora."
    if minutes >= 1:
        unit = "minuto" if minutes == 1 else "minutos"
        return f"Captura en pausa durante {minutes} {unit}."
    secs = max(1, round(seconds))
    return f"Captura en pausa durante {secs} s."


class DaemonApp:
    def __init__(
        self,
        settings: Settings,
        config_path: Path,
        tray,
        collector_factory: Callable[[Settings, Store, bool], Collector],
        hotkey_factory: Callable[[str, Callable[[], None], Callable[[str], None]], object]
        | None = None,
        resource_sampler=None,
        ui_supervisor=None,
    ) -> None:
        self.settings = settings
        self.config_path = config_path
        self.tray = tray
        self.store = Store(settings.paths.db)
        self._collector_factory = collector_factory
        self._hotkey_factory = hotkey_factory
        self._resource_sampler = resource_sampler
        self._ui = ui_supervisor
        self.collector: Collector | None = None
        self.hotkey = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._watcher: threading.Thread | None = None
        self._config_mtime = self._mtime()
        self._started_at = time.time()
        self._stopped = False
        self._ocr_broken_notified = False

    # -- helpers used by the tray (always target the current collector) -----

    def is_paused(self) -> bool:
        return self.collector is not None and self.collector.paused

    def pause_for(self, seconds: float | None) -> None:
        if self.collector is None:
            return
        if hasattr(self.collector, "pause_for"):
            self.collector.pause_for(seconds)
        elif not self.collector.paused:
            self.collector.toggle_pause()
        self.tray.notify(format_pause_message(seconds))

    def resume(self) -> None:
        if self.collector is None or not self.collector.paused:
            return
        if hasattr(self.collector, "set_paused"):
            self.collector.set_paused(False)
        else:
            self.collector.toggle_pause()
        self.tray.notify("Captura reanudada.")

    def toggle_pause(self) -> None:
        if self.collector is None:
            return
        if self.collector.paused:
            self.resume()
        else:
            self.pause_for(None)

    def export_now(self) -> None:
        if self.collector is None:
            return
        try:
            self.collector.export_now()
        except Exception as exc:
            log.warning("manual markdown export failed: %s", describe_error(exc))
            self.tray.notify("No se pudo exportar el Markdown.")
            return
        self.tray.notify("Markdown exportado.")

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

    def sample_usage(self) -> None:
        if self._resource_sampler is None or not hasattr(self.tray, "set_usage"):
            return
        try:
            snap = self._resource_sampler.sample()
        except Exception as exc:
            log.debug("resource sample failed: %s", describe_error(exc))
            return
        self.tray.set_usage(format_usage_short(snap), format_usage_menu(snap))

    def start(self, watch_config: bool = True) -> None:
        with self._lock:
            self.collector = self._collector_factory(self.settings, self.store, False)
            self.collector.start()
            self._start_hotkey()
        self.sample_usage()
        self._tick_ui(force=True)
        self.write_health()
        if watch_config:
            self._watcher = threading.Thread(target=self._watch, name="config-watch", daemon=True)
            self._watcher.start()

    def health_snapshot(self) -> dict:
        """States and counters only (see memorylog.health)."""
        collector = self.collector
        ocr = getattr(collector, "ocr", None) if collector is not None else None
        audio = getattr(collector, "audio", None) if collector is not None else None
        audio_health = None
        if audio is not None and hasattr(audio, "health"):
            try:
                audio_health = audio.health()
            except Exception as exc:
                log.debug("audio health failed: %s", describe_error(exc))
        return {
            "started_at": self._started_at,
            "paused": self.is_paused(),
            "ocr": {
                "enabled": bool(self.settings.ocr.enabled),
                "running": ocr is not None,
                "broken": bool(getattr(ocr, "broken", False)),
            },
            "audio": audio_health,
        }

    def write_health(self) -> None:
        try:
            snap = self.health_snapshot()
            write_status(self.settings.paths.root, snap)
        except Exception as exc:
            log.debug("could not write status.json: %s", describe_error(exc))
            return
        if snap["ocr"]["broken"] and not self._ocr_broken_notified:
            self._ocr_broken_notified = True
            self.tray.notify(
                "El OCR se ha detenido: no hay motor de OCR disponible. "
                "Revisa `memorylog ocr status`."
            )

    def _tick_ui(self, force: bool = False) -> None:
        if self._ui is None:
            return
        try:
            self._ui.tick(self.settings, force=force)
        except Exception as exc:
            log.warning("ui supervisor error: %s", describe_error(exc))

    def stop(self) -> None:
        """Idempotent: may run from the session-end handler and again on exit."""
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        self._stop.set()
        with self._lock:
            # Capture first: flushing sessions/meetings and the final export matter more
            # than the UI when Windows only grants a few seconds at log-off.
            if self.hotkey is not None:
                try:
                    self.hotkey.stop()
                except Exception as exc:
                    log.warning("hotkey stop failed: %s", describe_error(exc))
            if self.collector is not None:
                try:
                    self.collector.stop()
                except Exception as exc:
                    log.error("collector stop failed: %s", describe_error(exc))
            self.store.close()
        mark_stopped(self.settings.paths.root)
        if self._ui is not None:
            try:
                self._ui.shutdown(self.settings)
            except Exception as exc:
                log.warning("could not stop the ui: %s", describe_error(exc))

    def _watch(self) -> None:
        interval = USAGE_CHECK_S if self._resource_sampler is not None else CONFIG_CHECK_S
        last_config = time.monotonic()
        while not self._stop.wait(interval):
            if self._resource_sampler is not None:
                try:
                    self.sample_usage()
                except Exception as exc:
                    log.debug("resource watcher error: %s", describe_error(exc))
            self._tick_ui()
            self.write_health()
            now = time.monotonic()
            if self._resource_sampler is None or now - last_config >= CONFIG_CHECK_S - 0.05:
                last_config = now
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
        if mtime[1] == 0:
            # Missing or empty (e.g. an editor truncating before writing): loading it would
            # apply the defaults and silently drop the user's exclusions. Keep the current
            # settings; the next real save changes the marker again and reloads.
            log.warning("config reload skipped: file missing or empty")
            self.tray.notify(
                "config.toml no existe o está vacío. Se mantiene la configuración anterior."
            )
            return False
        return self.reload()

    def reload(self) -> bool:
        try:
            if self.config_path.stat().st_size == 0:
                log.warning("config reload rejected: file empty")
                return False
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
            old = self.settings
            old_hotkey = old.hotkey.pause
            restart_hotkey = new.hotkey.pause != old_hotkey
            if self.collector is not None and hasattr(self.collector, "apply_settings"):
                restart_audio = (
                    new.audio != old.audio
                    or new.speakers != old.speakers
                    or new.exclusions.processes != old.exclusions.processes
                )
                restart_ocr = new.ocr != old.ocr
                self.settings = new
                self.collector.apply_settings(
                    new, restart_audio=restart_audio, restart_ocr=restart_ocr
                )
                if restart_audio and not new.audio.enabled:
                    self.tray.set_audio_status(None)
                if restart_hotkey:
                    if self.hotkey is not None:
                        self.hotkey.stop()
                    self._start_hotkey()
                log.info(
                    "configuration reloaded (audio=%s, ocr=%s, hotkey=%s)",
                    restart_audio,
                    restart_ocr,
                    restart_hotkey,
                )
            else:
                paused = self.is_paused()
                remaining_s: float | None = None
                if paused and self.collector is not None:
                    pause_until = getattr(self.collector, "pause_until", None)
                    clock = getattr(self.collector, "clock", None)
                    if pause_until is not None and callable(clock):
                        rem = (pause_until - clock()) / 1000.0
                        if rem > 0:
                            remaining_s = rem
                if self.collector is not None:
                    self.collector.stop()
                if hasattr(self.tray, "set_meeting_active"):
                    self.tray.set_meeting_active(False)
                if not new.audio.enabled:
                    self.tray.set_audio_status(None)
                self.settings = new
                self.collector = self._collector_factory(new, self.store, paused)
                self.collector.start()
                if paused and remaining_s is not None and hasattr(self.collector, "pause_for"):
                    self.collector.pause_for(remaining_s)
                if restart_hotkey:
                    if self.hotkey is not None:
                        self.hotkey.stop()
                    self._start_hotkey()
                log.info("configuration reloaded")
        if self._ui is not None:
            try:
                self._ui.apply(old, new)
            except Exception as exc:
                log.warning("ui supervisor error: %s", describe_error(exc))
        self.tray.refresh()
        self.tray.notify("Configuración aplicada.")
        return True


CollectorFactory = Callable[[Settings, Store, bool], Collector]


def _ocr_available(tray, *, notify: bool = True) -> bool:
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
    if notify:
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
    ocr_warned = False

    def build_ocr(settings: Settings):
        nonlocal ocr_warned
        if not settings.ocr.enabled:
            ocr_warned = False
            return None
        if _ocr_available(tray, notify=not ocr_warned):
            ocr_warned = False
            lang = settings.ocr.language
            return lambda: WindowsOcr(lang)
        ocr_warned = True
        return None

    def build_meetings(settings: Settings):
        from memorylog.audio.meeting import MeetingDetector

        return MeetingDetector(settings.audio)

    def build_audio(settings: Settings, collector: Collector):
        if not settings.audio.enabled:
            tray.set_audio_status(None)
            return None
        from memorylog.audio.service import AudioService

        return AudioService(
            settings,
            collector.store,
            config_path,
            allowed=collector.audio_allowed,
            notify=tray.notify,
            on_status=tray.set_audio_status,
        )

    def factory(settings: Settings, store: Store, paused: bool) -> Collector:
        audio = settings.audio
        # Meetings are always detected (1-2 ms every 2 s) so they show in the timeline;
        # they gate the microphone only with mic_mode = "meetings".
        meetings = build_meetings(settings)
        mic_gated = audio.enabled and audio.capture_mic and audio.mic_mode == "meetings"
        collector = Collector(
            settings,
            store,
            probe,
            MssGrabber,
            ocr_factory=build_ocr(settings),
            paused=paused,
            meetings=meetings,
            mic_gated=mic_gated,
        )
        collector._build_ocr = build_ocr
        collector._build_meetings = build_meetings
        collector._build_audio = build_audio
        collector.on_pause_changed = tray.refresh
        if hasattr(tray, "set_meeting_active"):
            collector.on_meeting_changed = tray.set_meeting_active
        collector.on_notify = tray.notify
        collector.audio = build_audio(settings, collector)
        return collector

    return factory
