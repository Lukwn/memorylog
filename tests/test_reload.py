import os

from memorylog.collector.app import DaemonApp
from memorylog.config import DEFAULT_CONFIG_TOML, load_settings


class FakeTray:
    def __init__(self):
        self.messages = []
        self.refreshed = 0
        self.audio_statuses = []
        self.meeting_states = []

    def notify(self, msg):
        self.messages.append(msg)

    def refresh(self):
        self.refreshed += 1

    def set_audio_status(self, status):
        self.audio_statuses.append(status)

    def set_meeting_active(self, active):
        self.meeting_states.append(active)


class FakeCollector:
    def __init__(self, settings, paused):
        self.settings = settings
        self.paused = paused
        self.started = self.stopped = False
        self.pause_until = None
        self.paused_for = []
        self.exported = 0
        self.clock = lambda: 1_000_000

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def set_paused(self, value):
        self.paused = value
        if not value:
            self.pause_until = None

    def pause_for(self, seconds):
        self.paused = True
        self.paused_for.append(seconds)
        self.pause_until = (self.clock() + int(seconds * 1000)) if seconds else None

    def toggle_pause(self):
        self.set_paused(not self.paused)

    def export_now(self):
        self.exported += 1


_clock = [0.0]


def write(path, text):
    """Write and give the file a strictly increasing mtime (Windows file times
    tick at ~15.6 ms, so two quick writes could otherwise share one)."""
    before = path.stat().st_mtime if path.exists() else 0.0
    path.write_text(text, encoding="utf-8")
    _clock[0] = max(_clock[0], before, path.stat().st_mtime) + 5
    os.utime(path, (_clock[0], _clock[0]))


def make_app(tmp_path):
    config = tmp_path / "config.toml"
    base = DEFAULT_CONFIG_TOML.replace(
        '# data_dir = "D:/memorylog"', f"data_dir = '{(tmp_path / 'data').as_posix()}'"
    ).replace("[audio]\nenabled = true", "[audio]\nenabled = false")
    config.write_text(base, encoding="utf-8")
    settings = load_settings(config, create=False)
    settings.paths.ensure()
    tray = FakeTray()
    app = DaemonApp(settings, config, tray, lambda s, store, paused: FakeCollector(s, paused))
    app.start(watch_config=False)
    return app, config, base, tray


def test_valid_change_is_applied_and_keeps_pause(tmp_path):
    app, config, base, tray = make_app(tmp_path)
    first = app.collector
    app.toggle_pause()
    assert app.check_config() is False  # nothing changed yet
    write(config, base.replace("interval_s = 30\n", "interval_s = 60\n", 1))
    assert app.check_config() is True
    assert first.stopped and app.collector is not first and app.collector.started
    assert app.collector.settings.screenshots.interval_s == 60
    assert app.collector.paused is True
    assert tray.messages[-1] == "Configuración aplicada."
    app.stop()


def test_invalid_change_keeps_previous_config(tmp_path):
    app, config, base, tray = make_app(tmp_path)
    first = app.collector
    write(config, base.replace("interval_s = 30\n", "interval_s = 0\n", 1))
    assert app.check_config() is False
    assert app.collector is first and not first.stopped
    assert "no válido" in tray.messages[-1] and "screenshots.interval_s" in tray.messages[-1]
    write(config, base + "\n[broken\n")
    assert app.check_config() is False
    assert "sintaxis TOML" in tray.messages[-1]
    app.stop()


def test_missing_or_empty_config_keeps_previous_settings(tmp_path):
    app, config, base, tray = make_app(tmp_path)
    first = app.collector
    write(config, base.replace("interval_s = 30\n", "interval_s = 60\n", 1))
    assert app.check_config() is True
    current = app.collector
    # Truncated by an editor mid-save: the defaults (no exclusions) must not be applied.
    write(config, "")
    assert app.check_config() is False
    assert app.collector is current and not current.stopped
    assert "vacío" in tray.messages[-1]
    config.unlink()
    assert app.check_config() is False
    assert app.collector is current
    # Once the file is back, the next change reloads normally.
    write(config, base)
    assert app.check_config() is True
    assert app.collector.settings.screenshots.interval_s == 30
    assert first.stopped
    app.stop()


def test_data_dir_change_requires_restart(tmp_path):
    app, config, base, tray = make_app(tmp_path)
    write(config, base.replace((tmp_path / "data").as_posix(), (tmp_path / "other").as_posix()))
    assert app.check_config() is False
    assert "requiere reiniciar" in tray.messages[-1]
    app.stop()


def test_reload_clears_audio_status_and_preserves_timed_pause(tmp_path):
    app, config, base, tray = make_app(tmp_path)
    app.pause_for(900)
    assert tray.messages[-1] == "Captura en pausa durante 15 minutos."
    write(config, base.replace("interval_s = 30\n", "interval_s = 45\n", 1))
    assert app.check_config() is True
    assert None in tray.audio_statuses
    assert app.collector.paused is True
    assert app.collector.paused_for and abs(app.collector.paused_for[-1] - 900) < 1
    app.resume()
    assert tray.messages[-1] == "Captura reanudada."
    app.export_now()
    assert app.collector.exported == 1
    assert tray.messages[-1] == "Markdown exportado."
    app.stop()


def test_ocr_available_skipped_when_disabled_and_rechecked_on_enable(tmp_path, monkeypatch):
    from memorylog.collector.app import build_collector_factory
    from memorylog.db.store import Store

    calls = []
    installed = []

    def fake_langs():
        calls.append(1)
        return installed

    monkeypatch.setattr("memorylog.ocr.engine.available_languages", fake_langs)

    config = tmp_path / "config.toml"
    tray = FakeTray()
    factory = build_collector_factory(config, tray)

    # Disabled OCR -> no check, no warning toast
    s_off = load_settings(config, create=True)
    s_off.storage.data_dir = tmp_path / "data"
    s_off.paths.ensure()
    s_off.ocr.enabled = False
    s_off.audio.enabled = False
    store = Store(s_off.paths.db)
    c1 = factory(s_off, store, False)
    assert c1.ocr is None and calls == [] and tray.messages == []
    assert tray.audio_statuses[-1] is None

    # Enabled OCR with no language packs -> checks and warns once
    s_on = s_off.model_copy(deep=True)
    s_on.ocr.enabled = True
    c2 = factory(s_on, store, False)
    assert c2.ocr is None and len(calls) == 1 and len(tray.messages) == 1

    # Language pack installed later -> re-checked on reload and enabled
    installed.append("es-ES")
    c3 = factory(s_on, store, False)
    assert c3.ocr is not None and len(calls) == 2
    store.close()


def test_tray_icons_tooltip_limit_and_menu_structure():
    from memorylog.collector.tray import MAX_TOOLTIP_LEN, Tray, format_tooltip, make_icon

    # Distinct icons: green (recording), purple (meeting), gray (paused)
    green = make_icon(False, meeting=False).getpixel((6, 32))
    purple = make_icon(False, meeting=True).getpixel((6, 32))
    gray = make_icon(True, meeting=True).getpixel((6, 32))
    assert green != purple and green != gray and purple != gray

    # Tooltip includes meeting badge and enforces Windows 127-char limit
    assert "reunión" in format_tooltip(False, meeting=True)
    assert "reunión" not in format_tooltip(True, meeting=True)
    long_tip = format_tooltip(False, meeting=True, audio_status="x" * 200)
    assert len(long_tip) == MAX_TOOLTIP_LEN and long_tip.endswith("…")

    # Menu defaults, timed pause submenu, and autostart checkbox
    autostart_on = [False]

    def flip_autostart() -> bool:
        autostart_on[0] = not autostart_on[0]
        return autostart_on[0]

    tray = Tray(
        is_paused=lambda: False,
        toggle_pause=lambda: None,
        export_now=lambda: None,
        open_ui=lambda: None,
        data_dir=".",
        config_path="config.toml",
        on_quit=lambda: None,
        is_autostart=lambda: autostart_on[0],
        toggle_autostart=flip_autostart,
    )
    items = list(tray.icon.menu.items)
    ui_item = next(i for i in items if i.text == "Abrir interfaz")
    assert ui_item.default is True
    pause_item = next(i for i in items if i.text == "Pausar")
    assert [sub.text for sub in pause_item.submenu.items] == [
        "15 minutos",
        "30 minutos",
        "1 hora",
        "Hasta reanudar",
    ]
    auto_item = next(i for i in items if i.text == "Arrancar con Windows")
    assert auto_item.checked is False
    tray._on_toggle_autostart()
    assert autostart_on[0] is True and auto_item.checked is True


def test_granular_reload_hotswaps_and_restarts_only_changed_subsystems(tmp_path):
    import sqlite3

    from conftest import T0, FakeGrabber, FakeProbe, fg

    from memorylog.audio.meeting import MeetingDetector
    from memorylog.collector.daemon import Collector
    from memorylog.config import AudioConfig

    config = tmp_path / "config.toml"
    base = DEFAULT_CONFIG_TOML.replace(
        '# data_dir = "D:/memorylog"', f"data_dir = '{(tmp_path / 'data').as_posix()}'"
    )
    config.write_text(base, encoding="utf-8")
    settings = load_settings(config, create=False)
    settings.paths.ensure()

    probe = FakeProbe()
    probe.fg = fg("code.exe", "notes.md", hwnd=1)
    users = ["msteams_8wekyb3d8bbwe"]
    tray = FakeTray()

    audio_events: list[str] = []
    ocr_builds: list[str] = []
    hotkey_events: list[tuple[str, str]] = []

    class SpyAudio:
        def __init__(self, threads: int):
            self.threads = threads

        def start(self):
            audio_events.append(f"start:{self.threads}")

        def stop(self):
            audio_events.append(f"stop:{self.threads}")

    class SpyHotkey:
        def __init__(self, spec, _on_press, _on_err):
            self.spec = spec

        def start(self):
            hotkey_events.append(("start", self.spec))

        def stop(self):
            hotkey_events.append(("stop", self.spec))

    class FakeOcrEngine:
        def recognize(self, _data):
            return "texto"

        def close(self):
            pass

    def build_ocr(s):
        if not s.ocr.enabled:
            return None
        ocr_builds.append(s.ocr.language)
        return FakeOcrEngine

    def build_audio(s, _c):
        if not s.audio.enabled:
            return None
        return SpyAudio(s.audio.cpu_threads)

    def make_collector(s, store, paused):
        c = Collector(
            s,
            store,
            probe,
            FakeGrabber,
            clock=lambda: T0,
            ocr_factory=build_ocr(s),
            paused=paused,
            meetings=MeetingDetector(
                AudioConfig(), mic_users=lambda: list(users), window_titles=lambda _: []
            ),
        )
        c._build_audio = build_audio
        c._build_ocr = build_ocr
        c.audio = build_audio(s, c)
        return c

    app = DaemonApp(settings, config, tray, make_collector, hotkey_factory=SpyHotkey)
    app.start(watch_config=False)
    collector = app.collector
    assert collector is not None
    collector.sample_once(T0)
    session_id = collector.sessionizer.current_id
    meeting_id = collector._meeting_id
    initial_ocr = collector.ocr
    assert session_id is not None and meeting_id is not None and initial_ocr is not None
    assert audio_events == ["start:2"]
    assert hotkey_events == [("start", "ctrl+alt+shift+p")]

    # 1. Hot-swap screenshots & title_patterns -> ZERO restarts, session/meeting stay open
    updated = base.replace("interval_s = 30\n", "interval_s = 45\n", 1).replace(
        "title_patterns = [", 'title_patterns = ["(?i)secreto",', 1
    )
    write(config, updated)
    assert app.check_config() is True
    assert app.collector is collector
    assert collector.settings.screenshots.interval_s == 45
    assert collector.matcher.is_excluded("chrome.exe", "Mi Secreto")
    assert collector.sessionizer.current_id == session_id
    assert collector._meeting_id == meeting_id
    assert collector.ocr is initial_ocr
    assert audio_events == ["start:2"]
    assert hotkey_events == [("start", "ctrl+alt+shift+p")]

    # 2. Change audio.cpu_threads -> ONLY audio restarts; OCR, hotkey, session, meeting preserved
    updated = updated.replace("cpu_threads = 2", "cpu_threads = 6", 1)
    write(config, updated)
    assert app.check_config() is True
    assert audio_events == ["start:2", "stop:2", "start:6"]
    assert collector.ocr is initial_ocr
    assert collector.sessionizer.current_id == session_id
    assert collector._meeting_id == meeting_id
    assert hotkey_events == [("start", "ctrl+alt+shift+p")]

    # 3. Disable OCR -> ONLY OCR stops; audio & hotkey untouched
    updated = updated.replace("[ocr]\nenabled = true", "[ocr]\nenabled = false", 1)
    write(config, updated)
    assert app.check_config() is True
    assert collector.ocr is None
    assert audio_events == ["start:2", "stop:2", "start:6"]
    assert hotkey_events == [("start", "ctrl+alt+shift+p")]

    # 4. Re-enable OCR -> ONLY OCR restarts
    updated = updated.replace("[ocr]\nenabled = false", "[ocr]\nenabled = true", 1)
    write(config, updated)
    assert app.check_config() is True
    assert collector.ocr is not None and collector.ocr is not initial_ocr
    assert len(ocr_builds) == 2

    # 5. Change hotkey -> ONLY hotkey restarts
    updated = updated.replace('pause = "ctrl+alt+shift+p"', 'pause = "ctrl+alt+shift+o"', 1)
    write(config, updated)
    assert app.check_config() is True
    assert hotkey_events == [
        ("start", "ctrl+alt+shift+p"),
        ("stop", "ctrl+alt+shift+p"),
        ("start", "ctrl+alt+shift+o"),
    ]

    # 6. Exclude active meeting process -> restarts audio and immediately closes active meeting
    updated = updated.replace("processes = [", 'processes = ["ms-teams.exe",', 1)
    write(config, updated)
    assert app.check_config() is True
    assert audio_events == ["start:2", "stop:2", "start:6", "stop:6", "start:6"]
    assert collector._meeting_id is None
    conn = sqlite3.connect(app.store.db_path)
    assert conn.execute("SELECT closed FROM meetings WHERE id = ?", (meeting_id,)).fetchone() == (
        1,
    )
    conn.close()
    app.stop()


def test_daemon_supervises_always_on_ui(tmp_path):
    class SpyUi:
        def __init__(self):
            self.events = []

        def tick(self, settings, force=False):
            self.events.append(("tick", force))

        def apply(self, old, new):
            self.events.append(("apply", old.ui.port, new.ui.port))

        def shutdown(self, settings):
            self.events.append(("shutdown", settings.ui.always_on))

    config = tmp_path / "config.toml"
    base = DEFAULT_CONFIG_TOML.replace(
        '# data_dir = "D:/memorylog"', f"data_dir = '{(tmp_path / 'data').as_posix()}'"
    ).replace("[audio]\nenabled = true", "[audio]\nenabled = false")
    config.write_text(base, encoding="utf-8")
    settings = load_settings(config, create=False)
    settings.paths.ensure()
    ui = SpyUi()
    app = DaemonApp(
        settings,
        config,
        FakeTray(),
        lambda s, store, paused: FakeCollector(s, paused),
        ui_supervisor=ui,
    )
    app.start(watch_config=False)
    assert ui.events == [("tick", True)]
    write(config, base.replace("port = 80 ", "port = 8765 ", 1))
    assert app.check_config() is True
    assert ui.events[-1] == ("apply", 80, 8765)
    app.stop()
    assert ui.events[-1] == ("shutdown", True)
