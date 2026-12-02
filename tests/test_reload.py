import os

from memorylog.collector.app import DaemonApp
from memorylog.config import DEFAULT_CONFIG_TOML, load_settings


class FakeTray:
    def __init__(self):
        self.messages = []
        self.refreshed = 0

    def notify(self, msg):
        self.messages.append(msg)

    def refresh(self):
        self.refreshed += 1

    def set_audio_status(self, status):
        pass


class FakeCollector:
    def __init__(self, settings, paused):
        self.settings = settings
        self.paused = paused
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def toggle_pause(self):
        self.paused = not self.paused

    def export_now(self):
        pass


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


def test_data_dir_change_requires_restart(tmp_path):
    app, config, base, tray = make_app(tmp_path)
    write(config, base.replace((tmp_path / "data").as_posix(), (tmp_path / "other").as_posix()))
    assert app.check_config() is False
    assert "requiere reiniciar" in tray.messages[-1]
    app.stop()
