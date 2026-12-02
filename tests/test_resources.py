from dataclasses import dataclass

import psutil

from memorylog.collector.app import DaemonApp
from memorylog.collector.resources import (
    ResourceSampler,
    ResourceSnapshot,
    format_cpu,
    format_ram,
    format_usage_menu,
    format_usage_short,
)
from memorylog.collector.tray import MAX_TOOLTIP_LEN, format_tooltip
from memorylog.config import DEFAULT_CONFIG_TOML, load_settings


@dataclass
class _MemInfo:
    rss: int


class _FakeProc:
    def __init__(
        self,
        pid: int,
        create_time: float,
        *,
        rss_mb: float,
        cmdline: list[str] | None = None,
        children: list["_FakeProc"] | None = None,
        cpu_values: list[float] | None = None,
        gone: bool = False,
    ) -> None:
        self.pid = pid
        self._create_time = create_time
        self._rss = int(rss_mb * 1024 * 1024)
        self._cmdline = cmdline or []
        self._children = children or []
        self._cpu_values = list(cpu_values or [0.0])
        self.gone = gone
        self.cpu_calls = 0

    def create_time(self) -> float:
        if self.gone:
            raise psutil.NoSuchProcess(self.pid)
        return self._create_time

    def cmdline(self) -> list[str]:
        if self.gone:
            raise psutil.NoSuchProcess(self.pid)
        return list(self._cmdline)

    def cpu_percent(self, interval=None) -> float:
        if self.gone:
            raise psutil.NoSuchProcess(self.pid)
        self.cpu_calls += 1
        if len(self._cpu_values) > 1:
            return self._cpu_values.pop(0)
        return self._cpu_values[0]

    def memory_info(self) -> _MemInfo:
        if self.gone:
            raise psutil.NoSuchProcess(self.pid)
        return _MemInfo(rss=self._rss)

    def children(self, recursive: bool = False) -> list["_FakeProc"]:
        if self.gone:
            raise psutil.NoSuchProcess(self.pid)
        if not recursive:
            return list(self._children)
        all_kids: list[_FakeProc] = []
        for c in self._children:
            all_kids.append(c)
            all_kids.extend(c.children(recursive=True))
        return all_kids


def test_formatting_helpers():
    assert format_cpu(-1.0) == "0,0 %"
    assert format_cpu(0.44) == "0,4 %"
    assert format_cpu(9.94) == "9,9 %"
    assert format_cpu(9.96) == "10 %"
    assert format_cpu(48.4) == "48 %"
    assert format_cpu(150.0) == "100 %"

    assert format_ram(124 * 1024 * 1024) == "124 MB"
    assert format_ram(1023 * 1024 * 1024) == "1023 MB"
    assert format_ram(1024 * 1024 * 1024) == "1,0 GB"
    assert format_ram(int(1.25 * 1024 * 1024 * 1024)) == "1,2 GB"

    snap = ResourceSnapshot(
        cpu_pct=48.2,
        ram_bytes=int(1.2 * 1024 * 1024 * 1024),
        audio_ram_bytes=int(1.06 * 1024 * 1024 * 1024),
        ui_ram_bytes=84 * 1024 * 1024,
    )
    assert format_usage_short(snap) == "CPU 48 % · RAM 1,2 GB"
    assert format_usage_menu(None) == "Consumo: midiendo…"
    assert format_usage_menu(snap) == "Consumo: CPU 48 % · RAM 1,2 GB (audio 1,1 GB, UI 84 MB)"
    plain = ResourceSnapshot(cpu_pct=0.4, ram_bytes=124 * 1024 * 1024)
    assert format_usage_menu(plain) == "Consumo: CPU 0,4 % · RAM 124 MB"


def test_resource_sampler_aggregates_tree_and_roles():
    audio_child = _FakeProc(
        302,
        200.0,
        rss_mb=1050,
        cmdline=["pythonw.exe", "-m", "memorylog", "audio-worker"],
        cpu_values=[999.0, 576.0],  # 576 / 12 = 48.0%
    )
    audio_launcher = _FakeProc(
        301,
        200.0,
        rss_mb=6,
        cmdline=["venv\\pythonw.exe", "-m", "memorylog", "audio-worker"],
        children=[audio_child],
        cpu_values=[50.0, 0.0],
    )
    ui_child = _FakeProc(
        402,
        300.0,
        rss_mb=78,
        cmdline=["pythonw.exe"],  # inherits UI role from launcher
        cpu_values=[12.0, 12.0],
    )
    ui_launcher = _FakeProc(
        401,
        300.0,
        rss_mb=6,
        cmdline=["venv\\pythonw.exe", "-m", "memorylog", "ui"],
        children=[ui_child],
        cpu_values=[12.0, 0.0],
    )
    root = _FakeProc(
        100,
        100.0,
        rss_mb=110,
        cmdline=["pythonw.exe", "-m", "memorylog", "daemon"],
        children=[audio_launcher, ui_launcher],
        cpu_values=[999.0, 12.0],
    )

    sampler = ResourceSampler(root_factory=lambda: root, logical_cpus=12)

    # First sample primes CPU counters (returns 0% CPU, real RAM).
    first = sampler.sample()
    assert first.cpu_pct == 0.0
    assert first.ram_bytes == (110 + 6 + 1050 + 6 + 78) * 1024 * 1024
    assert first.audio_ram_bytes == (6 + 1050) * 1024 * 1024
    assert first.ui_ram_bytes == (6 + 78) * 1024 * 1024

    # Second sample aggregates CPU across all tracked processes, normalized by 12 CPUs.
    second = sampler.sample()
    assert second.cpu_pct == (12.0 + 576.0 + 12.0) / 12.0  # 50.0%


def test_resource_sampler_handles_gone_and_recycled_pids():
    child = _FakeProc(200, 10.0, rss_mb=50, cpu_values=[0.0, 24.0])
    root = _FakeProc(100, 1.0, rss_mb=100, children=[child], cpu_values=[0.0, 12.0, 12.0])
    sampler = ResourceSampler(root_factory=lambda: root, logical_cpus=4)

    sampler.sample()
    snap2 = sampler.sample()
    assert snap2.cpu_pct == 9.0
    assert snap2.ram_bytes == 150 * 1024 * 1024

    # Child disappears mid-run -> no error, RAM drops to root only.
    child.gone = True
    snap3 = sampler.sample()
    assert snap3.ram_bytes == 100 * 1024 * 1024

    # Recycled PID with a newer create_time is treated as a fresh process (primed first).
    recycled = _FakeProc(
        200,
        999.0,
        rss_mb=40,
        cmdline=["pythonw.exe", "-m", "memorylog", "ui"],
        cpu_values=[80.0, 16.0],
    )
    root._children = [recycled]
    snap4 = sampler.sample()
    assert snap4.cpu_pct == 3.0  # only root contributed CPU on priming tick
    assert snap4.ui_ram_bytes == 40 * 1024 * 1024
    snap5 = sampler.sample()
    assert snap5.cpu_pct == (12.0 + 16.0) / 4.0


def test_format_tooltip_with_usage():
    tip = format_tooltip(
        False,
        meeting=True,
        usage_text="CPU 48 % · RAM 1,2 GB",
        audio_status="2 pendientes",
    )
    assert tip == "memorylog — grabando · reunión · CPU 48 % · RAM 1,2 GB · audio: 2 pendientes"

    long_tip = format_tooltip(
        False,
        meeting=True,
        usage_text="CPU 48 % · RAM 1,2 GB",
        audio_status="x" * 150,
    )
    assert len(long_tip) == MAX_TOOLTIP_LEN
    assert long_tip.endswith("…")


def test_daemon_app_pushes_usage_to_tray(tmp_path):
    class _Tray:
        def __init__(self):
            self.usage_calls = []

        def notify(self, msg):
            pass

        def refresh(self):
            pass

        def set_audio_status(self, status):
            pass

        def set_usage(self, tooltip_text, menu_text=None):
            self.usage_calls.append((tooltip_text, menu_text))

    class _Collector:
        paused = False

        def start(self):
            pass

        def stop(self):
            pass

    config = tmp_path / "config.toml"
    base = DEFAULT_CONFIG_TOML.replace(
        '# data_dir = "D:/memorylog"', f"data_dir = '{(tmp_path / 'data').as_posix()}'"
    ).replace("[audio]\nenabled = true", "[audio]\nenabled = false")
    config.write_text(base, encoding="utf-8")
    settings = load_settings(config, create=False)
    settings.paths.ensure()

    proc = _FakeProc(1, 10.0, rss_mb=120, cpu_values=[0.0, 24.0])
    sampler = ResourceSampler(root_factory=lambda: proc, logical_cpus=4)
    tray = _Tray()
    app = DaemonApp(
        settings,
        config,
        tray,
        lambda s, store, paused: _Collector(),
        resource_sampler=sampler,
    )
    app.start(watch_config=False)
    assert tray.usage_calls[-1] == ("CPU 0,0 % · RAM 120 MB", "Consumo: CPU 0,0 % · RAM 120 MB")
    app.sample_usage()
    assert tray.usage_calls[-1] == ("CPU 6,0 % · RAM 120 MB", "Consumo: CPU 6,0 % · RAM 120 MB")
    app.stop()
