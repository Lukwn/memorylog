import pytest

from memorylog.audio.capture import AudioPipeline, DeviceChanged
from memorylog.audio.process_loopback import (
    IdleSilenceSource,
    SystemLoopbackController,
    resolve_target_pids,
)
from memorylog.audio.spool import Spool
from memorylog.config import AudioConfig


class FakeSource:
    rate = 16000

    def __init__(self, label: str):
        self.label = label
        self.closed = False

    def read(self, timeout: float):
        return None

    def read_nowait(self):
        return None

    def close(self):
        self.closed = True


def test_resolve_target_pids_collapses_process_trees():
    procs = [
        {"pid": 100, "ppid": 1, "name": "Discord.exe"},
        {"pid": 101, "ppid": 100, "name": "Discord.exe"},
        {"pid": 102, "ppid": 100, "name": "Discord.exe"},
        {"pid": 200, "ppid": 1, "name": "League of Legends.exe"},
        {"pid": 300, "ppid": 1, "name": "chrome.exe"},
    ]
    assert resolve_target_pids(["discord"], proc_iter=lambda: procs) == [100]
    assert resolve_target_pids(
        ["league of legends.exe", "discord.exe"], proc_iter=lambda: procs
    ) == [
        100,
        200,
    ]
    assert resolve_target_pids(["teams.exe"], proc_iter=lambda: procs) == []


def test_controller_modes_and_fallbacks():
    opened = []

    def fallback_open(kind: str):
        opened.append(("fallback", kind))
        return FakeSource("fallback")

    def proc_factory(pid: int, *, exclude: bool):
        opened.append(("proc", pid, exclude))
        return FakeSource(f"pid-{pid}")

    # mode=all bypasses process loopback even if processes specified
    c_all = SystemLoopbackController(
        "all",
        ["Discord.exe"],
        resolver=lambda _: [42],
        process_source_factory=proc_factory,
        supported_fn=lambda: True,
    )
    assert c_all.target_key() == ("all",)
    assert c_all.open_source(fallback_open).label == "fallback"

    # mode=exclude when target is absent -> standard system loopback
    c_ex_idle = SystemLoopbackController(
        "exclude",
        ["League of Legends.exe"],
        resolver=lambda _: [],
        process_source_factory=proc_factory,
        supported_fn=lambda: True,
    )
    assert c_ex_idle.target_key() == ("exclude", None)
    assert c_ex_idle.open_source(fallback_open).label == "fallback"

    # mode=exclude when target is running -> uses process loopback exclude=True
    c_ex = SystemLoopbackController(
        "exclude",
        ["League of Legends.exe"],
        resolver=lambda _: [777],
        process_source_factory=proc_factory,
        supported_fn=lambda: True,
    )
    assert c_ex.target_key() == ("exclude", 777)
    assert c_ex.open_source(fallback_open).label == "pid-777"

    # mode=include when target absent -> IdleSilenceSource
    c_inc_idle = SystemLoopbackController(
        "include",
        ["Discord.exe"],
        resolver=lambda _: [],
        process_source_factory=proc_factory,
        supported_fn=lambda: True,
    )
    assert isinstance(c_inc_idle.open_source(fallback_open), IdleSilenceSource)

    # mode=exclude falls back cleanly if COM activation raises
    def broken_factory(pid: int, *, exclude: bool):
        raise OSError("COM failed")

    c_broken = SystemLoopbackController(
        "exclude",
        ["League of Legends.exe"],
        resolver=lambda _: [999],
        process_source_factory=broken_factory,
        supported_fn=lambda: True,
    )
    assert c_broken.open_source(fallback_open).label == "fallback"


def test_pipeline_raises_device_changed_when_target_pid_changes(tmp_path):
    now = [1000]
    target = [("exclude", None)]
    ctrl = SystemLoopbackController(
        "exclude",
        ["League of Legends.exe"],
        resolver=lambda _: [555] if target[0][1] else [],
        process_source_factory=lambda pid, exclude=True: FakeSource(f"pid-{pid}"),
        supported_fn=lambda: True,
    )
    pipe = AudioPipeline(
        "system",
        AudioConfig(),
        Spool(tmp_path),
        lambda _k: FakeSource("sys"),
        lambda: True,
        device_id=lambda _k: "ep-1",
        clock=lambda: now[0],
        source_opener=ctrl.open_source,
        target_id=ctrl.target_key,
    )
    pipe.open()
    assert pipe._source.label == "sys"
    now[0] += 6000
    pipe.step(0.01)  # unchanged target -> no error

    src = pipe._source
    # Target starts running -> target_key changes -> DeviceChanged triggers reopen
    target[0] = ("exclude", 555)
    now[0] += 6000
    with pytest.raises(DeviceChanged):
        pipe.step(0.01)
    pipe.close()
    assert pipe._source is None and src.closed is True
