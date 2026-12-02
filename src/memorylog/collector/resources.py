"""Process-tree CPU and RAM sampling for the system tray icon."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import psutil


@dataclass(frozen=True)
class ResourceSnapshot:
    cpu_pct: float
    ram_bytes: int
    audio_ram_bytes: int = 0
    ui_ram_bytes: int = 0


def format_cpu(cpu_pct: float) -> str:
    clamped = min(100.0, max(0.0, cpu_pct))
    if round(clamped, 1) < 10.0:
        return f"{clamped:.1f}".replace(".", ",") + " %"
    return f"{round(clamped)} %"


def format_ram(ram_bytes: int) -> str:
    mb = max(0, ram_bytes) / (1024 * 1024)
    if round(mb) < 1024:
        return f"{round(mb)} MB"
    return f"{mb / 1024:.1f}".replace(".", ",") + " GB"


def format_usage_short(snap: ResourceSnapshot) -> str:
    return f"CPU {format_cpu(snap.cpu_pct)} · RAM {format_ram(snap.ram_bytes)}"


def format_usage_menu(snap: ResourceSnapshot | None) -> str:
    if snap is None:
        return "Consumo: midiendo…"
    base = f"Consumo: {format_usage_short(snap)}"
    parts: list[str] = []
    if snap.audio_ram_bytes > 0:
        parts.append(f"audio {format_ram(snap.audio_ram_bytes)}")
    if snap.ui_ram_bytes > 0:
        parts.append(f"UI {format_ram(snap.ui_ram_bytes)}")
    if parts:
        return f"{base} ({', '.join(parts)})"
    return base


def _proc_key(proc: Any) -> tuple[int, float] | None:
    try:
        return (int(proc.pid), float(proc.create_time()))
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
        return None


def _classify_role(proc: Any, parent_role: str) -> str:
    if parent_role in ("audio", "ui"):
        return parent_role
    try:
        args = proc.cmdline()
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
        return parent_role
    tokens = [str(a).lower() for a in args]
    if "audio-worker" in tokens:
        return "audio"
    if "ui" in tokens:
        return "ui"
    return parent_role


class ResourceSampler:
    """Samples CPU % (Task-Manager normalized) and RSS across the daemon's process tree."""

    def __init__(
        self,
        root_factory: Callable[[], Any] | None = None,
        logical_cpus: int | None = None,
    ) -> None:
        self._root_factory = root_factory or (lambda: psutil.Process(os.getpid()))
        count = logical_cpus if logical_cpus is not None else (psutil.cpu_count(logical=True) or 1)
        self._logical_cpus = max(1, int(count))
        self._tracked: dict[tuple[int, float], Any] = {}
        self._roles: dict[tuple[int, float], str] = {}

    def sample(self) -> ResourceSnapshot:
        try:
            root = self._root_factory()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
            self._tracked.clear()
            self._roles.clear()
            return ResourceSnapshot(cpu_pct=0.0, ram_bytes=0)

        root_key = _proc_key(root)
        if root_key is None:
            self._tracked.clear()
            self._roles.clear()
            return ResourceSnapshot(cpu_pct=0.0, ram_bytes=0)

        seen: set[tuple[int, float]] = set()
        queue: deque[tuple[Any, str]] = deque([(root, "daemon")])
        raw_cpu = 0.0
        total_ram = 0
        audio_ram = 0
        ui_ram = 0

        while queue:
            proc, parent_role = queue.popleft()
            key = _proc_key(proc)
            if key is None or key in seen:
                continue
            seen.add(key)

            if key == root_key:
                role = "daemon"
            elif key in self._roles:
                role = self._roles[key]
            else:
                role = _classify_role(proc, parent_role)
                self._roles[key] = role

            tracked = self._tracked.get(key)
            if tracked is not None:
                try:
                    raw_cpu += float(tracked.cpu_percent(interval=None))
                    rss = int(tracked.memory_info().rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                    continue
            else:
                try:
                    proc.cpu_percent(interval=None)
                    rss = int(proc.memory_info().rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                    continue
                self._tracked[key] = proc

            total_ram += rss
            if role == "audio":
                audio_ram += rss
            elif role == "ui":
                ui_ram += rss

            try:
                children = proc.children(recursive=False)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                continue
            for child in children:
                queue.append((child, role))

        for stale in list(self._tracked):
            if stale not in seen:
                self._tracked.pop(stale, None)
                self._roles.pop(stale, None)

        cpu_pct = min(100.0, max(0.0, raw_cpu / self._logical_cpus))
        return ResourceSnapshot(
            cpu_pct=cpu_pct,
            ram_bytes=total_ram,
            audio_ram_bytes=audio_ram,
            ui_ram_bytes=ui_ram,
        )
