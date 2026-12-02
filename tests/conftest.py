from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image

from memorylog.collector.probe import Foreground, Rect
from memorylog.config import Settings
from memorylog.db.store import Store


def local_ms(*args: int) -> int:
    """Epoch ms for a local wall-clock time, e.g. local_ms(2026, 9, 30, 9, 0)."""
    return int(datetime(*args).astimezone().timestamp() * 1000)


T0 = local_ms(2026, 9, 30, 9, 0)
MIN = 60_000


def fg(process: str, title: str, hwnd: int = 100) -> Foreground:
    return Foreground(hwnd=hwnd, pid=1, process_name=process, exe_path=f"C:/{process}", title=title)


class FakeProbe:
    def __init__(self) -> None:
        self.fg: Foreground | None = None
        self.idle = 0.0
        self.locked = False
        self.rect: Rect | None = Rect(0, 0, 1920, 1080)
        self.window: tuple[int, int, int, int] | None = (0, 0, 1000, 800)
        self.calls = 0

    def foreground(self) -> Foreground | None:
        self.calls += 1
        return self.fg

    def idle_seconds(self) -> float:
        return self.idle

    def is_locked(self) -> bool:
        return self.locked

    def monitor_rect(self, hwnd: int) -> Rect | None:
        return self.rect

    def window_rect(self, hwnd: int) -> tuple[int, int, int, int] | None:
        return self.window


def noise_image(seed: int, size: tuple[int, int] = (800, 600)) -> Image.Image:
    import numpy as np

    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.BICUBIC)


class FakeGrabber:
    def __init__(self) -> None:
        self.rects = [Rect(0, 0, 1920, 1080), Rect(1920, 0, 1920, 1080)]
        self.image = noise_image(1)
        self.fail_monitors: set[int] = set()
        self.grabs: list[int] = []

    def monitors(self) -> list[Rect]:
        return self.rects

    def grab(self, monitor: int) -> Image.Image:
        self.grabs.append(monitor)
        if monitor in self.fail_monitors:
            raise OSError("boom")
        return self.image


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(storage={"data_dir": tmp_path / "data"})


@pytest.fixture
def store(settings: Settings):
    settings.paths.ensure()
    s = Store(settings.paths.db)
    yield s
    s.close()
