"""Screenshot capture with resize, JPEG compression and perceptual dedup."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from PIL import Image

from memorylog.collector.phash import from_hex, hamming, phash, to_hex
from memorylog.collector.probe import Rect
from memorylog.config import ScreenshotConfig
from memorylog.logging_setup import describe_error
from memorylog.timeutil import to_local

log = logging.getLogger(__name__)


class ScreenGrabber(Protocol):
    def monitors(self) -> list[Rect]:
        """Physical monitors; index i in this list is monitor number i + 1."""
        ...

    def grab(self, monitor: int) -> Image.Image: ...


class MssGrabber:
    """mss-based grabber. mss handles are per-thread: create it in the capture thread."""

    def __init__(self) -> None:
        import mss

        factory = getattr(mss, "MSS", None) or mss.mss  # mss >= 10 renamed mss.mss to MSS
        self._sct = factory()

    def monitors(self) -> list[Rect]:
        return [Rect(m["left"], m["top"], m["width"], m["height"]) for m in self._sct.monitors[1:]]

    def grab(self, monitor: int) -> Image.Image:
        shot = self._sct.grab(self._sct.monitors[monitor])
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

    def close(self) -> None:
        self._sct.close()


def _intersection_area(a: Rect, b: Rect) -> int:
    x = min(a.left + a.width, b.left + b.width) - max(a.left, b.left)
    y = min(a.top + a.height, b.top + b.height) - max(a.top, b.top)
    return x * y if x > 0 and y > 0 else 0


def pick_monitor(monitors: list[Rect], window_monitor: Rect | None) -> int:
    if not monitors:
        return 0
    if window_monitor is not None:
        for i, m in enumerate(monitors, start=1):
            if (m.left, m.top) == (window_monitor.left, window_monitor.top):
                return i
        best_idx = 0
        best_area = 0
        for i, m in enumerate(monitors, start=1):
            area = _intersection_area(m, window_monitor)
            if area > best_area:
                best_area = area
                best_idx = i
        if best_idx:
            return best_idx
    return 1


def resize(img: Image.Image, max_width: int) -> Image.Image:
    if img.width <= max_width:
        return img
    height = round(img.height * max_width / img.width)
    return img.resize((max_width, height), Image.Resampling.LANCZOS)


class ScreenshotWriter:
    """Hashes, dedups and saves grabbed images. One instance per capture thread."""

    def __init__(
        self,
        store,
        data_root: Path,
        cfg: ScreenshotConfig,
        ocr_pending: bool = False,
        on_saved: Callable[[int, int, Image.Image], None] | None = None,
    ) -> None:
        self._store = store
        self._root = data_root
        self._cfg = cfg
        self._ocr_pending = ocr_pending
        self._on_saved = on_saved
        self._last: dict[int, int] = {m: from_hex(h) for m, h in store.last_phashes().items()}

    def update_config(
        self,
        cfg: ScreenshotConfig,
        *,
        ocr_pending: bool | None = None,
        on_saved: Callable[[int, int, Image.Image], None] | None = None,
        update_ocr: bool = False,
    ) -> None:
        """Hot-swap screenshot settings (and optionally OCR callback) without losing pHashes."""
        self._cfg = cfg
        if update_ocr:
            if ocr_pending is not None:
                self._ocr_pending = ocr_pending
            self._on_saved = on_saved

    def save(self, img: Image.Image, monitor: int, ts: int, session_id: int | None) -> Path | None:
        full = img  # the original resolution goes to OCR; the stored copy is downscaled
        img = resize(img, self._cfg.max_width)
        h = phash(img)
        prev = self._last.get(monitor)
        if prev is not None and hamming(h, prev) <= self._cfg.phash_threshold:
            return None
        local = to_local(ts)
        day_dir = Path("screenshots") / f"{local:%Y-%m-%d}"
        rel = day_dir / f"{local:%H%M%S}_m{monitor}.jpg"
        n = 1
        while (self._root / rel).exists():
            rel = day_dir / f"{local:%H%M%S}_m{monitor}_{n}.jpg"
            n += 1
        dest = self._root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        img.save(tmp, "JPEG", quality=self._cfg.jpeg_quality, optimize=True)
        os.replace(tmp, dest)
        shot_id = self._store.add_screenshot(
            ts, monitor, rel.as_posix(), to_hex(h), session_id, ocr_pending=self._ocr_pending
        )
        self._last[monitor] = h
        if self._on_saved is not None:
            self._on_saved(shot_id, monitor, full)
        return dest


def capture_monitors(
    grabber: ScreenGrabber,
    writer: ScreenshotWriter,
    monitors: list[int],
    ts: int,
    session_id: int | None,
    still_valid: Callable[[], bool],
    allowed_monitors_after: Callable[[], set[int]] | None = None,
) -> int:
    """Grab every monitor, re-check `still_valid`, then save.

    The re-check after grabbing closes the race where an excluded window comes
    to the foreground (or appears on another monitor) between the pre-check and
    the grab. A failing monitor is logged and skipped.
    """
    images: dict[int, Image.Image] = {}
    for m in monitors:
        try:
            images[m] = grabber.grab(m)
        except Exception as exc:
            log.warning("screenshot grab failed on monitor %d: %s", m, describe_error(exc))
    if not images or not still_valid():
        return 0
    allowed = allowed_monitors_after() if allowed_monitors_after is not None else None
    saved = 0
    for m, img in images.items():
        if allowed is not None and m not in allowed:
            continue
        try:
            if writer.save(img, m, ts, session_id) is not None:
                saved += 1
        except Exception as exc:
            log.warning("screenshot save failed on monitor %d: %s", m, describe_error(exc))
    return saved
