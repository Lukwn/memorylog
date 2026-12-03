"""Background OCR of new screenshots (runs as a low-priority daemon thread)."""

from __future__ import annotations

import ctypes
import io
import logging
import queue
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from memorylog.config import OcrConfig
from memorylog.logging_setup import describe_error
from memorylog.ocr.engine import OcrEngine

log = logging.getLogger(__name__)

_THREAD_PRIORITY_BELOW_NORMAL = -1
_QUEUE_SIZE = 10  # full-resolution images waiting in memory (~6 MB each)
_DEDUP_HISTORY = 6  # recent unique OCR texts remembered per monitor (alt-tab LRU)
_MIN_OCR_WIDTH = 2560  # stored 1280 px screenshots are enlarged x2 before OCR


class _EngineUnavailable(Exception):
    pass


def _load_file_for_ocr(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img.load()
        return upscale_for_ocr(img.copy())


def _is_noise_line(line: str) -> bool:
    """True for 1-3 char symbol/punctuation-only OCR artifacts (borders, bullets, icons).

    Conservative: any line containing at least one letter or digit (e.g. 'c', 'OK',
    'Sí', '42', '5€') is always kept.
    """
    return len(line) <= 3 and not any(ch.isalnum() for ch in line)


def normalise(text: str, max_chars: int) -> str:
    lines = [" ".join(line.split()) for line in text.splitlines()]
    cleaned = [line for line in lines if line and not _is_noise_line(line)]
    return "\n".join(cleaned)[:max_chars]


def similarity(a: str, b: str) -> float:
    """Jaccard similarity of the sets of lines.

    Robust to a changing clock or counter (one line differs), while two
    different pages of prose share almost no lines.
    """
    la, lb = set(a.splitlines()), set(b.splitlines())
    if not la and not lb:
        return 1.0
    return len(la & lb) / len(la | lb)


def encode_for_ocr(img: Image.Image) -> bytes:
    """Lossless encoding for engines that accept encoded image bytes (BMP)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "BMP")
    return buf.getvalue()


def image_to_bgra(img: Image.Image) -> tuple[int, int, bytes]:
    """Raw 32-bit BGRA pixel buffer for direct WinRT SoftwareBitmap construction."""
    rgba = img if img.mode == "RGBA" else img.convert("RGBA")
    return rgba.width, rgba.height, rgba.tobytes("raw", "BGRA")


def upscale_for_ocr(img: Image.Image) -> Image.Image:
    """Stored screenshots are downscaled; enlarging them again helps small UI text."""
    if img.width >= _MIN_OCR_WIDTH:
        return img
    factor = _MIN_OCR_WIDTH / img.width
    size = (round(img.width * factor), round(img.height * factor))
    return img.resize(size, Image.Resampling.LANCZOS)


class OcrWorker:
    """OCR of new screenshots.

    Preferred path: the capture thread hands over the full-resolution image in
    memory (`submit`), which reads small UI text far better than the stored,
    downscaled JPEG. Fallback (queue full, or after a restart): the stored file,
    upscaled.
    """

    def __init__(
        self,
        store,
        data_root: Path,
        cfg: OcrConfig,
        engine_factory: Callable[[], OcrEngine],
    ) -> None:
        self._store = store
        self._root = data_root
        self._cfg = cfg
        self._engine_factory = engine_factory
        self._engine: OcrEngine | None = None
        self._recent: dict[int, deque[str]] = {}
        self._priority_set = False
        self._queue: queue.Queue[tuple[int, int, Image.Image]] = queue.Queue(_QUEUE_SIZE)
        self._queued: set[int] = set()
        self._queued_lock = threading.Lock()
        self._wake = threading.Event()
        self._broken = False

    @property
    def broken(self) -> bool:
        """True once the OCR engine could not be created (OCR stopped until restart)."""
        return self._broken

    def submit(self, shot_id: int, monitor: int, image: Image.Image) -> None:
        """Called by the capture thread right after a screenshot is saved."""
        with self._queued_lock:
            try:
                self._queue.put_nowait((shot_id, monitor, image))
                self._queued.add(shot_id)
            except queue.Full:
                pass  # stays 'pending' in the database: OCR'd later from the file
        self._wake.set()

    def wake(self) -> None:
        """Wake a sleeping OCR loop (e.g. on shutdown)."""
        self._wake.set()

    def wait(self, timeout: float) -> bool:
        """Wait until new work is submitted, `wake()` is called, or `timeout` expires."""
        return self._wake.wait(timeout)

    def close(self) -> None:
        """Release the underlying OCR engine and its resources (e.g. asyncio loop)."""
        engine = self._engine
        self._engine = None
        if engine is not None:
            close_fn = getattr(engine, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as exc:
                    log.debug("ocr engine close failed: %s", describe_error(exc))

    def _lower_priority(self) -> None:
        if self._priority_set:
            return
        self._priority_set = True
        try:
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentThread.restype = wintypes.HANDLE
            kernel32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
            kernel32.SetThreadPriority.restype = wintypes.BOOL
            kernel32.SetThreadPriority(kernel32.GetCurrentThread(), _THREAD_PRIORITY_BELOW_NORMAL)
        except (AttributeError, OSError):
            pass

    def run_once(self, batch: int = 20) -> int:
        """OCR queued images, then up to `batch` pending files. Returns how many were handled."""
        self._wake.clear()
        if self._broken:
            return 0
        try:
            return self._run(batch)
        except _EngineUnavailable:
            return 0

    def _run(self, batch: int) -> int:
        self._lower_priority()
        counts: dict[str, int] = {}

        def count(state: str) -> None:
            counts[state] = counts.get(state, 0) + 1

        while True:
            try:
                shot_id, monitor, image = self._queue.get_nowait()
            except queue.Empty:
                break
            with self._queued_lock:
                self._queued.discard(shot_id)
            if self._store.ocr_state(shot_id) != "pending":
                continue
            count(self._recognize(shot_id, monitor, lambda img=image: img))

        for shot_id, _ts, monitor, rel_path in self._store.pending_ocr(batch):
            with self._queued_lock:
                if shot_id in self._queued:
                    continue  # the full-resolution copy is on its way
            path = self._root / rel_path if rel_path else None
            if path is None or not path.is_file():
                self._store.set_ocr_result(shot_id, "missing")
                count("missing")
                continue
            count(self._recognize(shot_id, monitor, lambda p=path: _load_file_for_ocr(p)))

        if counts:
            log.info("ocr: %s", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        return sum(counts.values())

    def _recognize(self, shot_id: int, monitor: int, load_image: Callable[[], Image.Image]) -> str:
        if self._engine is None:
            try:
                self._engine = self._engine_factory()
            except Exception as exc:
                # No OCR engine (e.g. no OCR language installed): stop trying instead of
                # failing every few seconds; screenshots stay pending for a later run.
                log.warning("ocr engine unavailable, OCR stopped: %s", describe_error(exc))
                self._broken = True
                raise _EngineUnavailable from exc
        try:
            img = load_image()
            recognize_bgra = getattr(self._engine, "recognize_bgra", None)
            if callable(recognize_bgra):
                w, h, bgra = image_to_bgra(img)
                raw = recognize_bgra(w, h, bgra)
            else:
                raw = self._engine.recognize(encode_for_ocr(img))
            text = normalise(raw, self._cfg.max_chars)
        except Exception as exc:
            log.warning("ocr failed for a screenshot: %s", describe_error(exc))
            self._store.set_ocr_result(shot_id, "error")
            return "error"
        if monitor not in self._recent:
            history: deque[str] = deque(maxlen=_DEDUP_HISTORY)
            last = self._store.last_ocr_text(monitor)
            if last:
                history.append(last)
            self._recent[monitor] = history
        recent = self._recent[monitor]
        if text:
            for idx, prev in enumerate(recent):
                if similarity(text, prev) >= self._cfg.similarity:
                    # Refresh matched entry to most-recent position (LRU).
                    matched = recent[idx]
                    del recent[idx]
                    recent.append(matched)
                    self._store.set_ocr_result(shot_id, "same")
                    return "same"
        self._store.set_ocr_result(shot_id, "done", text)
        if text:
            recent.append(text)
        return "done"
