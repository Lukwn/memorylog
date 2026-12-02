"""Background OCR of new screenshots (runs as a low-priority daemon thread)."""

from __future__ import annotations

import ctypes
import io
import logging
import queue
import threading
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from memorylog.config import OcrConfig
from memorylog.logging_setup import describe_error
from memorylog.ocr.engine import OcrEngine

log = logging.getLogger(__name__)

_THREAD_PRIORITY_BELOW_NORMAL = -1
_QUEUE_SIZE = 4  # full-resolution images waiting in memory (~6 MB each)
_MIN_OCR_WIDTH = 2560  # stored 1280 px screenshots are enlarged x2 before OCR


class _EngineUnavailable(Exception):
    pass


def _file_for_ocr(path: Path) -> bytes:
    with Image.open(path) as img:
        return encode_for_ocr(upscale_for_ocr(img))


def normalise(text: str, max_chars: int) -> str:
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)[:max_chars]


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
    """Lossless encoding for the OCR engine (BMP: fast, no compression artefacts)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "BMP")
    return buf.getvalue()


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
        self._last: dict[int, str | None] = {}
        self._priority_set = False
        self._queue: queue.Queue[tuple[int, int, Image.Image]] = queue.Queue(_QUEUE_SIZE)
        self._queued: set[int] = set()
        self._queued_lock = threading.Lock()
        self._broken = False

    def submit(self, shot_id: int, monitor: int, image: Image.Image) -> None:
        """Called by the capture thread right after a screenshot is saved."""
        with self._queued_lock:
            try:
                self._queue.put_nowait((shot_id, monitor, image))
                self._queued.add(shot_id)
            except queue.Full:
                pass  # stays 'pending' in the database: OCR'd later from the file

    def _lower_priority(self) -> None:
        if self._priority_set:
            return
        self._priority_set = True
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.SetThreadPriority(kernel32.GetCurrentThread(), _THREAD_PRIORITY_BELOW_NORMAL)
        except (AttributeError, OSError):
            pass

    def run_once(self, batch: int = 20) -> int:
        """OCR queued images, then up to `batch` pending files. Returns how many were handled."""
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
            count(self._recognize(shot_id, monitor, lambda img=image: encode_for_ocr(img)))

        for shot_id, _ts, monitor, rel_path in self._store.pending_ocr(batch):
            with self._queued_lock:
                if shot_id in self._queued:
                    continue  # the full-resolution copy is on its way
            path = self._root / rel_path if rel_path else None
            if path is None or not path.is_file():
                self._store.set_ocr_result(shot_id, "missing")
                count("missing")
                continue
            count(self._recognize(shot_id, monitor, lambda p=path: _file_for_ocr(p)))

        if counts:
            log.info("ocr: %s", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        return sum(counts.values())

    def _recognize(self, shot_id: int, monitor: int, image_bytes: Callable[[], bytes]) -> str:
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
            text = normalise(self._engine.recognize(image_bytes()), self._cfg.max_chars)
        except Exception as exc:
            log.warning("ocr failed for a screenshot: %s", describe_error(exc))
            self._store.set_ocr_result(shot_id, "error")
            return "error"
        if monitor not in self._last:
            self._last[monitor] = self._store.last_ocr_text(monitor)
        previous = self._last[monitor]
        if text and previous and similarity(text, previous) >= self._cfg.similarity:
            self._store.set_ocr_result(shot_id, "same")
            return "same"
        self._store.set_ocr_result(shot_id, "done", text)
        if text:
            self._last[monitor] = text
        return "done"
