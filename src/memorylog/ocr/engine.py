"""OCR engines. The real one is Windows.Media.Ocr (built into Windows, no models)."""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol

log = logging.getLogger(__name__)


class OcrEngine(Protocol):
    def recognize(self, image_bytes: bytes) -> str:
        """Text in an encoded image (JPEG/PNG), one line per text line."""
        ...


class WindowsOcr:
    """Windows.Media.Ocr through pywinrt. Create and use it in a single thread."""

    def __init__(self, language: str = "auto") -> None:
        from winrt.windows.globalization import Language
        from winrt.windows.media.ocr import OcrEngine as WinOcrEngine

        if language == "auto":
            engine = WinOcrEngine.try_create_from_user_profile_languages()
        else:
            engine = WinOcrEngine.try_create_from_language(Language(language))
        if engine is None:
            # The profile language may have no OCR pack while another one is installed.
            installed = list(WinOcrEngine.available_recognizer_languages)
            if installed:
                engine = WinOcrEngine.try_create_from_language(installed[0])
        if engine is None:
            raise RuntimeError("OCR language not available")
        self._engine = engine
        self._loop = asyncio.new_event_loop()
        rec_lang = getattr(engine, "recognizer_language", None)
        self.language_tag: str | None = getattr(rec_lang, "language_tag", None)
        if self.language_tag:
            log.info("Windows OCR initialized (language=%s)", self.language_tag)

    def recognize(self, image_bytes: bytes) -> str:
        return self._loop.run_until_complete(self._recognize(image_bytes))

    def recognize_bgra(self, width: int, height: int, bgra: bytes) -> str:
        """Recognize text directly from raw 32-bit BGRA pixels (no BMP/BitmapDecoder)."""
        return self._loop.run_until_complete(self._recognize_bgra(width, height, bgra))

    async def _recognize_bgra(self, width: int, height: int, bgra: bytes) -> str:
        from winrt.windows.graphics.imaging import (
            BitmapAlphaMode,
            BitmapPixelFormat,
            SoftwareBitmap,
        )
        from winrt.windows.storage.streams import DataWriter

        writer = DataWriter()
        bitmap = None
        try:
            writer.write_bytes(bgra)
            buf = writer.detach_buffer()
            bitmap = SoftwareBitmap.create_copy_with_alpha_from_buffer(
                buf, BitmapPixelFormat.BGRA8, width, height, BitmapAlphaMode.IGNORE
            )
            result = await self._engine.recognize_async(bitmap)
            return "\n".join(line.text for line in result.lines)
        finally:
            for obj in (bitmap, writer):
                if obj is not None:
                    close_fn = getattr(obj, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass

    async def _recognize(self, image_bytes: bytes) -> str:
        from winrt.windows.graphics.imaging import BitmapDecoder
        from winrt.windows.storage.streams import DataWriter, InMemoryRandomAccessStream

        stream = InMemoryRandomAccessStream()
        writer = None
        bitmap = None
        try:
            writer = DataWriter(stream)
            writer.write_bytes(image_bytes)
            await writer.store_async()
            writer.detach_stream()
            stream.seek(0)
            decoder = await BitmapDecoder.create_async(stream)
            bitmap = await decoder.get_software_bitmap_async()
            result = await self._engine.recognize_async(bitmap)
            return "\n".join(line.text for line in result.lines)
        finally:
            for obj in (bitmap, writer, stream):
                if obj is not None:
                    close_fn = getattr(obj, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass

    def close(self) -> None:
        self._engine = None
        if not self._loop.is_closed():
            self._loop.close()


def available_languages() -> list[str]:
    from winrt.windows.media.ocr import OcrEngine as WinOcrEngine

    return [lang.language_tag for lang in WinOcrEngine.available_recognizer_languages]
