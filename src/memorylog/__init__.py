"""Local Windows activity logger."""

from __future__ import annotations

import os
import sys

__version__ = "0.1.0"


def _preload_system_vcruntime() -> None:
    """Load the OS msvcp140.dll before any wheel-bundled copy can shadow it.

    `winrt-runtime` ships an older MSVC 2019 `msvcp140.dll` (14.29) inside its package
    directory; once loaded (e.g. by Settings OCR language discovery), Windows reuses it
    when `onnxruntime` (built with MSVC 2022 14.40+ constexpr mutex ABI) later loads,
    triggering a 0xc0000005 access violation.
    """
    if sys.platform != "win32":
        return
    import ctypes

    dll = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "msvcp140.dll")
    if os.path.isfile(dll):
        try:
            ctypes.WinDLL(dll)
        except OSError:
            pass


_preload_system_vcruntime()
