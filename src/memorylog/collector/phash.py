"""Perceptual hash (pHash), equivalent to imagehash.phash without scipy.

Grayscale 32x32 -> 2D DCT-II -> top-left 8x8 low frequencies -> bit per
coefficient above the median.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

_N = 32
_HASH = 8
_k = np.arange(_N).reshape(-1, 1)
_n = np.arange(_N).reshape(1, -1)
_DCT = np.cos(np.pi * (2 * _n + 1) * _k / (2 * _N))


def phash(img: Image.Image) -> int:
    gray = img.convert("L").resize((_N, _N), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    dct = _DCT @ pixels @ _DCT.T
    low = dct[:_HASH, :_HASH]
    bits = (low > np.median(low)).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def to_hex(h: int) -> str:
    return f"{h:016x}"


def from_hex(s: str) -> int:
    return int(s, 16)
