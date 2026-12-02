"""Filters for Whisper's typical false transcriptions on silence, music or noise,
and for the echo of the same speech captured by both the mic and the system."""

from __future__ import annotations

import math
import re
import unicodedata

from memorylog.audio.spool import SegmentResult

# Phrases Whisper emits on non-speech audio (normalised: lowercase, no accents/punctuation).
_BLOCKLIST = {
    "subtitulos realizados por la comunidad de amaraorg",
    "subtitulos por la comunidad de amaraorg",
    "gracias por ver el video",
    "gracias por ver",
    "gracias por vernos",
    "suscribete",
    "suscribete al canal",
    "musica",
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "you",
    "thank you",
    "music",
    "applause",
    # German subtitle credits/outros Whisper invents on noise
    "und dann bis zum nachsten mal",
    "bis zum nachsten mal",
    "untertitel im auftrag des zdf",
    "untertitel im auftrag des zdf 2017",
    "untertitelung des zdf",
    "vielen dank",
    "vielen dank furs zuschauen",
}

# Phrases that give a segment away wherever they appear in it (YouTube-style
# outros Whisper produces on noise or far-away speech).
_CONTAINS = (
    "thank you for watching",
    "thanks for watching",
    "see you in the next video",
    "end of this video",
    "end of the video",
    "please subscribe",
    "subtitulos realizados por",
    "subtitulos por la comunidad",
    "gracias por ver el video",
    "suscribete al canal",
    "untertitel",
)

# A very short segment (a word or two) with this little confidence is far more
# often noise than a real "sí" or "gracias".
_SHORT_WORDS = 2
_SHORT_MIN_LOGPROB = -0.7


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^\w ]+", "", text).strip()


def keep_segment(seg: SegmentResult, min_confidence: float = 0.0) -> bool:
    text = seg.text.strip()
    if not text:
        return False
    if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
        return False
    if seg.compression_ratio > 2.4:  # repetitive loops ("la la la la ...")
        return False
    if confidence(seg) < min_confidence:
        return False
    norm = normalise(text)
    if not norm or norm in _BLOCKLIST or any(p in norm for p in _CONTAINS):
        return False
    return not (len(norm.split()) <= _SHORT_WORDS and seg.avg_logprob < _SHORT_MIN_LOGPROB)


def filter_segments(
    segments: list[SegmentResult], min_confidence: float = 0.0
) -> list[SegmentResult]:
    """keep_segment, plus drop immediate repeats ("Gracias." "Gracias." ...)."""
    out: list[SegmentResult] = []
    for seg in segments:
        if not keep_segment(seg, min_confidence):
            continue
        if out and normalise(out[-1].text) == normalise(seg.text):
            continue
        out.append(seg)
    return out


def confidence(seg: SegmentResult) -> float:
    return round(math.exp(min(0.0, seg.avg_logprob)), 3)


def is_echo(a: str, b: str, min_words: int = 3, threshold: float = 0.6) -> bool:
    """True if two transcripts are the same speech heard by two channels.

    Word overlap relative to the shorter text, so a segment that is part of a
    longer one on the other channel also counts.
    """
    wa, wb = set(normalise(a).split()), set(normalise(b).split())
    if min(len(wa), len(wb)) < min_words:
        return False
    return len(wa & wb) / min(len(wa), len(wb)) >= threshold
