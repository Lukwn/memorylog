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
    "subtitulos hechos por",
    "gracias por ver el video",
    "gracias por ver",
    "gracias por vernos",
    "gracias",
    "muchas gracias",
    "hasta luego",
    "hasta pronto",
    "hasta la proxima",
    "nos vemos",
    "suscribete",
    "suscribete al canal",
    "musica",
    "musica de fondo",
    "risas",
    "aplausos",
    "silencio",
    "sonido de fondo",
    "sonido de teclado",
    "transcripcion",
    "continuara",
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "you",
    "thank you",
    "music",
    "applause",
    "laughter",
    "silence",
    "sigh",
    "cough",
    # German subtitle credits/outros Whisper invents on noise
    "und dann bis zum nachsten mal",
    "bis zum nachsten mal",
    "untertitel im auftrag des zdf",
    "untertitel im auftrag des zdf 2017",
    "untertitelung des zdf",
    "vielen dank",
    "vielen dank furs zuschauen",
}

# Purely bracketed/parenthesized/musical-note stage directions like "[Música]" or "(risas)".
_BRACKETED_TAG = re.compile(r"^\s*(?:[\[\(][^\]\)]{1,40}[\]\)]|♪[^♪]*♪)\s*$")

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

# Standalone no-speech probability ceiling (catches high-logprob hallucinations on silence).
_MAX_NO_SPEECH_PROB = 0.85

# A very short segment (a word or two) with this little confidence is far more
# often noise than a real "sí" or "vale".
_SHORT_WORDS = 2
_SHORT_MIN_LOGPROB = -0.7


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^\w ]+", "", text).strip()


def _has_phrase_loop(norm: str) -> bool:
    """Detect repetitive hallucination loops inside a segment (e.g. 'A B A B')."""
    words = norm.split()
    n = len(words)
    if n < 3:
        return False
    run = 1
    for i in range(1, n):
        run = run + 1 if words[i] == words[i - 1] else 1
        if run >= 3 and run / n >= 0.6:
            return True
    for period in range(2, min(7, n // 2 + 1)):
        if n % period == 0 and words == words[:period] * (n // period):
            return True
        if n >= 3 * period:
            for start in range(0, n - 3 * period + 1):
                phrase = words[start : start + period]
                if (
                    words[start + period : start + 2 * period] == phrase
                    and words[start + 2 * period : start + 3 * period] == phrase
                ):
                    return True
    return False


def keep_segment(seg: SegmentResult, min_confidence: float = 0.0) -> bool:
    text = seg.text.strip()
    if not text or _BRACKETED_TAG.match(text):
        return False
    if seg.no_speech_prob > _MAX_NO_SPEECH_PROB:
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
    if _has_phrase_loop(norm):
        return False
    return not (len(norm.split()) <= _SHORT_WORDS and seg.avg_logprob < _SHORT_MIN_LOGPROB)


def filter_segments(
    segments: list[SegmentResult], min_confidence: float = 0.0
) -> list[SegmentResult]:
    """keep_segment, plus drop 1-period ('A', 'A') and 2-period ('A', 'B', 'A', 'B') repeats."""
    out: list[SegmentResult] = []
    norms: list[str] = []
    for seg in segments:
        if not keep_segment(seg, min_confidence):
            continue
        norm = normalise(seg.text)
        if norms and norms[-1] == norm:
            continue
        if len(norms) >= 3 and norms[-2] == norm and norms[-3] == norms[-1]:
            continue
        out.append(seg)
        norms.append(norm)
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
