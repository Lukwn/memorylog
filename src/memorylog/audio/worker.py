"""Transcription worker: a low-priority subprocess that drains the spool.

It loads the model lazily, writes one `<key>.result.json` per chunk and exits
after `worker_idle_exit_s` without work, releasing the model's memory. It never
touches the database: the daemon ingests the results.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import numpy as np

from memorylog.audio.spool import ChunkResult, SegmentResult, Spool
from memorylog.config import AudioConfig
from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

Transcriber = Callable[[np.ndarray], ChunkResult]


def pick_language(
    detected: str,
    probs: list[tuple[str, float]] | None,
    allowed: list[str],
    min_prob: float = 0.0,
) -> str:
    """Language to transcribe with.

    The detected one if allowed, else the most probable allowed one; but a
    language other than the first (preferred) one needs `min_prob`, because
    noisy, far-away speech is often misdetected (e.g. Spanish as English).
    """
    if not allowed:
        return detected
    table = dict(probs or [])
    chosen = (
        detected if detected in allowed else max(allowed, key=lambda lang: table.get(lang, 0.0))
    )
    if chosen != allowed[0] and table.get(chosen, 0.0) < min_prob:
        return allowed[0]
    return chosen


def whisper_transcriber(model, cfg: AudioConfig) -> Transcriber:
    language = None if cfg.language == "auto" else cfg.language
    allowed = [lang.strip().lower() for lang in cfg.languages if lang.strip()]
    # Hint phrases for names and acronyms; faster-whisper caps them to ~223 tokens.
    hotwords = ", ".join(t.strip() for t in cfg.vocabulary if t.strip()) or None
    options = {
        "beam_size": cfg.beam_size,
        "vad_filter": True,
        "condition_on_previous_text": False,
        "hotwords": hotwords,
    }

    def transcribe(samples: np.ndarray) -> ChunkResult:
        # Language detection runs eagerly; segments are decoded lazily, so a
        # disallowed language (Whisper's typical hallucinations in German, etc.)
        # can be corrected before any decoding work is done.
        segments, info = model.transcribe(samples, language=language, **options)
        if language is None and allowed:
            chosen = pick_language(
                info.language, info.all_language_probs, allowed, cfg.language_min_prob
            )
            if chosen != info.language:
                segments, info = model.transcribe(samples, language=chosen, **options)
        out = [
            SegmentResult(
                start_s=s.start,
                end_s=s.end,
                text=s.text.strip(),
                avg_logprob=s.avg_logprob,
                no_speech_prob=s.no_speech_prob,
                compression_ratio=s.compression_ratio,
            )
            for s in segments
        ]
        return ChunkResult(
            key="",
            language=info.language,
            language_probability=round(info.language_probability, 3),
            duration_s=round(info.duration, 2),
            segments=out,
        )

    return transcribe


def drain(spool: Spool, transcribe: Transcriber) -> int:
    """Transcribe every pending chunk once. Returns how many were processed."""
    done = 0
    for key in spool.pending_keys():
        try:
            samples = spool.read_samples(key)
            t0 = time.perf_counter()
            result = transcribe(samples)
            result.key = key
            spool.write_result(result)
            done += 1
            log.info(
                "chunk transcribed: %.1fs audio in %.1fs, %d segments",
                samples.size / 16000,
                time.perf_counter() - t0,
                len(result.segments),
            )
        except Exception as exc:
            log.error("transcription failed for a chunk: %s", describe_error(exc))
            # Leave an empty result so a broken chunk is not retried forever.
            spool.write_result(ChunkResult(key, None, None, 0.0, []))
    return done


def run_worker(
    spool: Spool,
    transcriber_factory: Callable[[], Transcriber],
    idle_exit_s: float,
    poll_s: float = 2.0,
) -> int:
    transcribe: Transcriber | None = None
    total = 0
    idle_since = time.monotonic()
    while True:
        if spool.pending_count():
            if transcribe is None:
                t0 = time.perf_counter()
                transcribe = transcriber_factory()
                log.info("model loaded in %.1fs", time.perf_counter() - t0)
            total += drain(spool, transcribe)
            idle_since = time.monotonic()
        elif time.monotonic() - idle_since >= idle_exit_s:
            log.info("worker idle, exiting after %d chunks", total)
            return total
        else:
            time.sleep(poll_s)


def set_low_priority() -> None:
    try:
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
