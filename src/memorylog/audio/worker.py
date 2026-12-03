"""Transcription worker: a low-priority subprocess that drains the spool.

It loads the model lazily, writes one `<key>.result.json` per chunk and exits
after `worker_idle_exit_s` without work, releasing the model's memory. It never
touches the database: the daemon ingests the results.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import re
import sys
import time
from collections.abc import Callable
from ctypes import wintypes
from pathlib import Path

import numpy as np

from memorylog.audio.resample import TARGET_RATE
from memorylog.audio.spool import ChunkResult, SegmentResult, Spool
from memorylog.config import AudioConfig
from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

Transcriber = Callable[[np.ndarray], ChunkResult]
VadCallable = Callable[[np.ndarray, dict], list[dict]]

_LANG_CACHE_S = 120.0
_TEMPERATURE = [0.0, 0.2]
_VAD_PARAMS = {
    "system": {
        "threshold": 0.5,
        "min_speech_duration_ms": 250,
        "min_silence_duration_ms": 500,
        "speech_pad_ms": 300,
    },
    "mic": {
        "threshold": 0.55,
        "min_speech_duration_ms": 250,
        "min_silence_duration_ms": 500,
        "speech_pad_ms": 300,
    },
}


def _silero_vad(samples: np.ndarray, params: dict) -> list[dict]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    return get_speech_timestamps(samples, VadOptions(**params), sampling_rate=TARGET_RATE)


def _collect_speech(samples: np.ndarray, speech_chunks: list[dict]) -> np.ndarray:
    parts = [samples[c["start"] : c["end"]] for c in speech_chunks if c["end"] > c["start"]]
    return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float32)


def _restore_time(ts_map, t: float, *, is_end: bool = False) -> float:
    return float(ts_map.get_original_time(t, is_end=is_end)) if ts_map is not None else t


def _build_ts_map(speech_chunks: list[dict]):
    from faster_whisper.vad import SpeechTimestampsMap

    return SpeechTimestampsMap(speech_chunks, TARGET_RATE)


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


def _slice_segment_speech(
    samples: np.ndarray,
    start_s: float,
    end_s: float,
    speech_chunks: list[dict] | None,
    min_samples: int,
) -> np.ndarray | None:
    """Extract speech-only samples overlapping [start_s, end_s], or None if too short."""
    lo = max(0, int(round(start_s * TARGET_RATE)))
    hi = min(samples.size, int(round(end_s * TARGET_RATE)))
    if hi <= lo:
        return None
    if speech_chunks is not None:
        parts = []
        for chunk in speech_chunks:
            a = max(lo, int(chunk["start"]))
            b = min(hi, int(chunk["end"]))
            if b > a:
                parts.append(samples[a:b])
        if not parts:
            return None
        joined = np.concatenate(parts, axis=0)
        return joined if joined.size >= min_samples else None
    return samples[lo:hi] if (hi - lo) >= min_samples else None


_SENTENCE_SPLIT_RX = re.compile(r"(?<=[.!?…])\s+")


def _split_multivoice_segment(
    samples: np.ndarray,
    seg: SegmentResult,
    speech_chunks: list[dict] | None,
    embedder,
    min_samples: int,
    *,
    min_split_s: float = 6.0,
    split_threshold: float = 0.45,
) -> list[SegmentResult]:
    """Split a long multi-sentence segment in two if first vs second half voice diverges."""
    dur_s = seg.end_s - seg.start_s
    if dur_s < min_split_s:
        return [seg]
    text = seg.text.strip()
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RX.split(text) if s.strip()]
    if len(sentences) < 2:
        return [seg]

    total_chars = sum(len(s) for s in sentences)
    if total_chars <= 0:
        return [seg]
    best_k = 1
    best_diff = 1.0
    acc = 0
    for idx in range(1, len(sentences)):
        acc += len(sentences[idx - 1])
        diff = abs(acc / total_chars - 0.5)
        if diff < best_diff:
            best_diff = diff
            best_k = idx

    left_text = " ".join(sentences[:best_k]).strip()
    right_text = " ".join(sentences[best_k:]).strip()
    ratio = sum(len(s) for s in sentences[:best_k]) / total_chars
    min_ratio = (min_samples / TARGET_RATE) / dur_s
    if ratio < min_ratio or (1.0 - ratio) < min_ratio:
        return [seg]
    mid_s = seg.start_s + dur_s * ratio
    left_audio = _slice_segment_speech(samples, seg.start_s, mid_s, speech_chunks, min_samples)
    right_audio = _slice_segment_speech(samples, mid_s, seg.end_s, speech_chunks, min_samples)
    if left_audio is None or right_audio is None:
        return [seg]
    v_left = embedder.embed(left_audio)
    v_right = embedder.embed(right_audio)
    if v_left is None or v_right is None:
        return [seg]
    sim = float(np.dot(v_left, v_right))
    if sim >= split_threshold:
        return [seg]
    return [
        SegmentResult(
            start_s=seg.start_s,
            end_s=mid_s,
            text=left_text,
            avg_logprob=seg.avg_logprob,
            no_speech_prob=seg.no_speech_prob,
            compression_ratio=seg.compression_ratio,
            embedding=[round(float(x), 5) for x in v_left],
        ),
        SegmentResult(
            start_s=mid_s,
            end_s=seg.end_s,
            text=right_text,
            avg_logprob=seg.avg_logprob,
            no_speech_prob=seg.no_speech_prob,
            compression_ratio=seg.compression_ratio,
            embedding=[round(float(x), 5) for x in v_right],
        ),
    ]


def whisper_transcriber(
    model,
    cfg: AudioConfig,
    *,
    vad: VadCallable | None = _silero_vad,
    embedder=None,
    min_speaker_segment_s: float = 0.8,
    clock: Callable[[], float] = time.monotonic,
) -> Transcriber:
    fixed_language = None if cfg.language == "auto" else cfg.language
    allowed = [lang.strip().lower() for lang in cfg.languages if lang.strip()]
    # Hint phrases for names and acronyms; faster-whisper caps them to ~223 tokens.
    hotwords = ", ".join(t.strip() for t in cfg.vocabulary if t.strip()) or None
    base_options = {
        "beam_size": cfg.beam_size,
        "vad_filter": False if vad is not None else True,
        "condition_on_previous_text": False,
        "temperature": _TEMPERATURE,
        "hotwords": hotwords,
    }
    # Cache high-confidence language detections per source to avoid running
    # Whisper's 32-layer encoder twice (once for detect_language, once for decode)
    # on every consecutive chunk in a meeting.
    lang_cache: dict[str, tuple[str, float, float]] = {}
    cache_min_prob = max(0.8, cfg.language_min_prob)
    min_spk_samples = max(400, int(round(min_speaker_segment_s * TARGET_RATE)))

    def transcribe(
        samples: np.ndarray,
        *,
        source: str = "system",
        chunk_ts_s: float | None = None,
    ) -> ChunkResult:
        orig_duration = round(samples.size / TARGET_RATE, 2)
        ts_map = None
        speech_chunks: list[dict] | None = None
        audio = samples

        if vad is not None:
            params = _VAD_PARAMS.get(source, _VAD_PARAMS["system"])
            speech_chunks = vad(samples, params)
            if not speech_chunks:
                return ChunkResult(
                    key="",
                    language=None,
                    language_probability=None,
                    duration_s=orig_duration,
                    segments=[],
                )
            audio = _collect_speech(samples, speech_chunks)
            if audio.size == 0:
                return ChunkResult(
                    key="",
                    language=None,
                    language_probability=None,
                    duration_s=orig_duration,
                    segments=[],
                )
            ts_map = _build_ts_map(speech_chunks)

        ref_t = chunk_ts_s if chunk_ts_s is not None else clock()
        used_cache = False
        lang_to_use = fixed_language
        det_prob: float | None = None

        if lang_to_use is None:
            cached = lang_cache.get(source)
            if cached is not None and 0.0 <= ref_t - cached[2] <= _LANG_CACHE_S:
                lang_to_use, det_prob = cached[0], cached[1]
                used_cache = True

        if lang_to_use is None and hasattr(model, "detect_language"):
            detected, prob, all_probs = model.detect_language(audio=audio)
            chosen = pick_language(detected, all_probs, allowed, cfg.language_min_prob)
            prob_map = dict(all_probs or [])
            det_prob = float(prob_map.get(chosen, prob))
            lang_to_use = chosen
            if chosen == detected and prob >= cache_min_prob:
                lang_cache[source] = (chosen, det_prob, ref_t)
            segments, info = model.transcribe(audio, language=lang_to_use, **base_options)
        else:
            segments, info = model.transcribe(audio, language=lang_to_use, **base_options)
            if lang_to_use is None and allowed:
                chosen = pick_language(
                    info.language, info.all_language_probs, allowed, cfg.language_min_prob
                )
                prob_map = dict(info.all_language_probs or [])
                det_prob = float(prob_map.get(chosen, info.language_probability))
                if chosen != info.language:
                    segments, info = model.transcribe(audio, language=chosen, **base_options)
                elif info.language_probability >= cache_min_prob:
                    lang_cache[source] = (chosen, det_prob, ref_t)

        out = [
            SegmentResult(
                start_s=_restore_time(ts_map, s.start),
                end_s=_restore_time(ts_map, s.end, is_end=True),
                text=s.text.strip(),
                avg_logprob=s.avg_logprob,
                no_speech_prob=s.no_speech_prob,
                compression_ratio=s.compression_ratio,
            )
            for s in segments
        ]

        if embedder is not None and source == "system" and out:
            split_out: list[SegmentResult] = []
            for seg in out:
                try:
                    split_out.extend(
                        _split_multivoice_segment(
                            samples, seg, speech_chunks, embedder, min_spk_samples
                        )
                    )
                except Exception as exc:
                    log.warning("speaker split failed: %s", describe_error(exc))
                    split_out.append(seg)
            out = split_out
            for seg in out:
                if seg.embedding is not None:
                    continue
                try:
                    seg_audio = _slice_segment_speech(
                        samples, seg.start_s, seg.end_s, speech_chunks, min_spk_samples
                    )
                    if seg_audio is not None:
                        vec = embedder.embed(seg_audio)
                        if vec is not None:
                            seg.embedding = [round(float(x), 5) for x in vec]
                except Exception as exc:
                    log.warning("speaker embedding failed: %s", describe_error(exc))

        if used_cache and (not out or (sum(s.avg_logprob for s in out) / len(out)) < -0.8):
            # Poor confidence under cached language (e.g. speaker switched language):
            # force re-detection on the next chunk.
            lang_cache.pop(source, None)

        final_prob = det_prob if det_prob is not None else info.language_probability
        return ChunkResult(
            key="",
            language=info.language,
            language_probability=round(final_prob, 3) if final_prob is not None else None,
            duration_s=orig_duration,
            segments=out,
        )

    transcribe.accepts_meta = True  # type: ignore[attr-defined]
    return transcribe


MAX_CHUNK_ATTEMPTS = 3
# Exit codes the daemon's supervisor understands (see AudioService._reap_worker).
WORKER_EXIT_NO_MODEL = 3
WORKER_EXIT_MODEL_LOAD = 4


class ModelLoadError(RuntimeError):
    """The transcription model (or its runtime) could not be loaded."""


def drain(spool: Spool, transcribe: Transcriber, max_attempts: int = MAX_CHUNK_ATTEMPTS) -> int:
    """Transcribe every pending chunk once. Returns how many were processed.

    A chunk that fails (Python error) or crashed the worker (native error, counted
    through the spool's attempt file) `max_attempts` times gets an empty result, so
    one bad chunk can neither block the queue nor crash-loop the worker.
    """
    done = 0
    accepts_meta = getattr(transcribe, "accepts_meta", False)
    for key in spool.pending_keys():
        attempts = spool.begin_attempt(key)
        if attempts > max_attempts:
            log.error("chunk skipped after %d failed attempts", attempts - 1)
            spool.write_result(ChunkResult(key, None, None, 0.0, []))
            spool.end_attempt(key)
            continue
        try:
            samples = spool.read_samples(key)
            t0 = time.perf_counter()
            if accepts_meta:
                meta = spool.read_meta(key)
                result = transcribe(samples, source=meta.source, chunk_ts_s=meta.start_ts / 1000.0)
            else:
                result = transcribe(samples)
            result.key = key
            spool.write_result(result)
            spool.end_attempt(key)
            done += 1
            log.info(
                "chunk transcribed: %.1fs audio in %.1fs, %d segments",
                samples.size / TARGET_RATE,
                time.perf_counter() - t0,
                len(result.segments),
            )
        except Exception as exc:
            log.error(
                "transcription failed for a chunk (attempt %d/%d): %s",
                attempts,
                max_attempts,
                describe_error(exc),
            )
            if attempts >= max_attempts:
                # Leave an empty result so a broken chunk is not retried forever.
                spool.write_result(ChunkResult(key, None, None, 0.0, []))
                spool.end_attempt(key)
    return done


def _kernel32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    k32.CreateMutexW.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    return k32


class _WorkerLock:
    """Single-instance guard per spool directory so restarts never duplicate workers."""

    def __init__(self, spool_root: Path) -> None:
        self._root = spool_root
        self._handle: int | None = None
        self._lock_path: Path | None = None

    def acquire(self) -> bool:
        key = hashlib.sha1(str(self._root.resolve()).lower().encode()).hexdigest()[:12]
        if sys.platform == "win32":
            kernel32 = _kernel32()
            handle = kernel32.CreateMutexW(None, False, f"Local\\memorylog-audio-worker-{key}")
            if not handle:
                return True  # fail open if OS mutex call fails unexpectedly
            if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
                kernel32.CloseHandle(handle)
                return False
            self._handle = handle
            return True
        lock_path = self._root / f".worker-{key}.lock"
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            self._lock_path = lock_path
            return True
        except FileExistsError:
            return False

    def release(self) -> None:
        if self._handle is not None:
            try:
                _kernel32().CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None
        if self._lock_path is not None:
            self._lock_path.unlink(missing_ok=True)
            self._lock_path = None


def run_worker(
    spool: Spool,
    transcriber_factory: Callable[[], Transcriber],
    idle_exit_s: float,
    poll_s: float = 2.0,
) -> int:
    lock = _WorkerLock(spool.root)
    if not lock.acquire():
        log.info("audio worker already running for this spool, exiting")
        return 0
    transcribe: Transcriber | None = None
    total = 0
    idle_since = time.monotonic()
    try:
        while True:
            if spool.pending_count():
                if transcribe is None:
                    t0 = time.perf_counter()
                    try:
                        transcribe = transcriber_factory()
                    except Exception as exc:
                        log.error("could not load the transcription model: %s", describe_error(exc))
                        raise ModelLoadError(type(exc).__name__) from exc
                    log.info("model loaded in %.1fs", time.perf_counter() - t0)
                total += drain(spool, transcribe)
                idle_since = time.monotonic()
            elif time.monotonic() - idle_since >= idle_exit_s:
                log.info("worker idle, exiting after %d chunks", total)
                return total
            else:
                time.sleep(poll_s)
    finally:
        lock.release()


def set_low_priority() -> None:
    try:
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    affinity = os.environ.get("MEMORYLOG_CPU_AFFINITY")
    if affinity and affinity != "auto":
        from memorylog.audio.power import apply_cpu_affinity

        apply_cpu_affinity(affinity)
