"""Daemon side: turn worker results into audio_segments rows."""

from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path

import numpy as np

from memorylog.audio.clips import save_clips_from_wav
from memorylog.audio.hallucinations import confidence, filter_segments, is_echo
from memorylog.audio.speakers import match_speaker, pack_embedding, unpack_embedding
from memorylog.audio.spool import Spool
from memorylog.logging_setup import describe_error
from memorylog.timeutil import to_local

log = logging.getLogger(__name__)


def _drop_echoes(
    store, source: str, rows: list[tuple[int, int, str, float, bytes | None]], window_ms: int
) -> tuple[list[tuple[int, int, str, float, bytes | None]], int]:
    """Remove the duplicate of speech heard by both the mic and the system audio.

    In hybrid meetings the remote participants come through Teams (system audio)
    and also through the room speakers into the microphone. The system copy is
    kept (cleaner, attributed to the app): a mic segment matching a system one
    within ±window is not stored, and a new system segment deletes the mic copy
    that was stored before it.
    """
    if window_ms <= 0 or source not in ("mic", "system"):
        return rows, 0
    removed = 0
    kept = []
    for start, end, text, conf, emb in rows:
        lo, hi = start - window_ms, end + window_ms
        if source == "mic":
            if any(is_echo(text, other) for _, other in store.audio_near("system", lo, hi)):
                removed += 1
                continue
        else:
            for seg_id, other in store.audio_near("mic", lo, hi):
                if is_echo(text, other):
                    store.delete_audio_segment(seg_id)
                    removed += 1
        kept.append((start, end, text, conf, emb))
    return kept, removed


def _encode_embedding(raw: list[float] | None) -> bytes | None:
    if not raw:
        return None
    try:
        return pack_embedding(np.asarray(raw, dtype=np.float32))
    except ValueError:
        return None


def ingest_results(
    store,
    spool: Spool,
    archive_dir: Path | None,
    echo_window_ms: int = 3000,
    min_confidence: float = 0.0,
    *,
    speakers_enabled: bool = True,
    speaker_threshold: float = 0.55,
    clips_dir: Path | None = None,
    clip_cache_hours: int = 48,
    clip_cache_max_mb: int = 50,
    clip_max_s: float = 5.0,
) -> int:
    """Insert finished transcriptions and clean the spool. Idempotent per chunk.

    With `archive_dir`, the WAV is moved to archive_dir/YYYY-MM-DD/ instead of deleted.
    """
    inserted = 0
    echoes = 0
    for key in spool.result_keys():
        try:
            meta = spool.read_meta(key)
            result = spool.read_result(key)
            rows: list[tuple[int, int, str, float, bytes | None]] = []
            for seg in filter_segments(result.segments, min_confidence):
                start = meta.start_ts + round(seg.start_s * 1000)
                end = min(meta.end_ts, meta.start_ts + round(seg.end_s * 1000))
                emb_blob = _encode_embedding(getattr(seg, "embedding", None))
                rows.append((start, max(start, end), seg.text.strip(), confidence(seg), emb_blob))
            rows, dropped = _drop_echoes(store, meta.source, rows, echo_window_ms)
            echoes += dropped

            profiles = None
            if (
                speakers_enabled
                and meta.source == "system"
                and any(r[4] is not None for r in rows)
                and callable(getattr(store, "speaker_profiles", None))
            ):
                profiles = store.speaker_profiles()

            db_rows = []
            for start, end, text, conf, emb_blob in rows:
                sp_id = None
                sp_conf = None
                if emb_blob is not None and profiles:
                    sp_id, score = match_speaker(
                        unpack_embedding(emb_blob), profiles, speaker_threshold
                    )
                    if sp_id is not None:
                        sp_conf = round(score, 4)
                db_rows.append((start, end, text, conf, sp_id, sp_conf, emb_blob))

            added = store.add_audio_segments(
                key, meta.source, meta.source_process, result.language, db_rows
            )
            inserted += added
            if (
                added > 0
                and speakers_enabled
                and meta.source == "system"
                and callable(getattr(store, "apply_speaker_continuity", None))
            ):
                store.apply_speaker_continuity(meta.start_ts, meta.end_ts)
            wav_path = spool.wav_path(key)
            if (
                added > 0
                and clips_dir is not None
                and clip_cache_hours > 0
                and meta.source == "system"
                and wav_path.is_file()
                and callable(getattr(store, "chunk_segment_spans", None))
            ):
                try:
                    spans = store.chunk_segment_spans(key)
                    save_clips_from_wav(
                        wav_path,
                        meta.start_ts,
                        spans,
                        clips_dir,
                        max_s=clip_max_s,
                        max_mb=clip_cache_max_mb,
                    )
                except Exception as exc:
                    log.debug("saving voice clips skipped: %s", describe_error(exc))
            if archive_dir is not None:
                day_dir = archive_dir / f"{to_local(meta.start_ts):%Y-%m-%d}"
                day_dir.mkdir(parents=True, exist_ok=True)
                os.replace(wav_path, day_dir / f"{key}.wav")
            spool.remove(key, keep_wav=archive_dir is not None)
        except FileNotFoundError:
            spool.remove(key)
        except sqlite3.OperationalError as exc:  # e.g. database busy: retry next tick
            log.warning("audio ingest deferred: %s", describe_error(exc))
        except Exception as exc:  # corrupt files: drop them instead of retrying forever
            log.error("dropping an audio chunk that cannot be ingested: %s", describe_error(exc))
            spool.remove(key)
    if inserted or echoes:
        log.info("audio: %d segments stored, %d mic/system echoes removed", inserted, echoes)
    return inserted
