"""Temporary voice clip previews sliced from spooled WAV chunks."""

from __future__ import annotations

import logging
import os
import wave
from pathlib import Path

from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

_MIN_CLIP_MS = 300


def clip_path(clips_dir: Path, segment_id: int) -> Path:
    return clips_dir / f"{segment_id}.wav"


def available_clip_ids(clips_dir: Path) -> set[int]:
    """Return segment IDs that currently have a playable preview clip on disk."""
    if not clips_dir.is_dir():
        return set()
    ids: set[int] = set()
    try:
        with os.scandir(clips_dir) as entries:
            for entry in entries:
                name = entry.name
                if not name.endswith(".wav"):
                    continue
                stem = name[:-4]
                if stem.isdigit():
                    ids.add(int(stem))
    except OSError:
        return set()
    return ids


def enforce_clip_cap(clips_dir: Path, max_mb: int) -> int:
    """Delete oldest voice clips until total size stays under `max_mb` MB."""
    if max_mb <= 0 or not clips_dir.is_dir():
        return 0
    limit_bytes = max_mb * 1024 * 1024
    files: list[tuple[float, int, Path]] = []
    total = 0
    try:
        with os.scandir(clips_dir) as entries:
            for entry in entries:
                if not entry.name.endswith(".wav"):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                total += st.st_size
                files.append((st.st_mtime, st.st_size, Path(entry.path)))
    except OSError:
        return 0
    if total <= limit_bytes:
        return 0
    files.sort(key=lambda item: item[0])
    removed = 0
    for _mtime, size, path in files:
        if total <= limit_bytes:
            break
        try:
            path.unlink(missing_ok=True)
            total -= size
            removed += 1
        except OSError as exc:
            log.debug("could not trim voice clip: %s", describe_error(exc))
    return removed


def purge_expired_clips(clips_dir: Path, max_hours: int, now_ts: int) -> int:
    """Delete voice clips older than `max_hours` (or all clips when max_hours <= 0)."""
    if not clips_dir.is_dir():
        return 0
    cutoff_ms = now_ts - max_hours * 3_600_000 if max_hours > 0 else None
    removed = 0
    try:
        with os.scandir(clips_dir) as entries:
            for entry in entries:
                name = entry.name
                if name.endswith(".tmp"):
                    try:
                        Path(entry.path).unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                if not name.endswith(".wav"):
                    continue
                try:
                    if cutoff_ms is None:
                        remove = True
                    else:
                        mtime_ms = int(entry.stat(follow_symlinks=False).st_mtime * 1000)
                        remove = mtime_ms < cutoff_ms
                    if remove:
                        Path(entry.path).unlink(missing_ok=True)
                        removed += 1
                except OSError as exc:
                    log.debug("could not purge voice clip: %s", describe_error(exc))
    except OSError:
        return 0
    return removed


def save_clips_from_wav(
    wav_path: Path,
    chunk_start_ts: int,
    segments: list[tuple[int, int, int, bool]],
    clips_dir: Path,
    *,
    max_s: float = 5.0,
    max_mb: int = 50,
) -> int:
    """Slice playable WAV previews for segments with an embedding.

    `segments` is a list of `(segment_id, start_ts, end_ts, has_embedding)`.
    Writes each clip atomically (`<id>.wav.tmp` -> `<id>.wav`) and enforces `max_mb`.
    """
    eligible = [s for s in segments if s[3] and s[2] - s[1] >= _MIN_CLIP_MS]
    if not eligible or not wav_path.is_file():
        return 0

    clips_dir.mkdir(parents=True, exist_ok=True)
    max_ms = max(500, int(round(max_s * 1000)))
    written = 0
    try:
        with wave.open(str(wav_path), "rb") as src:
            nchannels = src.getnchannels()
            sampwidth = src.getsampwidth()
            framerate = src.getframerate()
            total_frames = src.getnframes()
            if framerate <= 0 or total_frames <= 0:
                return 0
            for seg_id, start_ts, end_ts, _has_emb in eligible:
                rel_start_ms = max(0, start_ts - chunk_start_ts)
                rel_end_ms = min(end_ts - chunk_start_ts, rel_start_ms + max_ms)
                if rel_end_ms - rel_start_ms < _MIN_CLIP_MS:
                    continue
                f_start = max(0, min(total_frames, int(round(rel_start_ms * framerate / 1000))))
                f_end = max(f_start, min(total_frames, int(round(rel_end_ms * framerate / 1000))))
                nframes = f_end - f_start
                if nframes < int(0.3 * framerate):
                    continue
                src.setpos(f_start)
                raw = src.readframes(nframes)
                if not raw:
                    continue
                dest = clip_path(clips_dir, seg_id)
                tmp = clips_dir / f"{seg_id}.wav.tmp"
                with wave.open(str(tmp), "wb") as dst:
                    dst.setnchannels(nchannels)
                    dst.setsampwidth(sampwidth)
                    dst.setframerate(framerate)
                    dst.writeframes(raw)
                os.replace(tmp, dest)
                written += 1
    except Exception as exc:
        log.warning("voice clip slicing failed: %s", describe_error(exc))
    if written > 0:
        enforce_clip_cap(clips_dir, max_mb)
    return written
