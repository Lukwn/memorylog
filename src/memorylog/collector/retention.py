"""Daily purge of old screenshot and raw audio files. Rows, titles and text are kept."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

from memorylog.audio.clips import purge_expired_clips
from memorylog.logging_setup import describe_error
from memorylog.timeutil import to_local

log = logging.getLogger(__name__)


def purge_screenshots(store, data_root: Path, days: int, now: int) -> int:
    """Delete screenshot images older than `days`; returns how many files were removed."""
    cutoff = now - days * 86_400_000
    removed = 0
    cleared: list[int] = []
    for shot_id, rel_path in store.screenshots_with_files_before(cutoff):
        try:
            (data_root / rel_path).unlink(missing_ok=True)
            removed += 1
            cleared.append(shot_id)
        except OSError as exc:
            log.warning("could not delete screenshot %d: %s", shot_id, describe_error(exc))
    store.clear_screenshot_paths(cleared)
    removed += _purge_old_day_dirs(data_root / "screenshots", to_local(cutoff).date(), (".jpg",))
    return removed


def purge_ocr_text(store, days: int, now: int) -> int:
    """Prune OCR text older than `days` (0 = keep forever). Returns rows pruned."""
    if days <= 0:
        return 0
    prune = getattr(store, "prune_ocr_text", None)
    if not callable(prune):
        return 0
    cutoff = now - days * 86_400_000
    return int(prune(cutoff))


def purge_day_dirs(root: Path, days: int, now: int, suffixes: tuple[str, ...]) -> int:
    """Delete files in YYYY-MM-DD folders under `root` that are older than `days`."""
    cutoff = now - days * 86_400_000
    return _purge_old_day_dirs(root, to_local(cutoff).date(), suffixes)


def purge_voice_clips(clips_dir: Path, max_hours: int, now: int) -> int:
    """Delete expired preview WAV clips from `clips_dir`."""
    return purge_expired_clips(clips_dir, max_hours, now)


def _purge_old_day_dirs(root: Path, cutoff_day: date, suffixes: tuple[str, ...]) -> int:
    """Remove files in day folders fully before the cutoff day, then the empty folders."""
    removed = 0
    if not root.is_dir():
        return 0
    wanted = {s.lower() for s in suffixes} | {".tmp"}
    for day_dir in root.iterdir():
        try:
            day = date.fromisoformat(day_dir.name)
        except ValueError:
            continue
        if not day_dir.is_dir() or day >= cutoff_day:
            continue
        for f in day_dir.iterdir():
            if f.is_file() and f.suffix.lower() in wanted:
                try:
                    f.unlink()
                    removed += 1
                except OSError as exc:
                    log.warning("could not delete old file: %s", describe_error(exc))
        try:
            day_dir.rmdir()
        except OSError:
            pass
    return removed
