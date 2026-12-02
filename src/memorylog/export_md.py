"""Daily Markdown export: one YYYY-MM-DD.md per day, fully regenerated atomically."""

from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path

from memorylog.config import TimelineConfig
from memorylog.db.queries import Reader
from memorylog.models import AudioSegmentRow
from memorylog.timeline import (
    AUDIO_MERGE_GAP_MS,
    block_label,
    build_blocks,
    clip,
    merge_audio,
    render_audio_total,
    render_header,
    totals,
)
from memorylog.timeutil import day_bounds, fmt_duration, hm, now_ms

_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|#])")


def md_escape(text: str) -> str:
    return _MD_SPECIAL.sub(r"\\\1", text)


def render_day(reader: Reader, day: date, cfg: TimelineConfig) -> str:
    start, end = day_bounds(day)
    end = min(end, max(start, now_ms()))
    sessions = clip(reader.sessions_between(start, end), start, end)
    audio = reader.audio_between(start, end)
    lines = [f"# Actividad {day.isoformat()}", ""]
    if not sessions and not audio:
        lines.append("Sin actividad registrada.")
        return "\n".join(lines) + "\n"
    if not sessions:
        return "\n".join(lines + _audio_section(audio)) + "\n"
    app_totals, state_totals = totals(sessions)
    lines += [render_header(start, end, state_totals), ""]
    lines += ["## Tiempo por aplicación", "", "| Aplicación | Tiempo |", "|---|---|"]
    for app, ms in sorted(app_totals.items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f"| {md_escape(app)} | {fmt_duration(ms)} |")
    lines += ["", "## Línea de tiempo", ""]
    for b in build_blocks(sessions, cfg.min_block_s * 1000):
        label = md_escape(block_label(b, cfg))
        suffix = " *(en curso)*" if b.open else ""
        lines.append(
            f"- **{hm(b.start)}–{hm(b.end)}** ({fmt_duration(b.duration_ms)}) {label}{suffix}"
        )
    if audio:
        lines += [""] + _audio_section(audio)
    return "\n".join(lines) + "\n"


def _audio_section(audio: list[AudioSegmentRow]) -> list[str]:
    lines = ["## Audio", ""]
    total = render_audio_total(audio)
    if total:
        lines += [total, ""]
    for span in merge_audio(audio, AUDIO_MERGE_GAP_MS):
        lang = f" ({span.language})" if span.language else ""
        header = f"**{hm(span.start)}–{hm(span.end)}** {md_escape(span.who)}{lang}"
        lines += [f"- {header}", "", f"  > {md_escape(span.text)}", ""]
    return lines


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def export_day(db_path: Path, out_dir: Path, day: date, cfg: TimelineConfig) -> Path:
    reader = Reader(db_path)
    try:
        text = render_day(reader, day, cfg)
    finally:
        reader.close()
    dest = out_dir / f"{day.isoformat()}.md"
    write_atomic(dest, text)
    return dest
