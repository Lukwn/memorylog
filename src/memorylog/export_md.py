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
    meeting_app_label,
    merge_audio,
    render_audio_total,
    render_header,
    totals,
)
from memorylog.timeutil import day_bounds, fmt_duration, hm, now_ms

_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>#])")
_MD_TABLE_SPECIAL = re.compile(r"([\\`*_\[\]<>|#])")


def md_escape(text: str, *, table: bool = True) -> str:
    """Escape Markdown special characters; `|` is only escaped inside table cells."""
    return (_MD_TABLE_SPECIAL if table else _MD_SPECIAL).sub(r"\\\1", text)


def render_day(reader: Reader, day: date, cfg: TimelineConfig) -> str:
    start, end = day_bounds(day)
    end = min(end, max(start, now_ms()))
    sessions = clip(reader.sessions_between(start, end), start, end)
    audio = reader.audio_between(start, end)
    meetings = reader.meetings_between(start, end)
    lines = [f"# Actividad {day.isoformat()}", ""]
    if not sessions and not audio and not meetings:
        lines.append("Sin actividad registrada.")
        return "\n".join(lines) + "\n"
    if not sessions:
        if meetings:
            lines += _meetings_section(meetings)
        if audio:
            if meetings:
                lines.append("")
            lines += _audio_section(audio)
        return "\n".join(lines) + "\n"
    app_totals, state_totals = totals(sessions)
    lines += [render_header(start, end, state_totals), ""]
    lines += ["## Tiempo por aplicación", "", "| Aplicación | Tiempo |", "|---|---|"]
    for app, ms in sorted(app_totals.items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f"| {md_escape(app, table=True)} | {fmt_duration(ms)} |")
    if meetings:
        lines += [""] + _meetings_section(meetings)
    lines += ["", "## Línea de tiempo", ""]
    tl_items: list[tuple[int, int, str]] = []
    for m in meetings:
        suffix = " *(en curso)*" if not m.closed else ""
        label = md_escape(meeting_app_label(m), table=False)
        title_part = f" — {md_escape(m.title, table=False)}" if getattr(m, "title", None) else ""
        tl_items.append(
            (
                m.start_ts,
                -1,
                f"- **{hm(m.start_ts)}–{hm(m.end_ts)}** ({fmt_duration(m.duration_ms)})"
                f" 📞 reunión ({label}){title_part}{suffix}",
            )
        )
    for b in build_blocks(
        sessions, cfg.min_block_s * 1000, fold_micro_switches=cfg.fold_micro_switches
    ):
        label = md_escape(block_label(b, cfg), table=False)
        suffix = " *(en curso)*" if b.open else ""
        tl_items.append(
            (
                b.start,
                0,
                f"- **{hm(b.start)}–{hm(b.end)}** ({fmt_duration(b.duration_ms)}) {label}{suffix}",
            )
        )
    tl_items.sort(key=lambda it: (it[0], it[1]))
    lines += [line for _, _, line in tl_items]
    if audio:
        lines += [""] + _audio_section(audio)
    return "\n".join(lines) + "\n"


def _meetings_section(meetings) -> list[str]:
    total = sum(m.duration_ms for m in meetings)
    count = len(meetings)
    word = "reunión" if count == 1 else "reuniones"
    lines = ["## Reuniones", "", f"{count} {word} · total {fmt_duration(total)}", ""]
    for m in meetings:
        suffix = " *(en curso)*" if not m.closed else ""
        label = md_escape(meeting_app_label(m), table=False)
        title = getattr(m, "title", None)
        title_part = f" — {md_escape(title, table=False)}" if title else ""
        lines.append(
            f"- **{hm(m.start_ts)}–{hm(m.end_ts)}** ({fmt_duration(m.duration_ms)})"
            f" 📞 {label}{title_part}{suffix}"
        )
        notes = getattr(m, "notes", None)
        if notes:
            lines.append("")
            for note_line in notes.splitlines():
                lines.append(f"  > {md_escape(note_line, table=False)}")
            lines.append("")
    return lines


def _audio_section(audio: list[AudioSegmentRow]) -> list[str]:
    lines = ["## Audio", ""]
    total = render_audio_total(audio)
    if total:
        lines += [total, ""]
    for span in merge_audio(audio, AUDIO_MERGE_GAP_MS):
        lang = f" ({span.language})" if span.language else ""
        header = f"**{hm(span.start)}–{hm(span.end)}** {md_escape(span.who, table=False)}{lang}"
        lines += [f"- {header}", "", f"  > {md_escape(span.text, table=False)}", ""]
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
