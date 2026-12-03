"""Daily Markdown export: one YYYY-MM-DD.md per day, fully regenerated atomically."""

from __future__ import annotations

import logging
import os
import re
import threading
from datetime import date
from pathlib import Path

from memorylog.config import TimelineConfig
from memorylog.db.queries import Reader
from memorylog.logging_setup import describe_error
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

log = logging.getLogger(__name__)

_MD_SPECIAL = re.compile(r"([\\`*\[\]<>])")
_MD_TABLE_SPECIAL = re.compile(r"([\\`*\[\]<>|])")
# `_` only starts/ends emphasis at a word boundary: "file_name" needs no escaping.
_MD_UNDERSCORE = re.compile(r"(?<![0-9A-Za-zÀ-ÿ])_|_(?![0-9A-Za-zÀ-ÿ])")


def md_escape(text: str, *, table: bool = True) -> str:
    """Escape Markdown special characters; `|` is only escaped inside table cells.

    Kept minimal so exported titles stay readable: intraword `_` and a `#` that is
    not at the start are left alone.
    """
    out = (_MD_TABLE_SPECIAL if table else _MD_SPECIAL).sub(r"\\\1", text)
    out = _MD_UNDERSCORE.sub(r"\\_", out)
    if out.startswith("#"):
        out = "\\" + out
    return out


def render_day(reader: Reader, day: date, cfg: TimelineConfig) -> str:
    start, end = day_bounds(day)
    end = min(end, max(start, now_ms()))
    sessions = clip(reader.sessions_between(start, end), start, end)
    audio = reader.audio_between(start, end)
    meetings = reader.meetings_between(start, end)
    lines = _front_matter(day, sessions, audio, meetings)
    lines += [f"# Actividad {day.isoformat()}", ""]
    if not sessions and not audio and not meetings:
        lines.append("Sin actividad registrada.")
        return "\n".join(lines) + "\n"
    if not sessions:
        if meetings:
            lines += _meetings_section(meetings)
        if audio:
            if meetings:
                lines.append("")
            lines += _audio_sections(audio, meetings)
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
        lines += [""] + _audio_sections(audio, meetings)
    return "\n".join(lines) + "\n"


def _front_matter(day: date, sessions, audio, meetings) -> list[str]:
    """YAML front matter (Obsidian/static-site friendly): counts only, no content."""
    active_ms = sum(s.duration_ms for s in sessions if s.state == "active")
    speech_ms = sum(a.duration_ms for a in audio)
    return [
        "---",
        f"fecha: {day.isoformat()}",
        f"tiempo_activo: {fmt_duration(active_ms)}",
        f"reuniones: {len(meetings)}",
        f"segmentos_audio: {len(audio)}",
        f"voz: {fmt_duration(speech_ms)}",
        "generado_por: memorylog",
        "---",
        "",
    ]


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
            # Notes are written as Markdown (UI or update_meeting): keep them verbatim.
            lines.append("")
            for note_line in notes.splitlines():
                lines.append(f"  > {note_line}".rstrip())
            lines.append("")
    return lines


def _span_lines(spans) -> list[str]:
    lines: list[str] = []
    for span in spans:
        lang = f" ({span.language})" if span.language else ""
        header = f"**{hm(span.start)}–{hm(span.end)}** {md_escape(span.who, table=False)}{lang}"
        lines += [f"- {header}", "", f"  > {md_escape(span.text, table=False)}", ""]
    return lines


def _audio_sections(audio: list[AudioSegmentRow], meetings) -> list[str]:
    """One transcript per meeting (with its title), then the remaining audio."""
    used: set[int] = set()
    lines: list[str] = []
    meeting_parts: list[str] = []
    for m in sorted(meetings, key=lambda m: m.start_ts):
        segs = [
            a for a in audio if a.id not in used and a.start_ts < m.end_ts and a.end_ts > m.start_ts
        ]
        if not segs:
            continue
        used.update(a.id for a in segs)
        label = md_escape(meeting_app_label(m), table=False)
        title = getattr(m, "title", None)
        title_part = f" — {md_escape(title, table=False)}" if title else ""
        meeting_parts += [
            f"### 📞 {hm(m.start_ts)}–{hm(m.end_ts)} {label}{title_part}",
            "",
        ]
        meeting_parts += _span_lines(merge_audio(segs, AUDIO_MERGE_GAP_MS))
    if meeting_parts:
        lines += ["## Transcripciones de reuniones", ""] + meeting_parts
    rest = [a for a in audio if a.id not in used]
    if rest:
        lines += ["## Audio", ""]
        total = render_audio_total(audio if not meeting_parts else rest)
        if total:
            lines += [total, ""]
        lines += _span_lines(merge_audio(rest, AUDIO_MERGE_GAP_MS))
    return lines


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temp name: the tray and the maintenance thread may export concurrently.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def export_day(db_path: Path, out_dir: Path, day: date, cfg: TimelineConfig) -> Path:
    reader = Reader(db_path)
    try:
        text = render_day(reader, day, cfg)
    finally:
        reader.close()
    dest = out_dir / f"{day.isoformat()}.md"
    write_atomic(dest, text)
    return dest


def refresh_exports(db_path: Path, out_dir: Path, days, cfg: TimelineConfig) -> int:
    """Regenerate the Markdown files that already exist for `days` (e.g. after a purge,
    so purged titles/transcripts do not survive in exports). Returns files rewritten."""
    rewritten = 0
    for day in sorted(set(days)):
        if not (out_dir / f"{day.isoformat()}.md").exists():
            continue
        try:
            export_day(db_path, out_dir, day, cfg)
            rewritten += 1
        except Exception as exc:
            log.warning("markdown refresh failed: %s", describe_error(exc))
    return rewritten
