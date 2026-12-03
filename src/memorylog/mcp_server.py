"""MCP server (stdio). Read-only except for cursors, meeting metadata, and speaker labels."""

from __future__ import annotations

import functools
import logging
import re
import sqlite3
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

from mcp_types import ImageContent, TextContent

from memorylog import __version__
from memorylog.audio.hallucinations import normalise
from memorylog.audio.spool import Spool
from memorylog.config import SemanticConfig, Settings, SpeakersConfig, TimelineConfig
from memorylog.db import speakers as spk_db
from memorylog.db.queries import Reader, advance_cursor, update_meeting_meta
from memorylog.health import describe_status, read_status
from memorylog.logging_setup import describe_error
from memorylog.timeline import (
    AUDIO_MERGE_GAP_MS,
    TRANSCRIPT_MERGE_GAP_MS,
    MoreHint,
    annotate_meeting_speakers,
    build_blocks,
    clip,
    fit_output,
    meeting_app_label,
    merge_audio,
    paged_output,
    render_audio_total,
    render_block,
    render_header,
    render_lines,
    render_meeting_line,
    render_timeline,
    render_totals,
    totals,
)
from memorylog.timeutil import (
    InvalidTimeError,
    day_bounds,
    fmt_duration,
    hm,
    iso,
    now_ms,
    parse_time,
    to_local,
)

log = logging.getLogger(__name__)

CURSOR = "claude"
_CURSOR_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
SCREEN_TEXT_CHARS = 600
MEETING_PREVIEW_CHARS = 120
NO_DATA = "Aún no hay datos: arranca el colector con `memorylog daemon`."

INSTRUCTIONS = """\
memorylog records the user's PC activity locally: foreground app and window title,
idle/locked periods, meetings, OCR text from screenshots, and transcripts of PC/mic audio.
Times are the user's local time.
Typical flow to summarise new activity: get_pending -> summarise -> mark_processed(up_to)
with the `up_to` value printed at the end of get_pending. Multiple clients can use distinct
named cursors (configured via `--cursor` / `MEMORYLOG_CURSOR` or the `cursor` argument).
Use get_timeline for a specific range, get_meetings + get_meeting_transcript for calls,
update_meeting(meeting_id, title?, notes?) to set a meeting's title and summary/notes,
get_audio_transcript(start, end, speaker?, include_ids?) for full audio, get_speakers for
enrolled voice profiles, get_unidentified_voices to inspect unlabelled audio #id across any
app, label_speaker to assign a name to Voz N or segment_ids, rename_speaker to rename a
profile, get_screen_text + get_screenshot_ocr(shot_id) for OCR,
get_stats(start, end, group_by=app|day|hour) for time breakdowns, get_context(ts, minutes)
for surrounding activity around a search hit or timestamp, get_status for collector/queue
health, and search(query, kind=all|title|audio|screen, app?, speaker?, sort=recent|relevance,
after?, mode=keyword|semantic|hybrid) for full-text and meaning-based lookup.
Long outputs are paginated: when a result ends with "Hay más", call the tool again as
indicated (with `after`). Outputs are compact Spanish text: '[actividad excluida]' marks
private windows, '🪟' window titles, '♪' audio transcripts, '🖼' screen OCR, '📞' meetings.
"""


def validate_cursor(name: str) -> str:
    cleaned = name.strip()
    if not _CURSOR_RE.match(cleaned):
        raise ValueError(
            "Nombre de cursor no válido: usa letras, números, '-', '_' o '.' (1-64 caracteres)."
        )
    return cleaned


@dataclass
class Tools:
    """Tool implementations, kept separate from MCP wiring so they are easy to test."""

    db_path: Path
    cfg: TimelineConfig
    excerpt_chars: int = 300
    cursor: str = CURSOR
    spool_dir: Path | None = None
    speakers_cfg: SpeakersConfig = field(default_factory=SpeakersConfig)
    semantic_cfg: SemanticConfig = field(default_factory=SemanticConfig)
    models_dir: Path | None = None
    semantic_embedder: object | None = None

    def _get_semantic_embedder(self):
        if self.semantic_embedder is not None:
            return self.semantic_embedder
        if not self.semantic_cfg.enabled or self.models_dir is None:
            return None
        from memorylog import search_semantic

        if not search_semantic.is_semantic_model_present(self.models_dir, self.semantic_cfg.model):
            return None
        self.semantic_embedder = search_semantic.OnnxTextEmbedder(
            search_semantic.semantic_model_dir(self.models_dir, self.semantic_cfg.model),
            self.semantic_cfg.model,
        )
        return self.semantic_embedder

    def _reader(self) -> Reader | None:
        if not self.db_path.exists():
            return None
        return Reader(self.db_path)

    def _resolve_cursor(self, cursor: str | None) -> str:
        return validate_cursor(self.cursor if cursor is None else cursor)

    def _spool_stats(self) -> dict | None:
        if self.spool_dir is None or not self.spool_dir.is_dir():
            return None
        try:
            return Spool(self.spool_dir).stats()
        except OSError as exc:
            log.warning("could not inspect audio spool: %s", describe_error(exc))
            return None

    def _spool_notice(self) -> str | None:
        stats = self._spool_stats()
        if not stats:
            return None
        pending = stats["pending_chunks"]
        awaiting = stats["awaiting_ingest"]
        if pending > 0:
            dur = fmt_duration(stats["pending_seconds"] * 1000)
            extra = f" y {_plural(awaiting, 'resultado')} por ingerir" if awaiting else ""
            return (
                f"Aviso: hay {_plural(pending, 'trozo')} de audio ({dur})"
                f" pendientes de transcribir en cola{extra}."
            )
        if awaiting > 0:
            return f"Aviso: hay {_plural(awaiting, 'resultado')} de audio pendientes de ingerir."
        return None

    @staticmethod
    def _range(start: str, end: str | None) -> tuple[int, int]:
        start_ts = parse_time(start)
        if end:
            end_ts = parse_time(end, is_end=True)
        elif len(start.strip()) == 10:
            end_ts = parse_time(start, is_end=True)
        else:
            end_ts = now_ms()
        return start_ts, end_ts

    @staticmethod
    def _hint(tool: str, start: str, end: str | None, *, extra: str | None = None) -> MoreHint:
        """'Hay más' line telling Claude the exact call for the next page."""

        def hint(next_ts: int) -> str:
            parts = [f"start='{start}'"]
            if end:
                parts.append(f"end='{end}'")
            if extra:
                parts.append(extra)
            parts.append(f"after='{iso(next_ts)}'")
            return (
                f"Hay más (desde {hm(next_ts)}): {tool}({', '.join(parts)})"
                " para la página siguiente."
            )

        return hint

    def get_timeline(self, start: str, end: str | None = None, after: str | None = None) -> str:
        start_ts, end_ts = self._range(start, end)
        if end_ts <= start_ts:
            return "Rango vacío: 'end' debe ser posterior a 'start'."
        reader = self._reader()
        if reader is None:
            return NO_DATA
        try:
            sessions = reader.sessions_between(start_ts, end_ts)
            audio = reader.audio_between(start_ts, end_ts)
            meetings = reader.meetings_between(start_ts, end_ts)
        finally:
            reader.close()
        shown_end = min(end_ts, max(start_ts, now_ms()))
        return render_timeline(
            sessions,
            start_ts,
            shown_end,
            self.cfg,
            audio,
            after_ts=parse_time(after) if after else None,
            more_hint=self._hint("get_timeline", start, end),
            meetings=meetings,
            excerpt_chars=self.excerpt_chars,
        )

    def get_audio_transcript(
        self,
        start: str,
        end: str | None = None,
        after: str | None = None,
        speaker: str | None = None,
        include_ids: bool = False,
    ) -> str:
        start_ts, end_ts = self._range(start, end)
        if end_ts <= start_ts:
            return "Rango vacío: 'end' debe ser posterior a 'start'."
        reader = self._reader()
        if reader is None:
            return NO_DATA
        try:
            segments = reader.audio_between(start_ts, end_ts)
        finally:
            reader.close()
        if speaker and speaker.strip():
            spk_low = speaker.strip().lower()
            self_low = (self.speakers_cfg.self_name or "tú").strip().lower()
            is_self = spk_low in ("mic", "micrófono", "microfono", "tú", "tu", "yo", self_low)
            segments = [
                s
                for s in segments
                if (is_self and s.source == "mic")
                or (s.speaker_name is not None and s.speaker_name.lower() == spk_low)
            ]
        notice = self._spool_notice()
        if not segments:
            base = "Sin audio transcrito en este rango."
            return f"{base}\n{notice}" if notice else base
        items = []
        for span in merge_audio(segments, TRANSCRIPT_MERGE_GAP_MS):
            lang = f" ({span.language})" if span.language else ""
            s, e = to_local(span.start), to_local(span.end)
            id_pfx = (
                f"[#{','.join(str(i) for i in span.segment_ids)}] "
                if include_ids and span.segment_ids
                else ""
            )
            items.append(
                (span.start, f"{id_pfx}{s:%H:%M:%S}–{e:%H:%M:%S} {span.who}{lang}: {span.text}")
            )
        head = [f"{_plural(len(segments), 'segmento')} de audio"]
        tail = [notice] if notice else []
        extra_parts: list[str] = []
        if speaker and speaker.strip():
            extra_parts.append(f"speaker={speaker!r}")
        if include_ids:
            extra_parts.append("include_ids=True")
        extra = ", ".join(extra_parts) if extra_parts else None
        return paged_output(
            head,
            items,
            tail,
            self.cfg.max_output_chars,
            parse_time(after) if after else None,
            self._hint("get_audio_transcript", start, end, extra=extra),
        )

    def get_speakers(self) -> str:
        reader = self._reader()
        if reader is None:
            return NO_DATA
        try:
            speakers = reader.speakers_list()
            stats = reader.speaker_stats()
        finally:
            reader.close()
        if not speakers:
            return "No hay perfiles de voz registrados todavía."
        lines = [
            f"{_plural(len(speakers), 'perfil')} de voz"
            f" · {stats['identified']}/{stats['with_embedding']} segmentos con vector identificados"
        ]
        for sp in speakers:
            lines.append(
                f"  #{sp.id} {sp.name} · {_plural(sp.sample_count, 'muestra')}"
                f" · {_plural(sp.segment_count, 'segmento')}"
            )
        return "\n".join(lines)

    def get_unidentified_voices(
        self,
        start: str | None = None,
        end: str | None = None,
        limit: int = 30,
    ) -> str:
        limit = max(1, min(limit, 100))
        start_ts: int | None = None
        end_ts: int | None = None
        if start:
            start_ts, end_ts = self._range(start, end)
            if end_ts <= start_ts:
                return "Rango vacío: 'end' debe ser posterior a 'start'."
        reader = self._reader()
        if reader is None:
            return NO_DATA
        try:
            segs = reader.recent_unidentified_audio(limit=limit, start_ts=start_ts, end_ts=end_ts)
        finally:
            reader.close()
        if not segs:
            return "No hay segmentos con vector de voz sin identificar en este rango."
        head = [f"{_plural(len(segs), 'segmento')} con vector de voz sin identificar"]
        body: list[str] = []
        for seg in segs:
            proc = seg.source_process or "audio del sistema"
            lang = f" ({seg.language})" if seg.language else ""
            when = f"{to_local(seg.start_ts):%Y-%m-%d %H:%M:%S}"
            excerpt = _compact_excerpt(seg.transcript, 160)
            body.append(f"#{seg.id} {when} · {proc}{lang}: {excerpt}")
        tail = ["Asigna una voz con label_speaker(name='...', segment_ids=[...])."]
        return fit_output(head, body, tail, self.cfg.max_output_chars)

    def label_speaker(
        self,
        name: str,
        segment_ids: list[int] | None = None,
        meeting_id: int | None = None,
        voice_label: str | None = None,
        enroll: bool = True,
        reidentify: bool = True,
        reidentify_all: bool = False,
    ) -> str:
        if not self.db_path.exists():
            return NO_DATA
        target_ids: list[int] = []
        re_start: int | None = None
        re_end: int | None = None
        do_reid_all = bool(reidentify and reidentify_all)

        if meeting_id is not None and voice_label and voice_label.strip():
            reader = Reader(self.db_path)
            try:
                m = reader.meeting(meeting_id)
                if m is None:
                    return f"No existe la reunión #{meeting_id}."
                segments = reader.audio_between(m.start_ts, m.end_ts)
                embeddings = reader.audio_embeddings_between(m.start_ts, m.end_ts)
            finally:
                reader.close()
            _, clusters = annotate_meeting_speakers(
                segments,
                embeddings,
                self_name=self.speakers_cfg.self_name,
                cluster_unknown=True,
                cluster_threshold=self.speakers_cfg.cluster_threshold,
            )
            wanted = voice_label.strip().lower()
            target_ids = [sid for sid, lbl in clusters.items() if lbl.lower() == wanted]
            if not target_ids:
                avail = sorted(set(clusters.values()))
                if avail:
                    return (
                        f"No existe '{voice_label}' en la reunión #{meeting_id}."
                        f" Voces disponibles: {', '.join(avail)}."
                    )
                return f"No hay voces sin identificar en la reunión #{meeting_id}."
            if reidentify and not reidentify_all:
                re_start, re_end = m.start_ts, m.end_ts
        elif segment_ids:
            target_ids = [int(x) for x in segment_ids]
            if reidentify:
                if meeting_id is not None and not reidentify_all:
                    reader = Reader(self.db_path)
                    try:
                        m = reader.meeting(meeting_id)
                    finally:
                        reader.close()
                    if m is not None:
                        re_start, re_end = m.start_ts, m.end_ts
                    else:
                        do_reid_all = True
                else:
                    do_reid_all = True
        else:
            return "Indica 'segment_ids' o bien 'meeting_id' junto con 'voice_label' (ej. 'Voz 1')."

        try:
            res = spk_db.assign_segments(
                self.db_path,
                target_ids,
                speaker_name=name,
                enroll=enroll,
                reidentify_start=re_start,
                reidentify_end=re_end,
                reidentify_all=do_reid_all,
                threshold=self.speakers_cfg.threshold,
                model=self.speakers_cfg.model,
            )
        except (ValueError, LookupError, RuntimeError) as exc:
            return str(exc)

        parts = [f"Voz '{res['speaker_name']}' asignada a {_plural(res['assigned'], 'segmento')}"]
        if res["enrolled"]:
            parts.append(f"{_plural(res['enrolled'], 'muestra')} guardada(s)")
        if res["reidentified"]:
            parts.append(f"{res['reidentified']} re-identificado(s)")
        return " · ".join(parts) + "."

    def rename_speaker(self, old_name: str, new_name: str) -> str:
        if not self.db_path.exists():
            return NO_DATA
        sp = spk_db.get_speaker_by_name(self.db_path, old_name)
        if sp is None:
            return f"No existe el perfil de voz '{old_name}'."
        try:
            ok = spk_db.rename_speaker(self.db_path, sp.id, new_name)
        except ValueError as exc:
            return str(exc)
        if not ok:
            return f"No se pudo renombrar el perfil '{sp.name}'."
        return f"Perfil de voz '{sp.name}' renombrado a '{new_name.strip()}'."

    def update_meeting(
        self,
        meeting_id: int,
        title: str | None = None,
        notes: str | None = None,
    ) -> str:
        if title is None and notes is None:
            return "Indica al menos 'title' o 'notes' para actualizar la reunión."
        reader = self._reader()
        if reader is None:
            return NO_DATA
        try:
            existing = reader.meeting(meeting_id)
        finally:
            reader.close()
        if existing is None:
            return f"No existe la reunión #{meeting_id}."
        final_title = existing.title if title is None else title
        final_notes = existing.notes if notes is None else notes
        try:
            updated = update_meeting_meta(self.db_path, meeting_id, final_title, final_notes)
        except ValueError as exc:
            return str(exc)
        if not updated:
            return (
                "La base de datos aún no tiene soporte para metadatos de reuniones (v6+); "
                "reinicia el colector."
            )
        reader2 = Reader(self.db_path)
        try:
            saved = reader2.meeting(meeting_id)
        finally:
            reader2.close()
        parts: list[str] = [f"Reunión #{meeting_id} actualizada"]
        if saved is not None:
            if saved.title:
                parts.append(f"título: «{saved.title}»")
            elif title is not None:
                parts.append("título borrado")
            if saved.notes:
                parts.append(f"notas: {len(saved.notes)} caracteres")
            elif notes is not None:
                parts.append("notas borradas")
        return " · ".join(parts) + "."

    def get_screen_text(self, start: str, end: str | None = None, after: str | None = None) -> str:
        start_ts, end_ts = self._range(start, end)
        if end_ts <= start_ts:
            return "Rango vacío: 'end' debe ser posterior a 'start'."
        reader = self._reader()
        if reader is None:
            return NO_DATA
        try:
            shots = reader.screenshots_between(start_ts, end_ts)
        finally:
            reader.close()
        with_text = [s for s in shots if s.ocr_state == "done" and s.ocr_text]
        pending = sum(1 for s in shots if s.ocr_state == "pending")
        if not with_text:
            note = f" ({pending} capturas aún sin procesar)" if pending else ""
            return f"Sin texto de pantalla en este rango{note}."
        items = []
        for s in with_text:
            app = s.process_name or "?"
            text = " ⏎ ".join(s.ocr_text.splitlines())
            if len(text) > SCREEN_TEXT_CHARS:
                text = text[: SCREEN_TEXT_CHARS - 1] + "…"
            items.append((s.ts, f"{to_local(s.ts):%H:%M:%S} #{s.id} m{s.monitor} {app}: {text}"))
        repeated = sum(1 for s in shots if s.ocr_state == "same")
        head = [
            f"{len(with_text)} capturas con texto"
            + (f" · {repeated} repetidas omitidas" if repeated else "")
            + (f" · {pending} pendientes de OCR" if pending else "")
        ]
        return paged_output(
            head,
            items,
            [],
            self.cfg.max_output_chars,
            parse_time(after) if after else None,
            self._hint("get_screen_text", start, end),
        )

    def get_screenshot_ocr(self, shot_id: int) -> str:
        reader = self._reader()
        if reader is None:
            return NO_DATA
        try:
            shot = reader.screenshot(shot_id)
            if shot is None:
                return f"No existe la captura #{shot_id}."
            repeated_text = reader.last_text_before(shot) if shot.ocr_state == "same" else None
        finally:
            reader.close()
        app = shot.process_name or "?"
        title = f" — {shot.window_title}" if shot.window_title else ""
        head = (
            f"Captura #{shot.id} · {to_local(shot.ts):%Y-%m-%d %H:%M:%S}"
            f" · monitor {shot.monitor} · {app}{title} · OCR: {shot.ocr_state}"
        )
        if shot.ocr_state == "done":
            return f"{head}\n{shot.ocr_text}" if shot.ocr_text else f"{head}\nSin texto reconocido."
        if shot.ocr_state == "same":
            if repeated_text:
                return f"{head}\n(Igual que la captura anterior del monitor)\n{repeated_text}"
            return f"{head}\n(Igual que la captura anterior del monitor, sin texto previo.)"
        if shot.ocr_state == "pending":
            return f"{head}\nOCR aún pendiente de procesar."
        if shot.ocr_state == "none":
            return f"{head}\nCaptura anterior al OCR (sin texto)."
        if shot.ocr_state == "missing":
            return f"{head}\nImagen purgada antes de procesar el OCR."
        return f"{head}\nError al procesar el OCR de esta captura."

    def get_meetings(
        self,
        start: str | None = None,
        end: str | None = None,
        after: str | None = None,
        limit: int = 10,
    ) -> str:
        if start is None:
            return self._recent_meetings(limit)
        start_ts, end_ts = self._range(start, end)
        if end_ts <= start_ts:
            return "Rango vacío: 'end' debe ser posterior a 'start'."
        reader = self._reader()
        if reader is None:
            return NO_DATA
        try:
            meetings = reader.meetings_between(start_ts, end_ts)
            if meetings:
                lo = min(m.start_ts for m in meetings)
                hi = max(m.end_ts for m in meetings)
                audio = reader.audio_between(lo, hi)
            else:
                audio = []
        finally:
            reader.close()
        if not meetings:
            return "Sin reuniones registradas en este rango."
        items = [(m.start_ts, _meeting_line(m, audio)) for m in meetings]
        total_ms = sum(m.duration_ms for m in meetings)
        count_label = _plural_es(len(meetings), "reunión", "reuniones")
        head = [f"{count_label} · duración total {fmt_duration(total_ms)}"]
        tail = ["Transcripción completa: get_meeting_transcript(meeting_id)"]
        return paged_output(
            head,
            items,
            tail,
            self.cfg.max_output_chars,
            parse_time(after) if after else None,
            self._hint("get_meetings", start, end),
        )

    def _recent_meetings(self, limit: int) -> str:
        limit = max(1, min(int(limit), 50))
        reader = self._reader()
        if reader is None:
            return NO_DATA
        try:
            meetings = reader.meetings_recent(limit=limit)
            if meetings:
                lo = min(m.start_ts for m in meetings)
                hi = max(m.end_ts for m in meetings)
                audio = reader.audio_between(lo, hi)
            else:
                audio = []
        finally:
            reader.close()
        if not meetings:
            return "Sin reuniones registradas todavía."
        meetings = sorted(meetings, key=lambda m: m.start_ts, reverse=True)
        head = (
            f"Últimas {_plural_es(len(meetings), 'reunión', 'reuniones')} (más recientes primero):"
        )
        lines = [_meeting_line(m, audio) for m in meetings]
        tail = ["Transcripción completa: get_meeting_transcript(meeting_id)"]
        return fit_output([head], lines, tail, self.cfg.max_output_chars)

    def get_screenshot(self, shot_id: int, max_side: int = 1280) -> tuple[str, bytes | None]:
        """Metadata line plus a downscaled JPEG of a stored screenshot (None if purged)."""
        reader = self._reader()
        if reader is None:
            return NO_DATA, None
        try:
            shot = reader.screenshot(shot_id)
        finally:
            reader.close()
        if shot is None:
            return f"No existe la captura #{shot_id}.", None
        app = shot.process_name or "?"
        title = f" — {shot.window_title}" if shot.window_title else ""
        head = (
            f"Captura #{shot.id} · {to_local(shot.ts):%Y-%m-%d %H:%M:%S}"
            f" · monitor {shot.monitor} · {app}{title}"
        )
        path = (self.db_path.parent / shot.file_path) if shot.file_path else None
        if path is None or not path.is_file():
            return f"{head}\nLa imagen ya no existe (retención o purga).", None
        try:
            from io import BytesIO

            from PIL import Image as PILImage

            with PILImage.open(path) as img:
                img = img.convert("RGB")
                img.thumbnail((max_side, max_side))
                buf = BytesIO()
                img.save(buf, format="JPEG", quality=80)
        except (OSError, ValueError) as exc:
            log.warning("could not load a screenshot: %s", describe_error(exc))
            return f"{head}\nNo se pudo leer la imagen.", None
        return head, buf.getvalue()

    def get_meeting_transcript(
        self,
        meeting_id: int,
        after: str | None = None,
        include_ids: bool = False,
        speaker: str | None = None,
    ) -> str:
        reader = self._reader()
        if reader is None:
            return NO_DATA
        try:
            m = reader.meeting(meeting_id)
            if m is None:
                return f"No existe la reunión #{meeting_id}."
            segments = reader.audio_between(m.start_ts, m.end_ts)
            embeddings = (
                reader.audio_embeddings_between(m.start_ts, m.end_ts)
                if segments and self.speakers_cfg.cluster_unknown
                else {}
            )
        finally:
            reader.close()
        clusters: dict[int, str] = {}
        if segments:
            segments, clusters = annotate_meeting_speakers(
                segments,
                embeddings,
                self_name=self.speakers_cfg.self_name,
                cluster_unknown=self.speakers_cfg.cluster_unknown,
                cluster_threshold=self.speakers_cfg.cluster_threshold,
            )
        open_suffix = " (en curso)" if not m.closed else ""
        who = meeting_app_label(m)
        title_part = f" — {m.title}" if getattr(m, "title", None) else ""
        title_line = (
            f"Reunión #{m.id} · {to_local(m.start_ts):%Y-%m-%d} {hm(m.start_ts)}–{hm(m.end_ts)}"
            f" ({fmt_duration(m.duration_ms)}) · {who}{title_part}{open_suffix}"
        )
        notes_line = f"Notas: {m.notes}" if getattr(m, "notes", None) else None
        notice = self._spool_notice()
        if not segments:
            lines = [title_line]
            if notes_line:
                lines.append(notes_line)
            lines.append("Sin audio transcrito para esta reunión.")
            if notice:
                lines.append(notice)
            return "\n".join(lines)
        items = []
        want = _speaker_key(speaker) if speaker and speaker.strip() else None
        self_key = _speaker_key(self.speakers_cfg.self_name or "tú")
        for span in merge_audio(segments, TRANSCRIPT_MERGE_GAP_MS):
            if want is not None:
                key = _speaker_key(span.who)
                if key != want and not (want == "tú" and key == self_key):
                    continue
            lang = f" ({span.language})" if span.language else ""
            s, e = to_local(span.start), to_local(span.end)
            id_pfx = (
                f"[#{','.join(str(i) for i in span.segment_ids)}] "
                if include_ids and span.segment_ids
                else ""
            )
            items.append(
                (span.start, f"{id_pfx}{s:%H:%M:%S}–{e:%H:%M:%S} {span.who}{lang}: {span.text}")
            )
        speech = sum(seg.duration_ms for seg in segments)
        head = [title_line]
        if notes_line:
            head.append(notes_line)
        head.append(
            f"{_plural(len(segments), 'segmento')} de audio · {fmt_duration(speech)} de voz"
        )
        tail: list[str] = []
        if clusters:
            counts: dict[str, int] = {}
            for lbl in clusters.values():
                counts[lbl] = counts.get(lbl, 0) + 1
            summary = ", ".join(f"{lbl} ({cnt} seg.)" for lbl, cnt in counts.items())
            first_lbl = next(iter(counts))
            tail.append(
                f"Voces sin identificar: {summary}"
                f" · label_speaker(name='...', meeting_id={meeting_id},"
                f" voice_label='{first_lbl}')"
            )
        if notice:
            tail.append(notice)

        if want is not None and not items:
            head.append(f"Sin intervenciones de '{speaker.strip()}' en esta reunión.")

        def hint(next_ts: int) -> str:
            inc = ", include_ids=True" if include_ids else ""
            spk = f", speaker={speaker.strip()!r}" if want is not None else ""
            return (
                f"Hay más (desde {hm(next_ts)}):"
                f" get_meeting_transcript(meeting_id={meeting_id}{inc}{spk},"
                f" after='{iso(next_ts)}') para la página siguiente."
            )

        return paged_output(
            head,
            items,
            tail,
            self.cfg.max_output_chars,
            parse_time(after) if after else None,
            hint,
        )

    def get_context(self, ts: str, minutes: int = 5) -> str:
        try:
            center = parse_time(ts)
        except ValueError:
            return "Marca de tiempo no válida: usa ISO 8601 (ej. '2026-09-30T10:15')."
        minutes = max(1, min(minutes, 60))
        start_ts = center - minutes * 60_000
        end_ts = center + minutes * 60_000
        reader = self._reader()
        if reader is None:
            return NO_DATA
        try:
            sessions = clip(reader.sessions_between(start_ts, end_ts), start_ts, end_ts)
            meetings = reader.meetings_between(start_ts, end_ts)
            audio = reader.audio_between(start_ts, end_ts)
            shots = reader.screenshots_between(start_ts, end_ts)
            with_ocr = [s for s in shots if s.ocr_state == "done" and s.ocr_text]
            fallback_shot = None
            fallback_text = None
            if not with_ocr:
                fallback_shot = reader.screenshot_at(center, max_age_ms=minutes * 60_000)
                if fallback_shot is not None:
                    if fallback_shot.ocr_state == "done":
                        fallback_text = fallback_shot.ocr_text
                    elif fallback_shot.ocr_state == "same":
                        fallback_text = reader.last_text_before(fallback_shot)
        finally:
            reader.close()

        if not sessions and not meetings and not audio and not with_ocr and not fallback_text:
            return (
                f"Sin actividad registrada alrededor de {to_local(center):%Y-%m-%d %H:%M:%S}"
                f" (±{minutes}m)."
            )

        head = [
            f"Contexto alrededor de {to_local(center):%Y-%m-%d %H:%M:%S}"
            f" (±{minutes}m · {hm(start_ts)}–{hm(end_ts)})"
        ]
        body: list[str] = []
        if meetings:
            body.append("Reuniones:")
            for m in meetings:
                body.append(f"  #{m.id} {render_meeting_line(m)}")
        if sessions:
            body.append("Ventanas:")
            for b in build_blocks(sessions, 0):
                body.append(f"  {render_block(b, self.cfg)}")
        if audio:
            body.append("Audio:")
            for span in merge_audio(audio, TRANSCRIPT_MERGE_GAP_MS):
                lang = f" ({span.language})" if span.language else ""
                s, e = to_local(span.start), to_local(span.end)
                body.append(f"  {s:%H:%M:%S}–{e:%H:%M:%S} {span.who}{lang}: {span.text}")
        if with_ocr:
            body.append("Pantalla (OCR):")
            for sh in with_ocr:
                app = sh.process_name or "?"
                text = " ⏎ ".join((sh.ocr_text or "").splitlines())
                if len(text) > SCREEN_TEXT_CHARS:
                    text = text[: SCREEN_TEXT_CHARS - 1] + "…"
                body.append(f"  {to_local(sh.ts):%H:%M:%S} #{sh.id} m{sh.monitor} {app}: {text}")
        elif fallback_shot is not None and fallback_text:
            body.append("Pantalla (OCR más reciente):")
            app = fallback_shot.process_name or "?"
            text = " ⏎ ".join(fallback_text.splitlines())
            if len(text) > SCREEN_TEXT_CHARS:
                text = text[: SCREEN_TEXT_CHARS - 1] + "…"
            body.append(
                f"  {to_local(fallback_shot.ts):%H:%M:%S} #{fallback_shot.id}"
                f" m{fallback_shot.monitor} {app}: {text}"
            )
        tail = (
            ["OCR completo: get_screenshot_ocr(shot_id)"]
            if (with_ocr or (fallback_shot is not None and fallback_text))
            else []
        )
        return fit_output(head, body, tail, self.cfg.max_output_chars)

    def get_stats(self, start: str, end: str | None = None, group_by: str = "app") -> str:
        if group_by not in ("app", "day", "hour"):
            return "Agrupación no válida: usa 'app', 'day' o 'hour'."
        start_ts, end_ts = self._range(start, end)
        if end_ts <= start_ts:
            return "Rango vacío: 'end' debe ser posterior a 'start'."
        reader = self._reader()
        if reader is None:
            return NO_DATA
        shown_end = min(end_ts, max(start_ts, now_ms()))
        try:
            sessions = clip(reader.sessions_between(start_ts, shown_end), start_ts, shown_end)
            meetings = reader.meetings_between(start_ts, shown_end)
            audio = reader.audio_between(start_ts, shown_end)
        finally:
            reader.close()

        clipped_meetings = [
            (max(m.start_ts, start_ts), min(m.end_ts, shown_end), m)
            for m in meetings
            if m.end_ts > start_ts and m.start_ts < shown_end
        ]
        audio = [a for a in audio if a.end_ts > start_ts and a.start_ts < shown_end]
        if not sessions and not clipped_meetings and not audio:
            return "Sin actividad registrada en este rango."

        app_totals, state_totals = totals(sessions)
        active_ms = state_totals.get("active", 0)
        head = [render_header(start_ts, shown_end, state_totals)]
        summary_parts: list[str] = []
        if clipped_meetings:
            meet_ms = sum(max(0, e - s) for s, e, _ in clipped_meetings)
            summary_parts.append(
                f"{_plural_es(len(clipped_meetings), 'reunión', 'reuniones')}"
                f" ({fmt_duration(meet_ms)})"
            )
        audio_total = render_audio_total(audio)
        if audio_total:
            summary_parts.append(audio_total)
        active_sessions = [s for s in sessions if s.state == "active"]
        if active_sessions:
            summary_parts.append(f"{_plural(len(active_sessions), 'cambio')} de ventana")
        if summary_parts:
            head.append(" · ".join(summary_parts))

        body: list[str] = []
        if group_by == "app":
            ranked = sorted(app_totals.items(), key=lambda kv: kv[1], reverse=True)
            if not ranked:
                body.append("Sin aplicaciones activas.")
            else:
                body.append("Por aplicación:")
                for app, ms in ranked[:25]:
                    pct = f" ({round(100 * ms / active_ms)}%)" if active_ms else ""
                    body.append(f"  {app}: {fmt_duration(ms)}{pct}")
                rest = sum(ms for _, ms in ranked[25:])
                if rest:
                    pct = f" ({round(100 * rest / active_ms)}%)" if active_ms else ""
                    body.append(f"  otros: {fmt_duration(rest)}{pct}")
        elif group_by == "day":
            body.append("Por día:")
            d = to_local(start_ts).date()
            last_d = to_local(max(start_ts, shown_end - 1)).date()
            while d <= last_d:
                ds, de = day_bounds(d)
                lo, hi = max(ds, start_ts), min(de, shown_end)
                day_sess = clip(sessions, lo, hi)
                day_meet = [
                    (max(ms, lo), min(me, hi))
                    for ms, me, _ in clipped_meetings
                    if me > lo and ms < hi
                ]
                day_audio = [a for a in audio if a.end_ts > lo and a.start_ts < hi]
                if day_sess or day_meet or day_audio:
                    d_apps, d_states = totals(day_sess)
                    d_active = [s for s in day_sess if s.state == "active"]
                    if d_active:
                        first_s = hm(min(s.start_ts for s in d_active))
                        last_s = hm(max(s.end_ts for s in d_active))
                        span_txt = f" ({first_s}–{last_s})"
                    else:
                        span_txt = ""
                    parts = [f"activo {fmt_duration(d_states.get('active', 0))}"]
                    for st, lbl in (
                        ("idle", "inactivo"),
                        ("locked", "bloqueado"),
                        ("excluded", "excluido"),
                    ):
                        if d_states.get(st):
                            parts.append(f"{lbl} {fmt_duration(d_states[st])}")
                    if day_meet:
                        m_ms = sum(max(0, e - s) for s, e in day_meet)
                        m_lbl = _plural_es(len(day_meet), "reunión", "reuniones")
                        parts.append(f"{m_lbl} ({fmt_duration(m_ms)})")
                    speech = sum(a.duration_ms for a in day_audio)
                    if speech:
                        parts.append(f"voz {fmt_duration(speech)}")
                    top_apps = sorted(d_apps.items(), key=lambda kv: kv[1], reverse=True)[:3]
                    if top_apps:
                        parts.append(
                            "top: " + ", ".join(f"{a} {fmt_duration(ms)}" for a, ms in top_apps)
                        )
                    body.append(f"  {d.isoformat()}{span_txt}: " + " · ".join(parts))
                d += timedelta(days=1)
        else:  # hour
            body.append("Por hora (hora local):")
            hour_states: dict[int, Counter[str]] = {h: Counter() for h in range(24)}
            hour_apps: dict[int, Counter[str]] = {h: Counter() for h in range(24)}
            hour_casing: dict[int, dict[str, Counter[str]]] = {h: {} for h in range(24)}
            for s in sessions:
                t = s.start_ts
                while t < s.end_ts:
                    loc = to_local(t)
                    rem_ms = (
                        3_600_000 - (loc.minute * 60 + loc.second) * 1000 - loc.microsecond // 1000
                    )
                    step = min(s.end_ts - t, max(1, rem_ms))
                    h = loc.hour
                    hour_states[h][s.state] += step
                    if s.state == "active":
                        name = s.process_name or "?"
                        key = name.lower()
                        hour_apps[h][key] += step
                        hour_casing[h].setdefault(key, Counter())[name] += step
                    t += step
            for h in range(24):
                st_c = hour_states[h]
                if not st_c:
                    continue
                parts = []
                if st_c.get("active"):
                    parts.append(f"activo {fmt_duration(st_c['active'])}")
                for st, lbl in (
                    ("idle", "inactivo"),
                    ("locked", "bloqueado"),
                    ("excluded", "excluido"),
                ):
                    if st_c.get(st):
                        parts.append(f"{lbl} {fmt_duration(st_c[st])}")
                top = hour_apps[h].most_common(3)
                if top:
                    top_txt = ", ".join(
                        f"{hour_casing[h][k].most_common(1)[0][0]} {fmt_duration(ms)}"
                        for k, ms in top
                    )
                    parts.append(top_txt)
                body.append(f"  {h:02d}:00–{(h + 1) % 24:02d}:00 · " + " · ".join(parts))

        return fit_output(head, body, [], self.cfg.max_output_chars)

    def get_status(self) -> str:
        now = now_ms()
        hour_ago = now - 3_600_000
        lines: list[str] = []
        if not self.db_path.exists():
            lines.append(f"Colector: {NO_DATA}")
        else:
            reader = Reader(self.db_path)
            try:
                last = reader.last_activity_ts()
                open_sess = reader.open_sessions()
                open_meets = reader.open_meetings()
                ocr = reader.ocr_stats(hour_ago)
                audio = reader.audio_stats(hour_ago)
                cursor_ts, _ = reader.cursor(self.cursor)
                schema_v = reader.schema_version
            finally:
                reader.close()

            if last is None:
                lines.append("Colector: sin sesiones registradas todavía.")
            else:
                age_ms = max(0, now - last)
                if age_ms < 60_000:
                    state = open_sess[-1].state if open_sess else "active"
                    state_es = {
                        "active": "activo",
                        "idle": "inactivo",
                        "locked": "bloqueado",
                        "paused": "en pausa",
                        "excluded": "activo (ventana excluida)",
                    }.get(state, state)
                    lines.append(
                        f"Colector: en marcha ({state_es})"
                        f" · último latido {to_local(last):%H:%M:%S}"
                    )
                else:
                    lines.append(
                        f"Colector: detenido · último latido hace {fmt_duration(age_ms)}"
                        f" ({to_local(last):%Y-%m-%d %H:%M:%S})"
                    )

            if open_meets:
                m = open_meets[-1]
                lines.append(
                    f"Reunión en curso: #{m.id} {m.app} desde {hm(m.start_ts)}"
                    f" ({fmt_duration(max(0, now - m.start_ts))})"
                )
            else:
                lines.append("Reunión activa: ninguna")

            counts = ocr["counts"]
            if counts:
                pending_ocr = counts.get("pending", 0)
                oldest_pending = ocr.get("oldest_pending_ts")
                done_ocr = counts.get("done", 0)
                same_ocr = counts.get("same", 0)
                err_ocr = counts.get("error", 0)
                ocr_parts = [
                    f"pendientes {pending_ocr}",
                    f"con texto {done_ocr}",
                    f"repetidas {same_ocr}",
                ]
                if err_ocr:
                    ocr_parts.append(f"errores {err_ocr}")
                ocr_parts.append(f"última hora {ocr['last_hour']}")
                if pending_ocr and oldest_pending:
                    wait = fmt_duration(max(0, now - oldest_pending))
                    ocr_parts.append(f"la más antigua espera desde hace {wait}")
                if ocr.get("last_ts"):
                    ocr_parts.append(f"última procesada {to_local(ocr['last_ts']):%Y-%m-%d %H:%M}")
                lines.append("OCR: " + " · ".join(ocr_parts))
            else:
                lines.append("OCR: sin capturas registradas")

            lines.append(
                f"Audio (última hora): {_plural(audio['segments_last_hour'], 'segmento')}"
                f" · {fmt_duration(audio['speech_seconds_last_hour'] * 1000)} de voz"
            )
            cursor_txt = iso(cursor_ts) if cursor_ts else "(sin revisar nunca)"
            lines.append(
                f"Base de datos: esquema v{schema_v} · cursor '{self.cursor}': {cursor_txt}"
            )

        spool = self._spool_stats()
        if spool is not None:
            oldest = spool.get("oldest_pending_ts")
            lines.append(
                f"Cola de audio: {_plural(spool['pending_chunks'], 'trozo')} pendientes"
                f" ({fmt_duration(spool['pending_seconds'] * 1000)})"
                + (
                    f" · el más antiguo de hace {fmt_duration(max(0, now - oldest))}"
                    if spool["pending_chunks"] and oldest
                    else ""
                )
                + (
                    f" · {_plural(spool['awaiting_ingest'], 'resultado')} por ingerir"
                    if spool["awaiting_ingest"]
                    else ""
                )
            )
        lines += describe_status(read_status(self.db_path.parent))
        lines += self._semantic_status_lines()
        return "\n".join(lines)

    def _semantic_status_lines(self) -> list[str]:
        if not self.semantic_cfg.enabled or not self.db_path.exists():
            return []
        from memorylog import search_semantic

        try:
            st = search_semantic.semantic_stats(self.db_path, self.semantic_cfg.model)
        except Exception as exc:
            log.debug("semantic stats failed: %s", describe_error(exc))
            return []
        present = self.models_dir is not None and search_semantic.is_semantic_model_present(
            self.models_dir, self.semantic_cfg.model
        )
        model_txt = "modelo descargado" if present else "modelo NO descargado"
        return [
            f"Búsqueda semántica: {model_txt} · índice "
            f"{st['indexed_audio']}/{st['total_audio']} audios, "
            f"{st['indexed_meetings']}/{st['total_meetings']} reuniones"
        ]

    def get_pending(
        self, limit: int = 200, after: str | None = None, cursor: str | None = None
    ) -> str:
        try:
            cursor_name = self._resolve_cursor(cursor)
        except ValueError as exc:
            return str(exc)
        limit = max(1, min(limit, 2000))
        if not self.db_path.exists():
            return NO_DATA

        after_ts = parse_time(after) if after else 0
        reader = Reader(self.db_path)
        try:
            cursor_ts, _ = reader.cursor(cursor_name)
            audio_cursor = reader.audio_cursor(cursor_name)
            since = max(cursor_ts, after_ts)
            all_rows = reader.pending_sessions(since, limit + 1)
            all_audio = reader.pending_audio(audio_cursor, after_ts, limit + 1)
            open_rows = reader.open_sessions()
            meetings = reader.meetings_between(since, now_ms() + 1)
        finally:
            reader.close()

        cursor_note = (
            f"Cursor ({cursor_name}): {iso(cursor_ts)}"
            if cursor_ts
            else f"Cursor ({cursor_name}): (sin revisar nunca)"
        )
        if not all_rows and not all_audio:
            return "\n".join([cursor_note, "Nada pendiente."] + [_open_line(s) for s in open_rows])

        explicit_cursor = cursor is not None and cursor_name != self.cursor
        # Shrink the slice in memory until it fits the output budget, so that
        # `up_to` matches exactly what was shown without re-querying SQLite.
        cur_limit = limit
        while True:
            text = self._render_pending_slice(
                cursor_name=cursor_name,
                explicit_cursor=explicit_cursor,
                cursor_note=cursor_note,
                since=since,
                all_rows=all_rows,
                all_audio=all_audio,
                open_rows=open_rows,
                meetings=meetings,
                cur_limit=cur_limit,
            )
            if len(text) <= self.cfg.max_output_chars or cur_limit <= 1:
                return text
            cur_limit = max(1, cur_limit * 3 // 4)

    def _render_pending_slice(
        self,
        *,
        cursor_name: str,
        explicit_cursor: bool,
        cursor_note: str,
        since: int,
        all_rows,
        all_audio,
        open_rows,
        meetings,
        cur_limit: int,
    ) -> str:
        rows_more = len(all_rows) > cur_limit
        audio_more = len(all_audio) > cur_limit
        more = rows_more or audio_more
        rows = all_rows[:cur_limit]
        audio = all_audio[:cur_limit]

        caps: list[int] = []
        if rows_more:
            caps.append(_page_cap(all_rows, cur_limit))
        if audio_more:
            caps.append(_page_cap(all_audio, cur_limit))
        if caps:
            up_to = min(caps)
        else:
            up_to = max([r.end_ts for r in rows] + [a.end_ts for a in audio])

        shown_rows = [r for r in rows if r.end_ts <= up_to]
        shown_audio = [a for a in audio if a.end_ts <= up_to]
        if len(shown_rows) < len(all_rows) or len(shown_audio) < len(all_audio):
            more = True

        blocks = build_blocks(
            shown_rows,
            self.cfg.min_block_s * 1000,
            fold_micro_switches=self.cfg.fold_micro_switches,
        )
        spans = merge_audio(shown_audio, AUDIO_MERGE_GAP_MS)
        head = [cursor_note]
        if shown_rows:
            _, state_totals = totals(shown_rows)
            first = min(r.start_ts for r in shown_rows)
            active = fmt_duration(state_totals.get("active", 0))
            # Raw sessions (one per window/title change) are what `limit` counts;
            # the merged blocks are the lines below.
            head.append(
                f"Pendiente: {hm(first)} {to_local(first):%Y-%m-%d} → "
                f"{hm(up_to)} {to_local(up_to):%Y-%m-%d}"
                f" · {_plural(len(shown_rows), 'cambio')} de ventana"
                f" en {_plural(len(blocks), 'bloque')} · activo {active}"
            )
        if shown_audio:
            head.append(
                f"Audio nuevo: {_plural(len(shown_audio), 'segmento')}"
                f" en {_plural(len(spans), 'tramo')}"
            )
        # Only finalised meetings belong in pending output; open ones are still running.
        shown_meetings = [
            m for m in meetings if m.closed and m.end_ts <= up_to and m.end_ts > since
        ]
        body = render_lines(blocks, self.cfg, spans, self.excerpt_chars, shown_meetings)
        tail = []
        if shown_rows:
            tail.append(render_totals(totals(shown_rows)[0]))
        audio_total = render_audio_total(shown_audio)
        if audio_total:
            tail.append(audio_total + " · texto completo: get_audio_transcript(start, end)")
        tail += [_open_line(s) for s in open_rows]
        tail.append(f"up_to: {iso(up_to)}")
        if more:
            extra = f", cursor='{cursor_name}'" if explicit_cursor else ""
            tail.append(
                f"Hay más pendiente: get_pending(after='{iso(up_to)}'{extra})"
                " para la siguiente página (no avanza el cursor)."
            )
        text = "\n".join(head + body + tail)
        if len(text) > self.cfg.max_output_chars and cur_limit <= 1:
            text = fit_output(head, body, tail, self.cfg.max_output_chars)
        return text

    def search(
        self,
        query: str,
        start: str | None = None,
        end: str | None = None,
        kind: str = "all",
        app: str | None = None,
        speaker: str | None = None,
        sort: str = "recent",
        after: str | None = None,
        mode: str = "keyword",
        limit: int | None = None,
    ) -> str:
        if kind not in SEARCH_KINDS:
            return f"Tipo no válido: usa uno de {', '.join(SEARCH_KIND_NAMES)}."
        if sort not in ("recent", "relevance"):
            return "Orden no válido: usa 'recent' o 'relevance'."
        if mode not in ("keyword", "semantic", "hybrid"):
            return "Modo no válido: usa 'keyword', 'semantic' o 'hybrid'."
        start_ts = parse_time(start) if start else None
        end_ts = parse_time(end, is_end=True) if end else None
        reader = self._reader()
        if reader is None:
            return NO_DATA

        def next_page_hint(next_after: str | int) -> str:
            args = [f"query={query!r}"]
            if start:
                args.append(f"start={start!r}")
            if end:
                args.append(f"end={end!r}")
            if kind != "all":
                args.append(f"kind={kind!r}")
            if app:
                args.append(f"app={app!r}")
            if speaker:
                args.append(f"speaker={speaker!r}")
            if sort != "recent" and mode == "keyword":
                args.append(f"sort={sort!r}")
            if mode != "keyword":
                args.append(f"mode={mode!r}")
            args.append(f"after={str(next_after)!r}")
            return f"Hay más resultados: search({', '.join(args)}) para la página siguiente."

        after_ts: int | None = None
        offset = 0
        if after:
            if sort == "relevance" or mode != "keyword":
                try:
                    offset = int(after)
                    if offset < 0:
                        raise ValueError
                except ValueError:
                    reader.close()
                    return "Cursor 'after' no válido (esperado entero >= 0)."
            else:
                try:
                    after_ts = parse_time(after)
                except ValueError:
                    reader.close()
                    return "Cursor 'after' no válido: usa ISO 8601."
        page_limit = SEARCH_PAGE if not limit else max(1, min(int(limit), SEARCH_PAGE))
        if mode in ("semantic", "hybrid"):
            schema_v = reader.schema_version
            reader.close()
            if mode == "semantic" and schema_v < 8:
                return (
                    "La base de datos aún no tiene esquema v8 para búsqueda semántica; "
                    "reinicia el colector."
                )
            embedder = self._get_semantic_embedder() if schema_v >= 8 else None
            if mode == "semantic" and embedder is None:
                return (
                    f"Búsqueda semántica no disponible: descarga el modelo con "
                    f"`memorylog search download-model --model {self.semantic_cfg.model}` "
                    "e indexa con `memorylog search index`."
                )
            from memorylog import search_semantic

            sem_hits = (
                search_semantic.semantic_search(
                    self.db_path,
                    query,
                    embedder,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    kinds=SEARCH_KINDS[kind],
                    app=app,
                    speaker=speaker,
                    limit=page_limit + offset + 1,
                    min_score=self.semantic_cfg.min_score,
                )
                if embedder is not None
                else []
            )
            if mode == "semantic":
                sliced = sem_hits[offset : offset + page_limit]
                more = len(sem_hits) > offset + page_limit
                if not sliced:
                    return "Sin resultados semánticos."
                groups = group_hits([h for h, _ in sliced])
                head = f"{_plural(len(groups), 'resultado')} semánticos (por similitud):"
                return self._paged_groups(
                    head, groups, more, lambda used: next_page_hint(offset + used)
                )

            # hybrid mode
            r2 = self._reader()
            fts_hits = []
            if r2 is not None:
                try:
                    fts_hits = r2.search(
                        _fts_query(query),
                        start_ts,
                        end_ts,
                        limit=page_limit + offset + 1,
                        kinds=SEARCH_KINDS[kind],
                        app=app,
                        speaker=speaker,
                        sort="relevance",
                        offset=0,
                    )
                except sqlite3.OperationalError:
                    fts_hits = []
                finally:
                    r2.close()
            merged = search_semantic.hybrid_merge(fts_hits, sem_hits, limit=page_limit + offset + 1)
            sliced_h = merged[offset : offset + page_limit]
            if not sliced_h:
                return "Sin resultados."
            groups = group_hits(sliced_h)
            note = (
                " (solo exacta; ejecuta `memorylog search download-model` para activar semántica)"
                if embedder is None
                else ""
            )
            head = f"{_plural(len(groups), 'resultado')} híbridos{note}:"
            return self._paged_groups(
                head,
                groups,
                len(merged) > offset + page_limit,
                lambda used: next_page_hint(offset + used),
            )

        try:
            hits = reader.search(
                _fts_query(query),
                start_ts,
                end_ts,
                limit=page_limit + 1,
                kinds=SEARCH_KINDS[kind],
                app=app,
                speaker=speaker,
                sort=sort,
                after=after_ts,
                offset=offset,
            )
        except sqlite3.OperationalError as exc:
            log.info("search query rejected: %s", describe_error(exc))
            return "Consulta de búsqueda no válida."
        finally:
            reader.close()
        if not hits:
            return "Sin resultados."
        more_from_db = len(hits) > page_limit
        hits = hits[:page_limit]
        groups = group_hits(hits)
        order_label = "por relevancia" if sort == "relevance" else "más recientes primero"
        head = (
            f"{_plural(len(groups), 'resultado')} ({_plural(len(hits), 'coincidencia')},"
            f" {order_label}; los repetidos seguidos se agrupan con ×N):"
        )

        def hint(used: int, kept: list[HitGroup]) -> str:
            if sort == "relevance":
                return next_page_hint(offset + used)
            return next_page_hint(iso(kept[-1].first_ts))

        return self._paged_groups(head, groups, more_from_db, hint, pass_groups=True)

    def _paged_groups(
        self,
        head: str,
        groups: list[HitGroup],
        more: bool,
        hint: Callable[..., str],
        *,
        pass_groups: bool = False,
    ) -> str:
        """Render as many groups as fit in max_output_chars; the hint resumes exactly
        after the last *shown* hit (dropped lines are never skipped)."""
        reserve = 260
        budget = max(200, self.cfg.max_output_chars - len(head) - reserve)
        kept_lines: list[str] = []
        kept_groups: list[HitGroup] = []
        used_chars = 0
        truncated = False
        for g in groups:
            line = g.render()
            cost = len(line) + 1
            if kept_lines and used_chars + cost > budget:
                truncated = True
                break
            kept_lines.append(line)
            kept_groups.append(g)
            used_chars += cost
        tail: list[str] = []
        if truncated or more:
            used_hits = sum(g.count for g in kept_groups)
            tail.append(hint(used_hits, kept_groups) if pass_groups else hint(used_hits))
        return "\n".join([head] + kept_lines + tail)

    def mark_processed(self, up_to: str, cursor: str | None = None) -> str:
        try:
            cursor_name = self._resolve_cursor(cursor)
        except ValueError as exc:
            return str(exc)
        if not self.db_path.exists():
            return NO_DATA
        target = parse_time(up_to)
        result = advance_cursor(self.db_path, cursor_name, target, now_ms())
        note = "" if result >= target else " (limitado a la sesión en curso o a la hora actual)"
        return f"Cursor '{cursor_name}' en {iso(result)}{note}."


def _page_cap(items, cur_limit: int) -> int:
    """Largest `end_ts` in `items[:cur_limit]` that does not split an `end_ts` tie."""
    boundary = items[cur_limit - 1].end_ts
    if len(items) > cur_limit and items[cur_limit].end_ts == boundary:
        for item in reversed(items[:cur_limit]):
            if item.end_ts < boundary:
                return item.end_ts
    return boundary


def _speaker_key(name: str | None) -> str:
    low = (name or "").strip().casefold()
    return "tú" if low in ("tu", "tú", "yo", "mic", "micrófono", "microfono") else low


def _meeting_line(m, audio) -> str:
    segs = [a for a in audio if a.start_ts < m.end_ts and a.end_ts > m.start_ts]
    open_suffix = " (en curso)" if not m.closed else ""
    who = meeting_app_label(m)
    title_part = f" — {m.title}" if getattr(m, "title", None) else ""
    prefix = (
        f"#{m.id} {to_local(m.start_ts):%Y-%m-%d} {hm(m.start_ts)}–{hm(m.end_ts)}"
        f" ({fmt_duration(m.duration_ms)}) 📞 {who}{title_part}{open_suffix}"
    )
    if not segs:
        return f"{prefix} · sin audio transcrito"
    speech = sum(a.duration_ms for a in segs)
    merged = merge_audio(segs, AUDIO_MERGE_GAP_MS)
    preview = _compact_excerpt(" ".join(sp.text for sp in merged), MEETING_PREVIEW_CHARS)
    return f"{prefix} · {_plural(len(segs), 'segmento')} ({fmt_duration(speech)} voz) — «{preview}»"


def _compact_excerpt(text: str, n: int) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= n else clean[: n - 1] + "…"


def _open_line(s) -> str:
    return f"En curso desde {hm(s.start_ts)}: {s.process_name or s.state} (no incluida)"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _plural_es(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


SEARCH_KINDS = {
    "all": None,
    "title": ("title",),
    "audio": ("audio",),
    "screen": ("ocr",),
    "ocr": ("ocr",),  # alias used by the web UI
    "meeting": ("meeting",),
}
SEARCH_KIND_NAMES = ("all", "title", "audio", "screen", "meeting")
SEARCH_PAGE = 200
ICONS = {"title": "🪟", "audio": "♪", "ocr": "🖼", "meeting": "📞"}
GROUP_WINDOW_MS = 10 * 60_000


@dataclass
class HitGroup:
    kind: str
    who: str
    snippet: str
    first_ts: int
    last_ts: int
    count: int = 1
    duration_ms: int = 0

    def render(self) -> str:
        a, b = to_local(self.first_ts), to_local(self.last_ts)
        when = f"{b:%Y-%m-%d %H:%M}"
        if self.count > 1 and f"{a:%H:%M}" != f"{b:%H:%M}":
            when = f"{a:%Y-%m-%d %H:%M}–{b:%H:%M}"
        dur = f" ({fmt_duration(self.duration_ms)})" if self.duration_ms else ""
        times = f" ×{self.count}" if self.count > 1 else ""
        return f"{when} {ICONS.get(self.kind, self.kind)} {self.who}{dur}{times} — {self.snippet}"


def _who(hit) -> tuple[str, int]:
    if hit.session is not None:
        return hit.session.process_name or "?", hit.session.duration_ms
    if hit.audio is not None:
        if hit.audio.speaker_name:
            return hit.audio.speaker_name, 0
        who = "micrófono" if hit.audio.source == "mic" else hit.audio.source_process or "audio"
        return who, 0
    if hit.shot is not None:
        return hit.shot.process_name or "pantalla", 0
    if getattr(hit, "meeting", None) is not None:
        m = hit.meeting
        return m.service or m.app or "reunión", m.duration_ms
    return "?", 0


def group_hits(hits) -> list[HitGroup]:
    """Collapse consecutive near-identical hits (same kind, app and text within
    10 minutes), e.g. the same window title matched in many short sessions."""
    groups: list[HitGroup] = []
    for h in hits:  # newest first
        who, dur = _who(h)
        prev = groups[-1] if groups else None
        if (
            prev is not None
            and prev.kind == h.kind
            and prev.who == who
            and normalise(prev.snippet) == normalise(h.snippet)
            and prev.first_ts - h.ts <= GROUP_WINDOW_MS
        ):
            prev.first_ts = h.ts
            prev.count += 1
            prev.duration_ms += dur
            continue
        groups.append(HitGroup(h.kind, who, h.snippet, h.ts, h.ts, 1, dur))
    return groups


_FTS_TOKEN_RE = re.compile(r'"([^"]+)"(\*?)|(\S+)')


def _fts_query(text: str) -> str:
    """Parse user search text into a safe FTS5 query (terms ANDed).

    Double-quoted spans become exact phrase matches (`"exact phrase"`).
    Trailing '*' enables prefix search. Unmatched quotes and FTS5 operators
    (OR, NOT, NEAR, ...) are quoted safely so user input never breaks syntax.
    """
    terms: list[str] = []
    for m in _FTS_TOKEN_RE.finditer(text):
        phrase, p_star, bare = m.groups()
        if phrase is not None:
            cleaned = " ".join(phrase.split())
            if cleaned:
                terms.append(f'"{cleaned}"' + ("*" if p_star else ""))
        elif bare is not None:
            prefix = bare.endswith("*")
            term = bare.rstrip("*").replace('"', "")
            if term:
                terms.append(f'"{term}"' + ("*" if prefix else ""))
    return " ".join(terms) or '""'


def _friendly_errors(fn: Callable[..., str]) -> Callable[..., str]:
    """Return InvalidTimeError's Spanish message as the tool result (not an MCP error,
    whose text would be English and whose details end up in third-party logs)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs) -> str:
        try:
            return fn(*args, **kwargs)
        except InvalidTimeError as exc:
            return str(exc)

    return wrapper


def build_server(settings: Settings, cursor: str = CURSOR):
    from mcp.server import MCPServer
    from mcp.server.mcpserver.utilities.types import Image

    resolved_cursor = validate_cursor(cursor)
    tools = Tools(
        db_path=settings.paths.db,
        cfg=settings.timeline,
        excerpt_chars=settings.audio.excerpt_chars,
        cursor=resolved_cursor,
        spool_dir=settings.paths.audio_spool,
        speakers_cfg=settings.speakers,
        semantic_cfg=settings.semantic,
        models_dir=settings.paths.models,
    )
    server = MCPServer("memorylog", version=__version__, instructions=INSTRUCTIONS)

    @server.tool()
    @_friendly_errors
    def get_timeline(start: str, end: str | None = None, after: str | None = None) -> str:
        """Activity between start and end: merged app blocks, meetings, audio excerpts and totals.

        start/end: ISO 8601 ('2026-09-30T09:00') or a date ('2026-09-30' = whole day),
        local time. If end is omitted: whole day for a date, otherwise until now.
        Long ranges are paginated: the output then ends with the exact call (with
        `after`) that returns the next page.
        """
        return tools.get_timeline(start, end, after)

    @server.tool()
    @_friendly_errors
    def get_audio_transcript(
        start: str,
        end: str | None = None,
        after: str | None = None,
        speaker: str | None = None,
        include_ids: bool = False,
    ) -> str:
        """Full audio transcripts between start and end (same time formats as get_timeline).

        speaker: optional voice/speaker name filter (case-insensitive, or 'mic'/'Tú').
        include_ids: if True, prefix each span with its segment IDs ([#12,#13]) for label_speaker.
        Paginated like get_timeline (follow the `after` call printed at the end).
        Includes a notice if audio chunks are still queued for transcription.
        """
        return tools.get_audio_transcript(
            start, end, after, speaker=speaker, include_ids=include_ids
        )

    @server.tool()
    @_friendly_errors
    def get_speakers() -> str:
        """List enrolled voice profiles with sample counts and attributed audio segment counts."""
        return tools.get_speakers()

    @server.tool()
    @_friendly_errors
    def get_unidentified_voices(
        start: str | None = None,
        end: str | None = None,
        limit: int = 30,
    ) -> str:
        """List recent unidentified audio segments that have voice vectors, across any app.

        Returns segment #id, timestamp, app and transcript excerpt so you can assign names
        using label_speaker(name=..., segment_ids=[...]).
        """
        return tools.get_unidentified_voices(start, end, limit)

    @server.tool()
    @_friendly_errors
    def label_speaker(
        name: str,
        segment_ids: list[int] | None = None,
        meeting_id: int | None = None,
        voice_label: str | None = None,
        enroll: bool = True,
        reidentify: bool = True,
        reidentify_all: bool = False,
    ) -> str:
        """Assign a person's name to voice segments or a clustered 'Voz N' inside a meeting.

        Provide either (meeting_id + voice_label like 'Voz 1') OR segment_ids (from
        get_unidentified_voices or include_ids=True). Creates the voice profile if new,
        enrolls the voice embeddings when enroll=True, and re-identifies matching segments.
        """
        return tools.label_speaker(
            name=name,
            segment_ids=segment_ids,
            meeting_id=meeting_id,
            voice_label=voice_label,
            enroll=enroll,
            reidentify=reidentify,
            reidentify_all=reidentify_all,
        )

    @server.tool()
    @_friendly_errors
    def rename_speaker(old_name: str, new_name: str) -> str:
        """Rename an existing voice profile (preserving all samples and attributed segments)."""
        return tools.rename_speaker(old_name, new_name)

    @server.tool()
    @_friendly_errors
    def get_screen_text(start: str, end: str | None = None, after: str | None = None) -> str:
        """Text read (OCR) from the screenshots taken between start and end.

        One line per screenshot with time, #id, monitor and app; repeated screens are omitted
        and each text is truncated. Use get_screenshot_ocr(shot_id) for the full text of one
        screenshot. Verbose: prefer search, or a short range. Paginated like get_timeline.
        """
        return tools.get_screen_text(start, end, after)

    @server.tool()
    @_friendly_errors
    def get_screenshot_ocr(shot_id: int) -> str:
        """Full untruncated OCR text and metadata for a single screenshot ID (#id)."""
        return tools.get_screenshot_ocr(shot_id)

    @server.tool()
    @_friendly_errors
    def get_meetings(
        start: str | None = None,
        end: str | None = None,
        after: str | None = None,
        limit: int = 10,
    ) -> str:
        """Meetings detected between start and end, with ID, duration, app and audio preview.

        Without `start`: the latest `limit` meetings (1-50), newest first.
        Use get_meeting_transcript(meeting_id) to read the full transcript of one meeting.
        """
        return tools.get_meetings(start, end, after, limit)

    @server.tool()
    @_friendly_errors
    def get_meeting_transcript(
        meeting_id: int,
        after: str | None = None,
        include_ids: bool = False,
        speaker: str | None = None,
    ) -> str:
        """Full audio transcript for a specific meeting ID returned by get_meetings.

        include_ids: if True, prefix each span with its segment IDs ([#12]) for label_speaker.
        speaker: only what this person said ('Ana', 'Voz 2', or 'Tú'/'mic' for the user).
        Paginated via `after` for long calls.
        """
        return tools.get_meeting_transcript(
            meeting_id, after, include_ids=include_ids, speaker=speaker
        )

    @server.tool()
    @_friendly_errors
    def get_screenshot(shot_id: int) -> list[TextContent | ImageContent]:
        """The stored screenshot image for a screenshot ID (#id from get_screen_text/search),
        downscaled to at most 1280 px, plus its time and window. Use it when OCR text is
        not enough (charts, layouts, images)."""
        head, data = tools.get_screenshot(shot_id)
        content: list[TextContent | ImageContent] = [TextContent(type="text", text=head)]
        if data is not None:
            content.append(Image(data=data, format="jpeg").to_image_content())
        return content

    @server.tool()
    @_friendly_errors
    def update_meeting(meeting_id: int, title: str | None = None, notes: str | None = None) -> str:
        """Update a meeting's title and/or summary notes (shown in the Web UI and Markdown).

        Only fields provided (not None) are updated; pass '' to clear a field.
        """
        return tools.update_meeting(meeting_id, title=title, notes=notes)

    @server.tool()
    @_friendly_errors
    def get_context(ts: str, minutes: int = 5) -> str:
        """Surrounding context (±minutes, 1-60) around an ISO 8601 timestamp `ts`.

        Combines meetings, window blocks, full audio transcripts and OCR text in one call
        (ideal for inspecting around a search hit).
        """
        return tools.get_context(ts, minutes)

    @server.tool()
    @_friendly_errors
    def get_stats(start: str, end: str | None = None, group_by: str = "app") -> str:
        """Aggregated activity, meeting and audio stats between start and end.

        group_by: 'app' (default, top applications and percentages), 'day' (one line per
        calendar day) or 'hour' (activity by local hour of day).
        """
        return tools.get_stats(start, end, group_by)

    @server.tool()
    @_friendly_errors
    def get_status() -> str:
        """Collector health (running/paused/idle/stopped), active meeting, spool & OCR queues."""
        return tools.get_status()

    @server.tool()
    @_friendly_errors
    def get_pending(limit: int = 200, after: str | None = None, cursor: str | None = None) -> str:
        """Activity and audio recorded after the cursor. Does NOT advance the cursor.

        limit: max raw window changes / audio segments per page (they are shown merged
        into fewer blocks). after: value from a previous page to fetch the next one.
        cursor: optional cursor name (defaults to this server's configured cursor).
        The output ends with `up_to`; pass it to mark_processed once summarised.
        """
        return tools.get_pending(limit, after, cursor)

    @server.tool()
    @_friendly_errors
    def search(
        query: str,
        start: str | None = None,
        end: str | None = None,
        kind: str = "all",
        app: str | None = None,
        speaker: str | None = None,
        sort: str = "recent",
        after: str | None = None,
        mode: str = "keyword",
    ) -> str:
        """Full-text or semantic search over window titles, audio transcripts, meetings and OCR.

        All terms must match in keyword mode; '"exact phrase"' matches a phrase; 'term*' = prefix.
        kind: 'all' (default), 'title' (🪟), 'audio' (♪) or 'screen' (🖼).
        app: optional process name filter (case-insensitive, e.g. 'code.exe').
        speaker: optional speaker name filter for audio transcripts (e.g. 'Carlos' or 'Tú').
        sort: 'recent' (default, newest first) or 'relevance' (FTS5 BM25 ranking).
        mode: 'keyword' (default, FTS5), 'semantic' (meaning/concept vector search), or 'hybrid'.
        after: pagination cursor printed at the end when there are more results.
        """
        return tools.search(
            query, start, end, kind, app=app, speaker=speaker, sort=sort, after=after, mode=mode
        )

    @server.tool()
    @_friendly_errors
    def mark_processed(up_to: str, cursor: str | None = None) -> str:
        """Advance the cursor to up_to (ISO 8601). Idempotent; never moves back.

        cursor: optional cursor name (defaults to this server's configured cursor).
        """
        return tools.mark_processed(up_to, cursor)

    return server


def run_mcp(settings: Settings, cursor: str = CURSOR) -> int:
    from memorylog.logging_setup import install_excepthooks, setup_logging

    validate_cursor(cursor)
    setup_logging(settings.paths.logs, "mcp.log")
    install_excepthooks()
    log.info("mcp server starting (cursor=%s)", cursor)
    build_server(settings, cursor=cursor).run("stdio")
    return 0
