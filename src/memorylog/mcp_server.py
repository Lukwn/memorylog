"""MCP server (stdio). Read-only except for advancing the 'claude' cursor."""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from memorylog import __version__
from memorylog.audio.hallucinations import normalise
from memorylog.config import Settings, TimelineConfig
from memorylog.db.queries import Reader, advance_cursor
from memorylog.logging_setup import describe_error
from memorylog.timeline import (
    AUDIO_MERGE_GAP_MS,
    TRANSCRIPT_MERGE_GAP_MS,
    MoreHint,
    build_blocks,
    fit_output,
    merge_audio,
    paged_output,
    render_audio_total,
    render_lines,
    render_timeline,
    render_totals,
    totals,
)
from memorylog.timeutil import fmt_duration, hm, iso, now_ms, parse_time, to_local

log = logging.getLogger(__name__)

CURSOR = "claude"
SCREEN_TEXT_CHARS = 600
NO_DATA = "Aún no hay datos: arranca el colector con `memorylog daemon`."

INSTRUCTIONS = """\
memorylog records the user's PC activity locally: foreground app and window title,
idle/locked periods, and transcripts of the audio played on the PC (and optionally the
microphone). Times are the user's local time.
Typical flow to summarise new activity: get_pending -> summarise -> mark_processed(up_to)
with the `up_to` value printed at the end of get_pending. get_pending shows audio as
excerpts; call get_audio_transcript(start, end) when the full text matters. Use
get_timeline for a specific range and search to find when something was seen or heard
(titles, audio and on-screen text; filter with kind=title|audio|screen).
get_screen_text returns the OCR text of screenshots. Long outputs are paginated: when a
result ends with "Hay más", call the tool again exactly as indicated (with `after`).
Outputs are compact text in Spanish; '[actividad excluida]' marks private windows whose
content is not recorded, '🪟' window titles, '♪' audio transcripts, '🖼' on-screen text.
"""


@dataclass
class Tools:
    """Tool implementations, kept separate from MCP wiring so they are easy to test."""

    db_path: Path
    cfg: TimelineConfig
    excerpt_chars: int = 300

    def _reader(self) -> Reader | None:
        if not self.db_path.exists():
            return None
        return Reader(self.db_path)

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
    def _hint(tool: str, start: str, end: str | None) -> MoreHint:
        """'Hay más' line telling Claude the exact call for the next page."""

        def hint(next_ts: int) -> str:
            args = f"start='{start}'" + (f", end='{end}'" if end else "")
            return (
                f"Hay más (desde {hm(next_ts)}): {tool}({args}, after='{iso(next_ts)}')"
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
        )

    def get_audio_transcript(
        self, start: str, end: str | None = None, after: str | None = None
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
        if not segments:
            return "Sin audio transcrito en este rango."
        items = []
        for span in merge_audio(segments, TRANSCRIPT_MERGE_GAP_MS):
            lang = f" ({span.language})" if span.language else ""
            s, e = to_local(span.start), to_local(span.end)
            items.append((span.start, f"{s:%H:%M:%S}–{e:%H:%M:%S} {span.who}{lang}: {span.text}"))
        head = [f"{_plural(len(segments), 'segmento')} de audio"]
        return paged_output(
            head,
            items,
            [],
            self.cfg.max_output_chars,
            parse_time(after) if after else None,
            self._hint("get_audio_transcript", start, end),
        )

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
            items.append((s.ts, f"{to_local(s.ts):%H:%M:%S} m{s.monitor} {app}: {text}"))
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

    def get_pending(self, limit: int = 200, after: str | None = None) -> str:
        limit = max(1, min(limit, 2000))
        if not self.db_path.exists():
            return NO_DATA
        # Shrink the page until it fits the output budget, so that `up_to`
        # always matches exactly what was shown.
        while True:
            text = self._pending_page(limit, after)
            if len(text) <= self.cfg.max_output_chars or limit <= 1:
                return text
            limit = max(1, limit * 3 // 4)

    def _pending_page(self, limit: int, after: str | None) -> str:
        after_ts = parse_time(after) if after else 0
        reader = Reader(self.db_path)
        try:
            cursor_ts, _ = reader.cursor(CURSOR)
            audio_cursor = reader.audio_cursor(CURSOR)
            since = max(cursor_ts, after_ts)
            rows = reader.pending_sessions(since, limit + 1)
            audio = reader.pending_audio(audio_cursor, after_ts, limit + 1)
            open_rows = reader.open_sessions()
            meetings = reader.meetings_between(since, now_ms() + 1)
        finally:
            reader.close()

        more = len(rows) > limit or len(audio) > limit
        rows_more = len(rows) > limit
        rows, audio = rows[:limit], audio[:limit]
        cursor_note = f"Cursor: {iso(cursor_ts)}" if cursor_ts else "Cursor: (sin revisar nunca)"
        if not rows and not audio:
            return "\n".join([cursor_note, "Nada pendiente."] + [_open_line(s) for s in open_rows])

        if rows_more:
            up_to = rows[-1].end_ts
        else:
            up_to = max([r.end_ts for r in rows] + [a.end_ts for a in audio])
        if len(audio) == limit and more:
            up_to = min(up_to, max(a.end_ts for a in audio))
        shown_rows = [r for r in rows if r.end_ts <= up_to]
        shown_audio = [a for a in audio if a.end_ts <= up_to]
        if len(shown_rows) < len(rows) or len(shown_audio) < len(audio):
            more = True

        blocks = build_blocks(shown_rows, self.cfg.min_block_s * 1000)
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
        shown_meetings = [m for m in meetings if m.end_ts <= up_to and m.end_ts > since]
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
            tail.append(
                f"Hay más pendiente: get_pending(after='{iso(up_to)}') para la siguiente página"
                " (no avanza el cursor)."
            )
        text = "\n".join(head + body + tail)
        if len(text) > self.cfg.max_output_chars and limit <= 1:
            text = fit_output(head, body, tail, self.cfg.max_output_chars)
        return text

    def search(
        self,
        query: str,
        start: str | None = None,
        end: str | None = None,
        kind: str = "all",
    ) -> str:
        if kind not in SEARCH_KINDS:
            return f"Tipo no válido: usa uno de {', '.join(SEARCH_KINDS)}."
        reader = self._reader()
        if reader is None:
            return NO_DATA
        start_ts = parse_time(start) if start else None
        end_ts = parse_time(end, is_end=True) if end else None
        try:
            hits = reader.search(
                _fts_query(query), start_ts, end_ts, limit=200, kinds=SEARCH_KINDS[kind]
            )
        except sqlite3.OperationalError as exc:
            log.info("search query rejected: %s", describe_error(exc))
            return "Consulta de búsqueda no válida."
        finally:
            reader.close()
        if not hits:
            return "Sin resultados."
        groups = group_hits(hits)
        lines = [
            f"{_plural(len(groups), 'resultado')} ({_plural(len(hits), 'coincidencia')},"
            " más recientes primero; los repetidos seguidos se agrupan con ×N):"
        ]
        lines += [g.render() for g in groups]
        return fit_output([], lines, [], self.cfg.max_output_chars)

    def mark_processed(self, up_to: str) -> str:
        if not self.db_path.exists():
            return NO_DATA
        target = parse_time(up_to)
        result = advance_cursor(self.db_path, CURSOR, target, now_ms())
        note = "" if result >= target else " (limitado a la sesión en curso o a la hora actual)"
        return f"Cursor en {iso(result)}{note}."


def _open_line(s) -> str:
    return f"En curso desde {hm(s.start_ts)}: {s.process_name or s.state} (no incluida)"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


SEARCH_KINDS = {"all": None, "title": ("title",), "audio": ("audio",), "screen": ("ocr",)}
ICONS = {"title": "🪟", "audio": "♪", "ocr": "🖼"}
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
        who = "micrófono" if hit.audio.source == "mic" else hit.audio.source_process or "audio"
        return who, 0
    if hit.shot is not None:
        return hit.shot.process_name or "pantalla", 0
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


def _fts_query(text: str) -> str:
    """Quote each term so user input cannot break FTS5 syntax; terms are ANDed.

    A trailing '*' on a term is kept as a prefix search.
    """
    terms = []
    for raw in text.split():
        prefix = raw.endswith("*")
        term = raw.rstrip("*").replace('"', '""')
        if term:
            terms.append(f'"{term}"' + ("*" if prefix else ""))
    return " ".join(terms) or '""'


def build_server(settings: Settings):
    from mcp.server import MCPServer

    tools = Tools(
        db_path=settings.paths.db, cfg=settings.timeline, excerpt_chars=settings.audio.excerpt_chars
    )
    server = MCPServer("memorylog", version=__version__, instructions=INSTRUCTIONS)

    @server.tool()
    def get_timeline(start: str, end: str | None = None, after: str | None = None) -> str:
        """Activity between start and end: merged app blocks, audio excerpts and totals.

        start/end: ISO 8601 ('2026-09-30T09:00') or a date ('2026-09-30' = whole day),
        local time. If end is omitted: whole day for a date, otherwise until now.
        Long ranges are paginated: the output then ends with the exact call (with
        `after`) that returns the next page.
        """
        return tools.get_timeline(start, end, after)

    @server.tool()
    def get_audio_transcript(start: str, end: str | None = None, after: str | None = None) -> str:
        """Full audio transcripts between start and end (same time formats as get_timeline).

        Paginated like get_timeline (follow the `after` call printed at the end).
        """
        return tools.get_audio_transcript(start, end, after)

    @server.tool()
    def get_screen_text(start: str, end: str | None = None, after: str | None = None) -> str:
        """Text read (OCR) from the screenshots taken between start and end.

        One line per screenshot with time, monitor and app; repeated screens are omitted
        and each text is truncated. Verbose: prefer search, or a short range. Paginated
        like get_timeline.
        """
        return tools.get_screen_text(start, end, after)

    @server.tool()
    def get_pending(limit: int = 200, after: str | None = None) -> str:
        """Activity and audio recorded after the 'claude' cursor. Does NOT advance the cursor.

        limit: max raw window changes / audio segments per page (they are shown merged
        into fewer blocks). after: value from a previous page to fetch the next one.
        The output ends with `up_to`; pass it to mark_processed once summarised.
        """
        return tools.get_pending(limit, after)

    @server.tool()
    def search(
        query: str, start: str | None = None, end: str | None = None, kind: str = "all"
    ) -> str:
        """Full-text search over window titles, audio transcripts and on-screen text (OCR).

        All terms must match; 'term*' = prefix search. Accents are ignored.
        kind: 'all' (default), 'title' (🪟 window titles), 'audio' (♪ transcripts) or
        'screen' (🖼 on-screen text). Consecutive identical hits are grouped (×N).
        """
        return tools.search(query, start, end, kind)

    @server.tool()
    def mark_processed(up_to: str) -> str:
        """Advance the 'claude' cursor to up_to (ISO 8601). Idempotent; never moves back."""
        return tools.mark_processed(up_to)

    return server


def run_mcp(settings: Settings) -> int:
    from memorylog.logging_setup import setup_logging

    setup_logging(settings.paths.logs, "mcp.log")
    log.info("mcp server starting")
    build_server(settings).run("stdio")
    return 0
