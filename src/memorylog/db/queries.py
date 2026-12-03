"""Read API used by the MCP server and the Markdown exporter.

The only write allowed outside the collector is advancing a cursor
(`advance_cursor`), which uses its own short-lived read-write connection.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from memorylog.db.schema import connect
from memorylog.models import AudioSegmentRow, Meeting, MeetingRow, SessionRow, SpeakerRow

_SESSION_COLS = "id, start_ts, end_ts, state, process_name, exe_path, window_title, closed"
_AUDIO_COLS_PLAIN = (
    "a.id, a.start_ts, a.end_ts, a.source, a.source_process, a.transcript,"
    " a.language, a.confidence, NULL AS speaker_id, NULL AS speaker_name,"
    " NULL AS speaker_confidence, 0 AS speaker_manual, 0 AS has_embedding"
)
_AUDIO_COLS_V7 = (
    "a.id, a.start_ts, a.end_ts, a.source, a.source_process, a.transcript,"
    " a.language, a.confidence, a.speaker_id, sp.name AS speaker_name,"
    " a.speaker_confidence, a.speaker_manual, (a.embedding IS NOT NULL) AS has_embedding"
)
_MEETING_TITLE_MAX = 200
_MEETING_NOTES_MAX = 10_000


def _row(r: sqlite3.Row) -> SessionRow:
    return SessionRow(
        id=r["id"],
        start_ts=r["start_ts"],
        end_ts=r["end_ts"],
        state=r["state"],
        process_name=r["process_name"],
        exe_path=r["exe_path"],
        window_title=r["window_title"],
        closed=bool(r["closed"]),
    )


def _audio_row(r: sqlite3.Row) -> AudioSegmentRow:
    return AudioSegmentRow(
        id=r["id"],
        start_ts=r["start_ts"],
        end_ts=r["end_ts"],
        source=r["source"],
        source_process=r["source_process"],
        transcript=r["transcript"],
        language=r["language"],
        confidence=r["confidence"],
        speaker_id=r["speaker_id"],
        speaker_name=r["speaker_name"],
        speaker_confidence=r["speaker_confidence"],
        speaker_manual=bool(r["speaker_manual"]),
        has_embedding=bool(r["has_embedding"]),
    )


@dataclass(frozen=True)
class ScreenshotRow:
    id: int
    ts: int
    monitor: int
    file_path: str | None
    ocr_state: str
    ocr_text: str | None
    process_name: str | None
    window_title: str | None


def _shot_row(r: sqlite3.Row) -> ScreenshotRow:
    return ScreenshotRow(
        id=r["id"],
        ts=r["ts"],
        monitor=r["monitor"],
        file_path=r["file_path"],
        ocr_state=r["ocr_state"],
        ocr_text=r["ocr_text"],
        process_name=r["process_name"],
        window_title=r["window_title"],
    )


def _meeting_row(r: sqlite3.Row) -> MeetingRow:
    return MeetingRow(
        id=r["id"],
        start_ts=r["start_ts"],
        end_ts=r["end_ts"],
        app=r["app"],
        closed=bool(r["closed"]),
        service=r["service"],
        title=r["title"],
        notes=r["notes"],
    )


@dataclass(frozen=True)
class SearchHit:
    kind: str
    ts: int
    session: SessionRow | None
    audio: AudioSegmentRow | None
    snippet: str
    shot: ScreenshotRow | None = None
    meeting: MeetingRow | None = None


MIC_ALIASES = ("mic", "micrófono", "microfono")


def app_like_pattern(app: str) -> str:
    """LIKE pattern for a case-insensitive substring match (ESCAPE '\\')."""
    esc = app.strip().lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{esc}%"


class Reader:
    def __init__(self, db_path: Path) -> None:
        self._conn = connect(db_path, readonly=True)
        # The daemon migrates the schema; until it runs, older databases lack columns.
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        self.schema_version = version
        self._has_audio = version >= 2
        self._has_ocr = version >= 3
        self._has_meetings = version >= 4
        self._has_meeting_meta = version >= 6
        self._has_speakers = version >= 7
        self._has_semantic = version >= 8

    def close(self) -> None:
        self._conn.close()

    @property
    def _audio_cols(self) -> str:
        return _AUDIO_COLS_V7 if self._has_speakers else _AUDIO_COLS_PLAIN

    @property
    def _audio_from(self) -> str:
        if self._has_speakers:
            return "audio_segments a LEFT JOIN speakers sp ON sp.id = a.speaker_id"
        return "audio_segments a"

    @property
    def _meeting_cols(self) -> str:
        if self._has_meeting_meta:
            return "id, start_ts, end_ts, app, closed, service, title, notes"
        return "id, start_ts, end_ts, app, closed, NULL AS service, NULL AS title, NULL AS notes"

    def sessions_between(self, start_ts: int, end_ts: int) -> list[SessionRow]:
        """Sessions overlapping [start_ts, end_ts), including the open one."""
        rows = self._conn.execute(
            f"SELECT {_SESSION_COLS} FROM window_sessions"
            " WHERE start_ts < ? AND end_ts > ? ORDER BY start_ts, id",
            (end_ts, start_ts),
        ).fetchall()
        return [_row(r) for r in rows]

    def pending_sessions(self, after_ts: int, limit: int) -> list[SessionRow]:
        """Closed sessions with end_ts > after_ts, oldest first."""
        rows = self._conn.execute(
            f"SELECT {_SESSION_COLS} FROM window_sessions"
            " WHERE closed = 1 AND end_ts > ? ORDER BY end_ts, id LIMIT ?",
            (after_ts, limit),
        ).fetchall()
        return [_row(r) for r in rows]

    def open_sessions(self) -> list[SessionRow]:
        rows = self._conn.execute(
            f"SELECT {_SESSION_COLS} FROM window_sessions WHERE closed = 0 ORDER BY start_ts"
        ).fetchall()
        return [_row(r) for r in rows]

    def meetings_between(self, start_ts: int, end_ts: int) -> list[MeetingRow]:
        if not self._has_meetings:
            return []
        rows = self._conn.execute(
            f"SELECT {self._meeting_cols} FROM meetings"
            " WHERE start_ts < ? AND end_ts > ? ORDER BY start_ts",
            (end_ts, start_ts),
        ).fetchall()
        return [_meeting_row(r) for r in rows]

    def meeting(self, meeting_id: int) -> MeetingRow | None:
        if not self._has_meetings:
            return None
        r = self._conn.execute(
            f"SELECT {self._meeting_cols} FROM meetings WHERE id = ?",
            (meeting_id,),
        ).fetchone()
        return _meeting_row(r) if r else None

    def meeting_by_id(self, meeting_id: int) -> Meeting | None:
        return self.meeting(meeting_id)

    def meetings_recent(
        self,
        limit: int = 100,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> list[Meeting]:
        if not self._has_meetings:
            return []
        sql = f"SELECT {self._meeting_cols} FROM meetings WHERE 1=1"
        params: list[object] = []
        if start_ms is not None:
            sql += " AND end_ts > ?"
            params.append(start_ms)
        if end_ms is not None:
            sql += " AND start_ts < ?"
            params.append(end_ms)
        sql += " ORDER BY start_ts DESC, id DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [_meeting_row(r) for r in rows]

    def open_meetings(self) -> list[MeetingRow]:
        if not self._has_meetings:
            return []
        rows = self._conn.execute(
            f"SELECT {self._meeting_cols} FROM meetings WHERE closed = 0 ORDER BY start_ts"
        ).fetchall()
        return [_meeting_row(r) for r in rows]

    def db_stats(self) -> dict[str, int | None]:
        """Row counts per table, FTS row count, schema version, and timestamp span."""
        ws_row = self._conn.execute(
            "SELECT count(*), MIN(start_ts), MAX(end_ts) FROM window_sessions"
        ).fetchone()
        ss_count = self._conn.execute("SELECT count(*) FROM screenshots").fetchone()[0]
        as_count = (
            self._conn.execute("SELECT count(*) FROM audio_segments").fetchone()[0]
            if self._has_audio
            else 0
        )
        m_count = (
            self._conn.execute("SELECT count(*) FROM meetings").fetchone()[0]
            if self._has_meetings
            else 0
        )
        spk_count = (
            self._conn.execute("SELECT count(*) FROM speakers").fetchone()[0]
            if self._has_speakers
            else 0
        )
        sem_count = (
            self._conn.execute("SELECT count(*) FROM semantic_embeddings").fetchone()[0]
            if self._has_semantic
            else 0
        )
        fts_count = self._conn.execute("SELECT count(*) FROM search_fts").fetchone()[0]
        cur_count = self._conn.execute("SELECT count(*) FROM cursors").fetchone()[0]
        earliest, latest = ws_row[1], ws_row[2]
        if self._has_audio:
            a_span = self._conn.execute(
                "SELECT MIN(start_ts), MAX(end_ts) FROM audio_segments"
            ).fetchone()
            if a_span[0] is not None:
                earliest = a_span[0] if earliest is None else min(earliest, a_span[0])
            if a_span[1] is not None:
                latest = a_span[1] if latest is None else max(latest, a_span[1])
        return {
            "schema_version": self.schema_version,
            "window_sessions": ws_row[0],
            "screenshots": ss_count,
            "audio_segments": as_count,
            "meetings": m_count,
            "speakers": spk_count,
            "semantic_embeddings": sem_count,
            "search_fts": fts_count,
            "cursors": cur_count,
            "earliest_ts": earliest,
            "latest_ts": latest,
        }

    def audio_between(self, start_ts: int, end_ts: int) -> list[AudioSegmentRow]:
        if not self._has_audio:
            return []
        rows = self._conn.execute(
            f"SELECT {self._audio_cols} FROM {self._audio_from}"
            " WHERE a.start_ts < ? AND a.end_ts > ? ORDER BY a.start_ts, a.id",
            (end_ts, start_ts),
        ).fetchall()
        return [_audio_row(r) for r in rows]

    def pending_audio(self, after_id: int, after_ts: int, limit: int) -> list[AudioSegmentRow]:
        """Audio segments not yet processed (by id: transcription lags behind capture).

        Ordered by (end_ts, id) so cursor/pagination cutoffs by `end_ts` never skip
        overlapping segments (e.g. mic + system tracks) across page boundaries.
        """
        if not self._has_audio:
            return []
        rows = self._conn.execute(
            f"SELECT {self._audio_cols} FROM {self._audio_from}"
            " WHERE a.id > ? AND a.end_ts > ? ORDER BY a.end_ts, a.id LIMIT ?",
            (after_id, after_ts, limit),
        ).fetchall()
        return [_audio_row(r) for r in rows]

    def audio_embeddings_between(
        self, start_ts: int, end_ts: int, *, include_assigned: bool = False
    ) -> dict[int, bytes]:
        if not self._has_speakers:
            return {}
        extra = "" if include_assigned else " AND speaker_id IS NULL"
        rows = self._conn.execute(
            "SELECT id, embedding FROM audio_segments"
            f" WHERE start_ts < ? AND end_ts > ? AND source = 'system'"
            f" AND embedding IS NOT NULL{extra} ORDER BY start_ts, id",
            (end_ts, start_ts),
        ).fetchall()
        return {int(r["id"]): bytes(r["embedding"]) for r in rows}

    def recent_unidentified_audio(
        self,
        limit: int = 50,
        start_ts: int | None = None,
        end_ts: int | None = None,
    ) -> list[AudioSegmentRow]:
        """Most recent system audio segments with stored embeddings and no assigned speaker."""
        if not self._has_speakers:
            return []
        clauses = ["a.source = 'system'", "a.embedding IS NOT NULL", "a.speaker_id IS NULL"]
        params: list[object] = []
        if start_ts is not None:
            clauses.append("a.end_ts > ?")
            params.append(start_ts)
        if end_ts is not None:
            clauses.append("a.start_ts < ?")
            params.append(end_ts)
        params.append(max(1, min(limit, 500)))
        rows = self._conn.execute(
            f"SELECT {self._audio_cols} FROM {self._audio_from}"
            f" WHERE {' AND '.join(clauses)}"
            " ORDER BY a.start_ts DESC, a.id DESC LIMIT ?",
            params,
        ).fetchall()
        return [_audio_row(r) for r in rows]

    def speakers_list(self) -> list[SpeakerRow]:
        if not self._has_speakers:
            return []
        rows = self._conn.execute(
            "SELECT s.id, s.name, s.sample_count, s.model, s.created_ts, s.updated_ts,"
            " COUNT(a.id) AS segment_count"
            " FROM speakers s LEFT JOIN audio_segments a ON a.speaker_id = s.id"
            " GROUP BY s.id ORDER BY LOWER(s.name), s.id"
        ).fetchall()
        return [
            SpeakerRow(
                id=r["id"],
                name=r["name"],
                sample_count=r["sample_count"],
                segment_count=r["segment_count"],
                model=r["model"],
                created_ts=r["created_ts"],
                updated_ts=r["updated_ts"],
            )
            for r in rows
        ]

    def speaker_stats(self) -> dict[str, int]:
        if not self._has_speakers:
            return {"speakers": 0, "with_embedding": 0, "identified": 0}
        sp_count = self._conn.execute("SELECT count(*) FROM speakers").fetchone()[0]
        row = self._conn.execute(
            "SELECT"
            " SUM(CASE WHEN embedding IS NOT NULL THEN 1 ELSE 0 END),"
            " SUM(CASE WHEN speaker_id IS NOT NULL THEN 1 ELSE 0 END)"
            " FROM audio_segments WHERE source = 'system'"
        ).fetchone()
        return {
            "speakers": int(sp_count),
            "with_embedding": int(row[0] or 0),
            "identified": int(row[1] or 0),
        }

    def cursor(self, name: str) -> tuple[int, int]:
        row = self._conn.execute(
            "SELECT last_ts, last_id FROM cursors WHERE name = ?", (name,)
        ).fetchone()
        return (row["last_ts"], row["last_id"]) if row else (0, 0)

    def audio_cursor(self, name: str) -> int:
        if not self._has_audio:
            return 0
        row = self._conn.execute(
            "SELECT last_audio_id FROM cursors WHERE name = ?", (name,)
        ).fetchone()
        return row["last_audio_id"] if row else 0

    # -- screenshots / OCR ------------------------------------------------------

    def screenshots_between(self, start_ts: int, end_ts: int) -> list[ScreenshotRow]:
        state = "s.ocr_state" if self._has_ocr else "'none'"
        rows = self._conn.execute(
            f"SELECT s.id, s.ts, s.monitor, s.file_path, {state} AS ocr_state, s.ocr_text,"
            " w.process_name, w.window_title"
            " FROM screenshots s LEFT JOIN window_sessions w ON w.id = s.window_session_id"
            " WHERE s.ts >= ? AND s.ts < ? ORDER BY s.ts, s.id",
            (start_ts, end_ts),
        ).fetchall()
        return [_shot_row(r) for r in rows]

    def screenshot(self, shot_id: int) -> ScreenshotRow | None:
        state = "s.ocr_state" if self._has_ocr else "'none'"
        r = self._conn.execute(
            f"SELECT s.id, s.ts, s.monitor, s.file_path, {state} AS ocr_state, s.ocr_text,"
            " w.process_name, w.window_title"
            " FROM screenshots s LEFT JOIN window_sessions w ON w.id = s.window_session_id"
            " WHERE s.id = ?",
            (shot_id,),
        ).fetchone()
        return _shot_row(r) if r else None

    def screenshot_at(self, ts: int, max_age_ms: int = 120_000) -> ScreenshotRow | None:
        """Latest screenshot taken at or before ts (within max_age_ms)."""
        r = self._conn.execute(
            "SELECT id FROM screenshots WHERE ts <= ? AND ts >= ?"
            " ORDER BY ts DESC, id DESC LIMIT 1",
            (ts, ts - max_age_ms),
        ).fetchone()
        return self.screenshot(r["id"]) if r else None

    def last_text_before(self, shot: ScreenshotRow) -> str | None:
        """For a screenshot marked 'same', the text it repeats."""
        if not self._has_ocr:
            return None
        r = self._conn.execute(
            "SELECT ocr_text FROM screenshots WHERE monitor = ? AND id < ?"
            " AND ocr_state = 'done' ORDER BY id DESC LIMIT 1",
            (shot.monitor, shot.id),
        ).fetchone()
        return r["ocr_text"] if r else None

    def ocr_counts(self) -> dict[str, int]:
        if not self._has_ocr:
            return {}
        rows = self._conn.execute(
            "SELECT ocr_state, count(*) AS n FROM screenshots GROUP BY ocr_state"
        ).fetchall()
        return {r["ocr_state"]: r["n"] for r in rows}

    def ocr_stats(self, since_ts: int) -> dict:
        if not self._has_ocr:
            return {"counts": {}, "last_hour": 0, "last_ts": None, "oldest_pending_ts": None}
        last_hour = self._conn.execute(
            "SELECT count(*) FROM screenshots WHERE ts >= ? AND ocr_state IN ('done', 'same')",
            (since_ts,),
        ).fetchone()[0]
        last_ts = self._conn.execute(
            "SELECT MAX(ts) FROM screenshots WHERE ocr_state IN ('done', 'same')"
        ).fetchone()[0]
        oldest_pending = self._conn.execute(
            "SELECT MIN(ts) FROM screenshots WHERE ocr_state = 'pending'"
        ).fetchone()[0]
        return {
            "counts": self.ocr_counts(),
            "last_hour": last_hour,
            "last_ts": last_ts,
            "oldest_pending_ts": oldest_pending,
        }

    def audio_stats(self, since_ts: int) -> dict:
        if not self._has_audio:
            return {"segments_last_hour": 0, "speech_seconds_last_hour": 0, "last_ts": None}
        row = self._conn.execute(
            "SELECT count(*), COALESCE(SUM(end_ts - start_ts), 0) FROM audio_segments"
            " WHERE start_ts >= ?",
            (since_ts,),
        ).fetchone()
        last = self._conn.execute("SELECT MAX(end_ts) FROM audio_segments").fetchone()[0]
        return {
            "segments_last_hour": row[0],
            "speech_seconds_last_hour": round(row[1] / 1000),
            "last_ts": last,
        }

    def session_at(self, ts: int) -> SessionRow | None:
        r = self._conn.execute(
            f"SELECT {_SESSION_COLS} FROM window_sessions"
            " WHERE start_ts <= ? AND end_ts >= ? ORDER BY start_ts DESC LIMIT 1",
            (ts, ts),
        ).fetchone()
        return _row(r) if r else None

    def last_activity_ts(self) -> int | None:
        r = self._conn.execute("SELECT MAX(end_ts) FROM window_sessions").fetchone()
        return r[0]

    # -- search -----------------------------------------------------------------

    def search(
        self,
        query: str,
        start_ts: int | None,
        end_ts: int | None,
        limit: int,
        kinds: tuple[str, ...] | None = None,
        *,
        app: str | None = None,
        speaker: str | None = None,
        sort: str = "recent",
        after: int | None = None,
        offset: int = 0,
    ) -> list[SearchHit]:
        sql = (
            "SELECT f.kind, f.ts, f.ref_id,"
            " snippet(search_fts, 3, '[', ']', '…', 12) AS snip"
            " FROM search_fts f WHERE search_fts MATCH ?"
        )
        params: list[object] = [query]
        if kinds:
            sql += f" AND f.kind IN ({','.join('?' * len(kinds))})"
            params.extend(kinds)
        if start_ts is not None:
            sql += " AND f.ts >= ?"
            params.append(start_ts)
        if end_ts is not None:
            sql += " AND f.ts < ?"
            params.append(end_ts)
        if after is not None and sort == "recent":
            sql += " AND f.ts < ?"
            params.append(after)
        if speaker and speaker.strip():
            spk_low = speaker.strip().lower()
            if not self._has_audio:
                return []
            if spk_low in ("mic", "micrófono", "microfono", "tú", "tu", "yo"):
                sql += (
                    " AND f.kind = 'audio' AND EXISTS ("
                    " SELECT 1 FROM audio_segments a"
                    " WHERE a.id = f.ref_id AND a.source = 'mic')"
                )
            elif self._has_speakers:
                sql += (
                    " AND f.kind = 'audio' AND EXISTS ("
                    " SELECT 1 FROM audio_segments a"
                    " JOIN speakers sp ON sp.id = a.speaker_id"
                    " WHERE a.id = f.ref_id AND LOWER(sp.name) = ?)"
                )
                params.append(spk_low)
            else:
                return []
        if app and app.strip():
            # Case-insensitive substring ("teams" matches "ms-teams.exe"): the same rule
            # as the semantic search, the MCP tool and the web UI.
            app_low = app.strip().lower()
            like = app_like_pattern(app_low)
            app_clauses = [
                "(f.kind = 'title' AND EXISTS ("
                " SELECT 1 FROM window_sessions w"
                " WHERE w.id = f.ref_id AND LOWER(w.process_name) LIKE ? ESCAPE '\\'))",
                "(f.kind = 'ocr' AND EXISTS ("
                " SELECT 1 FROM screenshots s"
                " JOIN window_sessions w ON w.id = s.window_session_id"
                " WHERE s.id = f.ref_id AND LOWER(w.process_name) LIKE ? ESCAPE '\\'))",
            ]
            params.extend([like, like])
            if self.schema_version >= 9:
                app_clauses.append(
                    "(f.kind = 'meeting' AND EXISTS ("
                    " SELECT 1 FROM meetings m WHERE m.id = f.ref_id"
                    " AND (LOWER(m.app) LIKE ? ESCAPE '\\'"
                    " OR LOWER(coalesce(m.service, '')) LIKE ? ESCAPE '\\')))"
                )
                params.extend([like, like])
            if self._has_audio:
                if app_low in MIC_ALIASES:
                    app_clauses.append(
                        "(f.kind = 'audio' AND EXISTS ("
                        " SELECT 1 FROM audio_segments a"
                        " WHERE a.id = f.ref_id AND a.source = 'mic'))"
                    )
                else:
                    app_clauses.append(
                        "(f.kind = 'audio' AND EXISTS ("
                        " SELECT 1 FROM audio_segments a"
                        " WHERE a.id = f.ref_id AND LOWER(a.source_process) LIKE ? ESCAPE '\\'))"
                    )
                    params.append(like)
            sql += " AND (" + " OR ".join(app_clauses) + ")"
        if sort == "relevance":
            sql += " ORDER BY bm25(search_fts) ASC, f.ts DESC LIMIT ?"
        else:
            sql += " ORDER BY f.ts DESC, f.rowid ASC LIMIT ?"
        params.append(limit)
        if offset > 0:
            sql += " OFFSET ?"
            params.append(offset)
        rows = self._conn.execute(sql, params).fetchall()
        title_ids = [r["ref_id"] for r in rows if r["kind"] == "title"]
        audio_ids = [r["ref_id"] for r in rows if r["kind"] == "audio"] if self._has_audio else []
        ocr_ids = [r["ref_id"] for r in rows if r["kind"] == "ocr"]
        meeting_ids = [r["ref_id"] for r in rows if r["kind"] == "meeting"]

        sessions_by_id: dict[int, SessionRow] = {}
        if title_ids:
            ph = ",".join("?" * len(title_ids))
            for s in self._conn.execute(
                f"SELECT {_SESSION_COLS} FROM window_sessions WHERE id IN ({ph})", title_ids
            ).fetchall():
                sessions_by_id[s["id"]] = _row(s)

        audio_by_id: dict[int, AudioSegmentRow] = {}
        if audio_ids:
            ph = ",".join("?" * len(audio_ids))
            for a in self._conn.execute(
                f"SELECT {self._audio_cols} FROM {self._audio_from} WHERE a.id IN ({ph})",
                audio_ids,
            ).fetchall():
                audio_by_id[a["id"]] = _audio_row(a)

        shots_by_id: dict[int, ScreenshotRow] = {}
        if ocr_ids:
            state = "s.ocr_state" if self._has_ocr else "'none'"
            ph = ",".join("?" * len(ocr_ids))
            for sh in self._conn.execute(
                f"SELECT s.id, s.ts, s.monitor, s.file_path, {state} AS ocr_state, s.ocr_text,"
                " w.process_name, w.window_title"
                " FROM screenshots s LEFT JOIN window_sessions w ON w.id = s.window_session_id"
                f" WHERE s.id IN ({ph})",
                ocr_ids,
            ).fetchall():
                shots_by_id[sh["id"]] = _shot_row(sh)

        meetings_by_id: dict[int, MeetingRow] = {}
        for mid in meeting_ids:
            m = self.meeting(mid)
            if m is not None:
                meetings_by_id[mid] = m

        hits = []
        for r in rows:
            kind = r["kind"]
            ref_id = r["ref_id"]
            session = sessions_by_id.get(ref_id) if kind == "title" else None
            audio = audio_by_id.get(ref_id) if kind == "audio" else None
            shot = shots_by_id.get(ref_id) if kind == "ocr" else None
            meeting = meetings_by_id.get(ref_id) if kind == "meeting" else None
            if kind == "meeting" and meeting is None:
                continue
            hits.append(
                SearchHit(
                    kind=kind,
                    ts=r["ts"],
                    session=session,
                    audio=audio,
                    snippet=r["snip"],
                    shot=shot,
                    meeting=meeting,
                )
            )
        return hits


def advance_cursor(db_path: Path, name: str, up_to_ts: int, now_ts: int) -> int:
    """Move a cursor forward; idempotent and never moves backwards.

    Sessions: the target is clamped to `now` and to the start of any still-open
    session, so a session that is later trimmed (e.g. backdated idle) is never skipped.
    Audio: tracked by id because transcription lags behind capture; the cursor
    covers the longest run of ids whose segments all end before the target
    (clamped to `now` only). Segments transcribed later get higher ids and stay pending.
    Returns the resulting session cursor timestamp.
    """
    conn = connect(db_path)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            has_audio = conn.execute("PRAGMA user_version").fetchone()[0] >= 2
            row = conn.execute("SELECT * FROM cursors WHERE name = ?", (name,)).fetchone()
            current = row["last_ts"] if row else 0
            current_audio = row["last_audio_id"] if row and has_audio else 0
            limit = now_ts
            open_start = conn.execute(
                "SELECT MIN(start_ts) FROM window_sessions WHERE closed = 0"
            ).fetchone()[0]
            if open_start is not None:
                limit = min(limit, open_start)
            target = max(current, min(up_to_ts, limit))
            last_id = conn.execute(
                "SELECT COALESCE(MAX(id), 0) FROM window_sessions WHERE closed = 1 AND end_ts <= ?",
                (target,),
            ).fetchone()[0]
            if not has_audio:
                conn.execute(
                    "INSERT INTO cursors (name, last_ts, last_id) VALUES (?, ?, ?)"
                    " ON CONFLICT (name) DO UPDATE SET last_ts = excluded.last_ts,"
                    " last_id = excluded.last_id",
                    (name, target, last_id),
                )
                return target
            # Contiguous id prefix: stop right before the first segment that ends
            # after the target, so ids and end times need not be in the same order.
            audio_target = min(up_to_ts, now_ts)
            first_later = conn.execute(
                "SELECT MIN(id) FROM audio_segments WHERE id > ? AND end_ts > ?",
                (current_audio, audio_target),
            ).fetchone()[0]
            if first_later is None:
                prefix_end = conn.execute(
                    "SELECT COALESCE(MAX(id), 0) FROM audio_segments"
                ).fetchone()[0]
            else:
                prefix_end = first_later - 1
            last_audio_id = max(current_audio, prefix_end)
            conn.execute(
                "INSERT INTO cursors (name, last_ts, last_id, last_audio_id) VALUES (?, ?, ?, ?)"
                " ON CONFLICT (name) DO UPDATE SET last_ts = excluded.last_ts,"
                " last_id = excluded.last_id, last_audio_id = excluded.last_audio_id",
                (name, target, last_id, last_audio_id),
            )
            return target
    finally:
        conn.close()


def update_meeting_meta(
    db_path: Path, meeting_id: int, title: str | None, notes: str | None
) -> bool:
    """Update user-editable title and notes on a meeting row (narrow UI write exception).

    Returns False if the DB is pre-v6 or the meeting does not exist. Raises ValueError
    if title/notes exceed length limits.
    """
    clean_title = title.strip() if title is not None else None
    if clean_title == "":
        clean_title = None
    clean_notes = notes.strip() if notes is not None else None
    if clean_notes == "":
        clean_notes = None
    if clean_title is not None and len(clean_title) > _MEETING_TITLE_MAX:
        raise ValueError(f"El título no puede superar {_MEETING_TITLE_MAX} caracteres.")
    if clean_notes is not None and len(clean_notes) > _MEETING_NOTES_MAX:
        raise ValueError(f"Las notas no pueden superar {_MEETING_NOTES_MAX} caracteres.")

    conn = connect(db_path)
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version < 6:
            return False
        with conn:
            cur = conn.execute(
                "UPDATE meetings SET title = ?, notes = ? WHERE id = ?",
                (clean_title, clean_notes, meeting_id),
            )
            if cur.rowcount == 0:
                return False
            if version >= 9:
                # Keep the keyword index in step (FTS kind 'meeting', since v9).
                conn.execute(
                    "DELETE FROM search_fts WHERE kind = 'meeting' AND ref_id = ?", (meeting_id,)
                )
                text = "\n".join(p for p in (clean_title, clean_notes) if p)
                if text:
                    start = conn.execute(
                        "SELECT start_ts FROM meetings WHERE id = ?", (meeting_id,)
                    ).fetchone()[0]
                    conn.execute(
                        "INSERT INTO search_fts (kind, ref_id, ts, text)"
                        " VALUES ('meeting', ?, ?, ?)",
                        (meeting_id, start, text),
                    )
            if version >= 8:
                # The semantic vector describes the old text: drop it so the next
                # (incremental) indexing run embeds the new title/notes.
                conn.execute(
                    "DELETE FROM semantic_embeddings WHERE kind = 'meeting' AND ref_id = ?",
                    (meeting_id,),
                )
            return True
    finally:
        conn.close()
