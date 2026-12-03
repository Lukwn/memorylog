"""Write API: the collector daemon is the writer of events; the CLI opens a Store only
for explicit maintenance commands (purge, speakers enroll, search index)."""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from memorylog.db.schema import connect, migrate
from memorylog.db.speakers import (
    apply_short_segment_continuity,
    load_profiles_conn,
    recompute_centroid,
)
from memorylog.logging_setup import describe_error
from memorylog.models import Activity
from memorylog.timeutil import now_ms, to_local

log = logging.getLogger(__name__)
_SQL_CHUNK = 400


@dataclass(frozen=True)
class PurgeSummary:
    sessions: int = 0
    screenshots: int = 0
    audio_segments: int = 0
    meetings: int = 0
    fts_rows: int = 0
    files_removed: int = 0
    dry_run: bool = True
    days: tuple[date, ...] = ()  # local days touched (for refreshing Markdown exports)

    @property
    def total_rows(self) -> int:
        return self.sessions + self.screenshots + self.audio_segments + self.meetings


def _chunks(items: list, size: int = _SQL_CHUNK):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _local_days(start_ts: int | None, end_ts: int | None) -> list[date]:
    """Local calendar days covered by [start_ts, end_ts] (capped at 62 days)."""
    if start_ts is None:
        return []
    first = to_local(start_ts).date()
    last = to_local(end_ts if end_ts is not None and end_ts >= start_ts else start_ts).date()
    out: list[date] = []
    day = first
    while day <= last and len(out) < 62:
        out.append(day)
        day += timedelta(days=1)
    return out


def _matches_process(candidate: str | None, proc_low: str) -> bool:
    if not candidate:
        return False
    low = candidate.strip().lower()
    if low == proc_low:
        return True
    stem = proc_low.removesuffix(".exe")
    return bool(stem) and (low == stem or low.removesuffix(".exe") == stem)


class Store:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn = connect(db_path)
        self._lock = threading.Lock()
        migrate(self._conn)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def open_session(self, start_ts: int, activity: Activity) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO window_sessions"
                " (start_ts, end_ts, state, process_name, exe_path, window_title, closed)"
                " VALUES (?, ?, ?, ?, ?, ?, 0)",
                (
                    start_ts,
                    start_ts,
                    activity.state,
                    activity.process_name,
                    activity.exe_path,
                    activity.title,
                ),
            )
            session_id = cur.lastrowid
            if activity.state == "active" and (activity.title or activity.process_name):
                text = " ".join(p for p in (activity.title, activity.process_name) if p)
                self._conn.execute(
                    "INSERT INTO search_fts (kind, ref_id, ts, text) VALUES ('title', ?, ?, ?)",
                    (session_id, start_ts, text),
                )
            return session_id

    def touch_session(self, session_id: int, end_ts: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE window_sessions SET end_ts = ? WHERE id = ? AND closed = 0",
                (end_ts, session_id),
            )

    def close_session(self, session_id: int, end_ts: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                # closed = 0: a retry after a failed open_session must not stretch a
                # session that was already closed.
                "UPDATE window_sessions SET end_ts = MAX(start_ts, ?), closed = 1"
                " WHERE id = ? AND closed = 0",
                (end_ts, session_id),
            )

    def close_dangling(self) -> int:
        """Close sessions (and meetings) left open by a crash, at their last heartbeat."""
        with self._lock, self._conn:
            self._conn.execute("UPDATE meetings SET closed = 1 WHERE closed = 0")
            return self._conn.execute(
                "UPDATE window_sessions SET closed = 1 WHERE closed = 0"
            ).rowcount

    def open_meeting(self, start_ts: int, app: str, service: str | None = None) -> int:
        with self._lock, self._conn:
            return self._conn.execute(
                "INSERT INTO meetings (start_ts, end_ts, app, service, closed)"
                " VALUES (?, ?, ?, ?, 0)",
                (start_ts, start_ts, app, service),
            ).lastrowid

    def touch_meeting(self, meeting_id: int, end_ts: int, closed: bool = False) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE meetings SET end_ts = MAX(start_ts, ?), closed = ? WHERE id = ?",
                (end_ts, int(closed), meeting_id),
            )

    def add_screenshot(
        self,
        ts: int,
        monitor: int,
        rel_path: str,
        phash: str,
        session_id: int | None,
        ocr_pending: bool = False,
    ) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO screenshots"
                " (ts, monitor, file_path, phash, window_session_id, ocr_state)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (ts, monitor, rel_path, phash, session_id, "pending" if ocr_pending else "none"),
            )
            return cur.lastrowid

    def pending_ocr(self, limit: int) -> list[tuple[int, int, int, str | None]]:
        """(id, ts, monitor, file_path) of screenshots waiting for OCR, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, monitor, file_path FROM screenshots"
                " WHERE ocr_state = 'pending' ORDER BY id LIMIT ?",
                (limit,),
            ).fetchall()
        return [(r["id"], r["ts"], r["monitor"], r["file_path"]) for r in rows]

    def set_ocr_result(self, shot_id: int, state: str, text: str | None = None) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE screenshots SET ocr_state = ?, ocr_text = ? WHERE id = ?",
                (state, text, shot_id),
            )
            if state == "done" and text:
                ts = self._conn.execute(
                    "SELECT ts FROM screenshots WHERE id = ?", (shot_id,)
                ).fetchone()["ts"]
                self._conn.execute(
                    "INSERT INTO search_fts (kind, ref_id, ts, text) VALUES ('ocr', ?, ?, ?)",
                    (shot_id, ts, text),
                )

    def ocr_state(self, shot_id: int) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT ocr_state FROM screenshots WHERE id = ?", (shot_id,)
            ).fetchone()
        return row["ocr_state"] if row else None

    def last_ocr_text(self, monitor: int) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT ocr_text FROM screenshots WHERE monitor = ? AND ocr_state = 'done'"
                " ORDER BY id DESC LIMIT 1",
                (monitor,),
            ).fetchone()
        return row["ocr_text"] if row else None

    def add_audio_segments(
        self,
        chunk_key: str,
        source: str,
        source_process: str | None,
        language: str | None,
        segments: list[tuple],
    ) -> int:
        """Insert audio segment rows (4-tuples or 7-tuples with speaker/embedding); idempotent."""
        inserted = 0
        with self._lock, self._conn:
            for item in segments:
                if len(item) == 4:
                    start_ts, end_ts, text, confidence = item
                    speaker_id = speaker_confidence = embedding = None
                elif len(item) == 7:
                    (
                        start_ts,
                        end_ts,
                        text,
                        confidence,
                        speaker_id,
                        speaker_confidence,
                        embedding,
                    ) = item
                else:
                    raise ValueError(f"Expected 4 or 7 elements per audio segment, got {len(item)}")
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO audio_segments (start_ts, end_ts, source,"
                    " source_process, transcript, language, confidence, chunk_key,"
                    " speaker_id, speaker_confidence, embedding)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        start_ts,
                        end_ts,
                        source,
                        source_process,
                        text,
                        language,
                        confidence,
                        chunk_key,
                        speaker_id,
                        speaker_confidence,
                        embedding,
                    ),
                )
                if cur.rowcount:
                    inserted += 1
                    seg_id = cur.lastrowid
                    fts_cur = self._conn.execute(
                        "INSERT INTO search_fts (kind, ref_id, ts, text) VALUES ('audio', ?, ?, ?)",
                        (seg_id, start_ts, text),
                    )
                    self._conn.execute(
                        "UPDATE audio_segments SET fts_rowid = ? WHERE id = ?",
                        (fts_cur.lastrowid, seg_id),
                    )
        return inserted

    def speaker_profiles(self):
        with self._lock:
            return load_profiles_conn(self._conn)

    def apply_speaker_continuity(
        self, start_ts: int, end_ts: int, *, max_gap_ms: int = 1500
    ) -> int:
        with self._lock, self._conn:
            return apply_short_segment_continuity(
                self._conn, start_ts, end_ts, max_gap_ms=max_gap_ms
            )

    def chunk_segment_spans(self, chunk_key: str) -> list[tuple[int, int, int, bool]]:
        """Return (id, start_ts, end_ts, has_embedding) rows for `chunk_key`."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, start_ts, end_ts, embedding IS NOT NULL AS has_emb"
                " FROM audio_segments WHERE chunk_key = ? ORDER BY start_ts, id",
                (chunk_key,),
            ).fetchall()
        return [
            (int(r["id"]), int(r["start_ts"]), int(r["end_ts"]), bool(r["has_emb"])) for r in rows
        ]

    def audio_near(self, source: str, start_ts: int, end_ts: int) -> list[tuple[int, str]]:
        """(id, transcript) of `source` segments overlapping [start_ts, end_ts]."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, transcript FROM audio_segments"
                " WHERE source = ? AND start_ts <= ? AND end_ts >= ?",
                (source, end_ts, start_ts),
            ).fetchall()
        return [(r["id"], r["transcript"]) for r in rows]

    def delete_audio_segment(self, segment_id: int) -> None:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT fts_rowid FROM audio_segments WHERE id = ?", (segment_id,)
            ).fetchone()
            self._conn.execute("DELETE FROM audio_segments WHERE id = ?", (segment_id,))
            if row is not None and row["fts_rowid"] is not None:
                self._conn.execute("DELETE FROM search_fts WHERE rowid = ?", (row["fts_rowid"],))
            else:
                self._conn.execute(
                    "DELETE FROM search_fts WHERE kind = 'audio' AND ref_id = ?", (segment_id,)
                )
            self._conn.execute(
                "DELETE FROM semantic_embeddings WHERE kind = 'audio' AND ref_id = ?", (segment_id,)
            )

    def optimize(self) -> None:
        """Daily SQLite maintenance: planner stats, passive WAL checkpoint, FTS5 merge."""
        with self._lock:
            self._conn.execute("PRAGMA optimize")
            self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            with self._conn:
                self._conn.execute("INSERT INTO search_fts(search_fts) VALUES('optimize')")

    def last_phashes(self) -> dict[int, str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT monitor, phash FROM screenshots WHERE id IN"
                " (SELECT MAX(id) FROM screenshots GROUP BY monitor)"
            ).fetchall()
        return {r["monitor"]: r["phash"] for r in rows}

    def screenshots_with_files_before(self, cutoff_ts: int) -> list[tuple[int, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, file_path FROM screenshots WHERE ts < ? AND file_path IS NOT NULL",
                (cutoff_ts,),
            ).fetchall()
        return [(r["id"], r["file_path"]) for r in rows]

    def clear_screenshot_paths(self, ids: list[int]) -> None:
        if not ids:
            return
        with self._lock, self._conn:
            self._conn.executemany(
                "UPDATE screenshots SET file_path = NULL WHERE id = ?", [(i,) for i in ids]
            )

    def prune_ocr_text(self, cutoff_ts: int) -> int:
        """Remove OCR text and FTS entries for screenshots older than `cutoff_ts`."""
        with self._lock, self._conn:
            rows = self._conn.execute(
                "SELECT id FROM screenshots"
                " WHERE ts < ? AND (ocr_text IS NOT NULL OR ocr_state = 'done')",
                (cutoff_ts,),
            ).fetchall()
            shot_ids = [r["id"] for r in rows]
            if not shot_ids:
                return 0
            for batch in _chunks(shot_ids):
                ph = ",".join("?" * len(batch))
                self._conn.execute(
                    f"DELETE FROM search_fts WHERE kind = 'ocr' AND ref_id IN ({ph})", batch
                )
                self._conn.execute(
                    f"UPDATE screenshots SET ocr_text = NULL, ocr_state = 'none'"
                    f" WHERE id IN ({ph})",
                    batch,
                )
            return len(shot_ids)

    def purge(
        self,
        start_ms: int | None = None,
        end_ms: int | None = None,
        process: str | None = None,
        pattern: str | None = None,
        *,
        dry_run: bool = True,
        data_root: Path | None = None,
    ) -> PurgeSummary:
        """Delete matching rows across all tables, search_fts, and disk files.

        Requires at least one filter (refuses an unfiltered wipe). Runs in dry-run
        mode by default and only mutates DB/disk when `dry_run=False`.
        """
        proc_low = process.strip().lower() if process and process.strip() else None
        rx = re.compile(pattern) if pattern else None
        if start_ms is None and end_ms is None and proc_low is None and rx is None:
            raise ValueError("Indica al menos un filtro (--from, --to, --process o --pattern).")
        if start_ms is not None and end_ms is not None and end_ms <= start_ms:
            raise ValueError("Rango vacío: --to debe ser posterior a --from.")

        def _time_where(start_col: str, end_col: str) -> tuple[str, list[object]]:
            clauses: list[str] = []
            params: list[object] = []
            if start_ms is not None:
                clauses.append(f"{end_col} > ?")
                params.append(start_ms)
            if end_ms is not None:
                clauses.append(f"{start_col} < ?")
                params.append(end_ms)
            return (" AND ".join(clauses) if clauses else "1=1"), params

        with self._lock:
            # 1. Window sessions
            w_sql, w_params = _time_where("start_ts", "end_ts")
            sess_rows = self._conn.execute(
                "SELECT id, start_ts, end_ts, process_name, window_title"
                f" FROM window_sessions WHERE {w_sql}",
                w_params,
            ).fetchall()
            session_ids: list[int] = []
            touched: set[date] = set()
            for r in sess_rows:
                if proc_low and not _matches_process(r["process_name"], proc_low):
                    continue
                if rx and not (
                    rx.search(r["window_title"] or "") or rx.search(r["process_name"] or "")
                ):
                    continue
                session_ids.append(r["id"])
                touched.update(_local_days(r["start_ts"], r["end_ts"]))
            session_id_set = set(session_ids)

            # 2. Screenshots (including any screenshot linked to a matched session)
            s_clauses: list[str] = []
            s_params: list[object] = []
            if start_ms is not None:
                s_clauses.append("s.ts >= ?")
                s_params.append(start_ms)
            if end_ms is not None:
                s_clauses.append("s.ts < ?")
                s_params.append(end_ms)
            s_where = " AND ".join(s_clauses) if s_clauses else "1=1"
            shot_rows = self._conn.execute(
                "SELECT s.id, s.ts, s.file_path, s.window_session_id, s.ocr_text,"
                " w.process_name, w.window_title"
                " FROM screenshots s"
                " LEFT JOIN window_sessions w ON w.id = s.window_session_id"
                f" WHERE {s_where}",
                s_params,
            ).fetchall()
            shot_ids: list[int] = []
            shot_paths: list[str] = []
            for r in shot_rows:
                linked = r["window_session_id"] in session_id_set
                if not linked:
                    if proc_low and not _matches_process(r["process_name"], proc_low):
                        continue
                    if rx and not (
                        rx.search(r["ocr_text"] or "") or rx.search(r["window_title"] or "")
                    ):
                        continue
                shot_ids.append(r["id"])
                touched.update(_local_days(r["ts"], r["ts"]))
                if r["file_path"]:
                    shot_paths.append(r["file_path"])

            # 3. Audio segments
            a_sql, a_params = _time_where("start_ts", "end_ts")
            audio_rows = self._conn.execute(
                "SELECT id, start_ts, source, source_process, transcript, chunk_key, fts_rowid"
                f" FROM audio_segments WHERE {a_sql}",
                a_params,
            ).fetchall()
            audio_ids: list[int] = []
            audio_fts_rowids: list[int] = []
            audio_no_rowid_ids: list[int] = []
            audio_chunks: dict[str, int] = {}
            for r in audio_rows:
                if proc_low:
                    is_mic_query = proc_low in ("mic", "micrófono", "microfono")
                    if not (
                        _matches_process(r["source_process"], proc_low)
                        or (is_mic_query and r["source"] == "mic")
                    ):
                        continue
                if rx and not rx.search(r["transcript"] or ""):
                    continue
                audio_ids.append(r["id"])
                touched.update(_local_days(r["start_ts"], r["start_ts"]))
                if r["fts_rowid"] is not None:
                    audio_fts_rowids.append(r["fts_rowid"])
                else:
                    audio_no_rowid_ids.append(r["id"])
                audio_chunks.setdefault(r["chunk_key"], r["start_ts"])

            # 4. Meetings
            m_sql, m_params = _time_where("start_ts", "end_ts")
            meet_rows = self._conn.execute(
                "SELECT id, start_ts, end_ts, app, service, title, notes"
                f" FROM meetings WHERE {m_sql}",
                m_params,
            ).fetchall()
            meeting_ids: list[int] = []
            for r in meet_rows:
                if proc_low and not (
                    _matches_process(r["app"], proc_low) or _matches_process(r["service"], proc_low)
                ):
                    continue
                if rx and not any(
                    rx.search(r[col] or "") for col in ("app", "service", "title", "notes")
                ):
                    continue
                meeting_ids.append(r["id"])
                touched.update(_local_days(r["start_ts"], r["end_ts"]))

            # 5. Count matching FTS rows
            fts_count = 0
            for batch in _chunks(session_ids):
                ph = ",".join("?" * len(batch))
                fts_count += self._conn.execute(
                    f"SELECT count(*) FROM search_fts WHERE kind = 'title' AND ref_id IN ({ph})",
                    batch,
                ).fetchone()[0]
            for batch in _chunks(shot_ids):
                ph = ",".join("?" * len(batch))
                fts_count += self._conn.execute(
                    f"SELECT count(*) FROM search_fts WHERE kind = 'ocr' AND ref_id IN ({ph})",
                    batch,
                ).fetchone()[0]
            for batch in _chunks(audio_fts_rowids):
                ph = ",".join("?" * len(batch))
                fts_count += self._conn.execute(
                    f"SELECT count(*) FROM search_fts WHERE rowid IN ({ph})", batch
                ).fetchone()[0]
            for batch in _chunks(audio_no_rowid_ids):
                ph = ",".join("?" * len(batch))
                fts_count += self._conn.execute(
                    f"SELECT count(*) FROM search_fts WHERE kind = 'audio' AND ref_id IN ({ph})",
                    batch,
                ).fetchone()[0]
            for batch in _chunks(meeting_ids):
                ph = ",".join("?" * len(batch))
                fts_count += self._conn.execute(
                    f"SELECT count(*) FROM search_fts WHERE kind = 'meeting' AND ref_id IN ({ph})",
                    batch,
                ).fetchone()[0]

            # 6. Collect matching files on disk (screenshot JPEGs + archived raw WAVs)
            files_to_remove: list[Path] = []
            if data_root is not None:
                for rel in shot_paths:
                    p = data_root / rel
                    if p.is_file():
                        files_to_remove.append(p)
                audio_id_set = set(audio_ids)
                for chunk_key, start_ts in audio_chunks.items():
                    # Only remove archived WAV if all segments from that chunk are purged.
                    remaining = self._conn.execute(
                        "SELECT id FROM audio_segments WHERE chunk_key = ?", (chunk_key,)
                    ).fetchall()
                    if all(r["id"] in audio_id_set for r in remaining):
                        day_str = f"{to_local(start_ts):%Y-%m-%d}"
                        wav = data_root / "audio" / day_str / f"{chunk_key}.wav"
                        if wav.is_file():
                            files_to_remove.append(wav)
                for aid in audio_ids:
                    clip = data_root / "voice_clips" / f"{aid}.wav"
                    if clip.is_file():
                        files_to_remove.append(clip)

            if dry_run:
                return PurgeSummary(
                    sessions=len(session_ids),
                    screenshots=len(shot_ids),
                    audio_segments=len(audio_ids),
                    meetings=len(meeting_ids),
                    fts_rows=fts_count,
                    files_removed=len(files_to_remove),
                    dry_run=True,
                    days=tuple(sorted(touched)),
                )

            with self._conn:
                for batch in _chunks(session_ids):
                    ph = ",".join("?" * len(batch))
                    self._conn.execute(
                        f"DELETE FROM search_fts WHERE kind = 'title' AND ref_id IN ({ph})", batch
                    )
                for batch in _chunks(shot_ids):
                    ph = ",".join("?" * len(batch))
                    self._conn.execute(
                        f"DELETE FROM search_fts WHERE kind = 'ocr' AND ref_id IN ({ph})", batch
                    )
                    self._conn.execute(f"DELETE FROM screenshots WHERE id IN ({ph})", batch)
                for batch in _chunks(audio_fts_rowids):
                    ph = ",".join("?" * len(batch))
                    self._conn.execute(f"DELETE FROM search_fts WHERE rowid IN ({ph})", batch)
                for batch in _chunks(audio_no_rowid_ids):
                    ph = ",".join("?" * len(batch))
                    self._conn.execute(
                        f"DELETE FROM search_fts WHERE kind = 'audio' AND ref_id IN ({ph})", batch
                    )
                for batch in _chunks(audio_ids):
                    ph = ",".join("?" * len(batch))
                    affected_speakers = {
                        int(r["speaker_id"])
                        for r in self._conn.execute(
                            f"SELECT DISTINCT speaker_id FROM speaker_samples"
                            f" WHERE source_segment_id IN ({ph})",
                            batch,
                        ).fetchall()
                    }
                    if affected_speakers:
                        self._conn.execute(
                            f"DELETE FROM speaker_samples WHERE source_segment_id IN ({ph})",
                            batch,
                        )
                        now = now_ms()
                        for sp_id in affected_speakers:
                            recompute_centroid(self._conn, sp_id, now)
                    self._conn.execute(
                        "DELETE FROM semantic_embeddings"
                        f" WHERE kind = 'audio' AND ref_id IN ({ph})",
                        batch,
                    )
                    self._conn.execute(f"DELETE FROM audio_segments WHERE id IN ({ph})", batch)
                for batch in _chunks(session_ids):
                    ph = ",".join("?" * len(batch))
                    self._conn.execute(
                        f"UPDATE screenshots SET window_session_id = NULL"
                        f" WHERE window_session_id IN ({ph})",
                        batch,
                    )
                    self._conn.execute(f"DELETE FROM window_sessions WHERE id IN ({ph})", batch)
                for batch in _chunks(meeting_ids):
                    ph = ",".join("?" * len(batch))
                    self._conn.execute(
                        f"DELETE FROM search_fts WHERE kind = 'meeting' AND ref_id IN ({ph})",
                        batch,
                    )
                    self._conn.execute(
                        f"DELETE FROM semantic_embeddings"
                        f" WHERE kind = 'meeting' AND ref_id IN ({ph})",
                        batch,
                    )
                    self._conn.execute(f"DELETE FROM meetings WHERE id IN ({ph})", batch)

            removed_files = 0
            for path in files_to_remove:
                try:
                    path.unlink(missing_ok=True)
                    removed_files += 1
                except OSError as exc:
                    log.warning("purge could not remove file: %s", describe_error(exc))

            return PurgeSummary(
                sessions=len(session_ids),
                screenshots=len(shot_ids),
                audio_segments=len(audio_ids),
                meetings=len(meeting_ids),
                fts_rows=fts_count,
                files_removed=removed_files,
                dry_run=False,
                days=tuple(sorted(touched)),
            )
