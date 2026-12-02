"""Write API. Only the collector daemon uses this module."""

from __future__ import annotations

import threading
from pathlib import Path

from memorylog.db.schema import connect, migrate
from memorylog.models import Activity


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
                "UPDATE window_sessions SET end_ts = MAX(start_ts, ?), closed = 1 WHERE id = ?",
                (end_ts, session_id),
            )

    def close_dangling(self) -> int:
        """Close sessions (and meetings) left open by a crash, at their last heartbeat."""
        with self._lock, self._conn:
            self._conn.execute("UPDATE meetings SET closed = 1 WHERE closed = 0")
            return self._conn.execute(
                "UPDATE window_sessions SET closed = 1 WHERE closed = 0"
            ).rowcount

    def open_meeting(self, start_ts: int, app: str) -> int:
        with self._lock, self._conn:
            return self._conn.execute(
                "INSERT INTO meetings (start_ts, end_ts, app, closed) VALUES (?, ?, ?, 0)",
                (start_ts, start_ts, app),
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
        segments: list[tuple[int, int, str, float | None]],
    ) -> int:
        """Insert (start_ts, end_ts, text, confidence) rows; re-ingesting a chunk is a no-op."""
        inserted = 0
        with self._lock, self._conn:
            for start_ts, end_ts, text, confidence in segments:
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO audio_segments (start_ts, end_ts, source,"
                    " source_process, transcript, language, confidence, chunk_key)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        start_ts,
                        end_ts,
                        source,
                        source_process,
                        text,
                        language,
                        confidence,
                        chunk_key,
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
