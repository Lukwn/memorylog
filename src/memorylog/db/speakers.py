"""Narrow read-write database helpers for voice profiles and speaker labeling."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from memorylog.audio.speakers import (
    SpeakerProfile,
    compute_centroid,
    match_speaker,
    pack_embedding,
    unpack_embedding,
)
from memorylog.db.schema import connect
from memorylog.models import SpeakerRow
from memorylog.timeutil import now_ms

_SPEAKER_NAME_MAX = 60


def validate_speaker_name(name: str) -> str:
    clean = " ".join(name.strip().split())
    if not clean:
        raise ValueError("El nombre no puede estar vacío.")
    if len(clean) > _SPEAKER_NAME_MAX:
        raise ValueError(f"El nombre no puede superar {_SPEAKER_NAME_MAX} caracteres.")
    if any(ord(ch) < 32 for ch in clean):
        raise ValueError("El nombre contiene caracteres no válidos.")
    return clean


def _has_v7(conn: sqlite3.Connection) -> bool:
    return conn.execute("PRAGMA user_version").fetchone()[0] >= 7


def _fetch_speaker_row(conn: sqlite3.Connection, speaker_id: int) -> SpeakerRow | None:
    r = conn.execute(
        "SELECT s.id, s.name, s.sample_count, s.model, s.created_ts, s.updated_ts,"
        " COUNT(a.id) AS segment_count"
        " FROM speakers s LEFT JOIN audio_segments a ON a.speaker_id = s.id"
        " WHERE s.id = ? GROUP BY s.id",
        (speaker_id,),
    ).fetchone()
    if r is None:
        return None
    return SpeakerRow(
        id=r["id"],
        name=r["name"],
        sample_count=r["sample_count"],
        segment_count=r["segment_count"],
        model=r["model"],
        created_ts=r["created_ts"],
        updated_ts=r["updated_ts"],
    )


def recompute_centroid(conn: sqlite3.Connection, speaker_id: int, now: int) -> None:
    rows = conn.execute(
        "SELECT embedding, duration_ms FROM speaker_samples WHERE speaker_id = ?",
        (speaker_id,),
    ).fetchall()
    if not rows:
        conn.execute(
            "UPDATE speakers SET centroid = NULL, sample_count = 0, updated_ts = ? WHERE id = ?",
            (now, speaker_id),
        )
        return
    vecs = [unpack_embedding(bytes(r["embedding"])) for r in rows]
    weights = [max(1.0, float(r["duration_ms"] or 0) / 1000.0) for r in rows]
    centroid = compute_centroid(vecs, weights)
    conn.execute(
        "UPDATE speakers SET centroid = ?, sample_count = ?, updated_ts = ? WHERE id = ?",
        (pack_embedding(centroid), len(vecs), now, speaker_id),
    )


def load_profiles_conn(conn: sqlite3.Connection) -> list[SpeakerProfile]:
    rows = conn.execute(
        "SELECT id, name, centroid FROM speakers WHERE centroid IS NOT NULL"
    ).fetchall()
    return [
        SpeakerProfile(r["id"], r["name"], unpack_embedding(bytes(r["centroid"]))) for r in rows
    ]


def reidentify_conn(
    conn: sqlite3.Connection,
    *,
    start_ts: int | None = None,
    end_ts: int | None = None,
    threshold: float = 0.55,
    only_unassigned: bool = True,
) -> int:
    profiles = load_profiles_conn(conn)
    if only_unassigned and not profiles:
        return 0
    clauses = ["source = 'system'", "speaker_manual = 0", "embedding IS NOT NULL"]
    params: list[object] = []
    if only_unassigned:
        clauses.append("speaker_id IS NULL")
    if start_ts is not None:
        clauses.append("end_ts > ?")
        params.append(start_ts)
    if end_ts is not None:
        clauses.append("start_ts < ?")
        params.append(end_ts)
    sql = "SELECT id, embedding, speaker_id FROM audio_segments WHERE " + " AND ".join(clauses)
    rows = conn.execute(sql, params).fetchall()
    updated = 0
    for r in rows:
        vec = unpack_embedding(bytes(r["embedding"]))
        matched_id, score = match_speaker(vec, profiles, threshold)
        if only_unassigned:
            if matched_id is not None:
                conn.execute(
                    "UPDATE audio_segments SET speaker_id = ?, speaker_confidence = ? WHERE id = ?",
                    (matched_id, round(score, 4), r["id"]),
                )
                updated += 1
        elif matched_id != r["speaker_id"]:
            conf = round(score, 4) if matched_id is not None else None
            conn.execute(
                "UPDATE audio_segments SET speaker_id = ?, speaker_confidence = ? WHERE id = ?",
                (matched_id, conf, r["id"]),
            )
            updated += 1
    return updated


def _get_or_create_speaker_conn(
    conn: sqlite3.Connection, name: str, model: str | None, now: int
) -> tuple[int, str]:
    clean = validate_speaker_name(name)
    existing = conn.execute(
        "SELECT id, name FROM speakers WHERE LOWER(name) = LOWER(?)", (clean,)
    ).fetchone()
    if existing is not None:
        return int(existing["id"]), str(existing["name"])
    cur = conn.execute(
        "INSERT INTO speakers (name, centroid, sample_count, model, created_ts, updated_ts)"
        " VALUES (?, NULL, 0, ?, ?, ?)",
        (clean, model, now, now),
    )
    return int(cur.lastrowid), clean


def create_speaker(db_path: Path, name: str, model: str | None = None) -> SpeakerRow:
    clean = validate_speaker_name(name)
    now = now_ms()
    conn = connect(db_path)
    try:
        if not _has_v7(conn):
            raise RuntimeError("La base de datos aún no soporta perfiles de voz (v7).")
        with conn:
            existing = conn.execute(
                "SELECT id FROM speakers WHERE LOWER(name) = LOWER(?)", (clean,)
            ).fetchone()
            if existing is not None:
                raise ValueError(f"Ya existe una persona llamada '{clean}'.")
            cur = conn.execute(
                "INSERT INTO speakers (name, centroid, sample_count, model, created_ts, updated_ts)"
                " VALUES (?, NULL, 0, ?, ?, ?)",
                (clean, model, now, now),
            )
            row = _fetch_speaker_row(conn, int(cur.lastrowid))
            assert row is not None
            return row
    finally:
        conn.close()


def get_speaker_by_name(db_path: Path, name: str) -> SpeakerRow | None:
    clean = name.strip()
    if not clean:
        return None
    conn = connect(db_path, readonly=True)
    try:
        if not _has_v7(conn):
            return None
        row = conn.execute(
            "SELECT id FROM speakers WHERE LOWER(name) = LOWER(?)", (clean,)
        ).fetchone()
        return _fetch_speaker_row(conn, int(row["id"])) if row else None
    finally:
        conn.close()


def rename_speaker(db_path: Path, speaker_id: int, new_name: str) -> bool:
    clean = validate_speaker_name(new_name)
    now = now_ms()
    conn = connect(db_path)
    try:
        if not _has_v7(conn):
            return False
        with conn:
            conflict = conn.execute(
                "SELECT id FROM speakers WHERE LOWER(name) = LOWER(?) AND id != ?",
                (clean, speaker_id),
            ).fetchone()
            if conflict is not None:
                raise ValueError(f"Ya existe otra persona llamada '{clean}'.")
            cur = conn.execute(
                "UPDATE speakers SET name = ?, updated_ts = ? WHERE id = ?",
                (clean, now, speaker_id),
            )
            return cur.rowcount > 0
    finally:
        conn.close()


def delete_speaker(db_path: Path, speaker_id: int) -> bool:
    conn = connect(db_path)
    try:
        if not _has_v7(conn):
            return False
        with conn:
            conn.execute(
                "UPDATE audio_segments"
                " SET speaker_id = NULL, speaker_confidence = NULL, speaker_manual = 0"
                " WHERE speaker_id = ?",
                (speaker_id,),
            )
            cur = conn.execute("DELETE FROM speakers WHERE id = ?", (speaker_id,))
            return cur.rowcount > 0
    finally:
        conn.close()


def merge_speakers(db_path: Path, source_id: int, target_id: int) -> int:
    if source_id == target_id:
        raise ValueError("El origen y el destino no pueden ser la misma persona.")
    now = now_ms()
    conn = connect(db_path)
    try:
        if not _has_v7(conn):
            raise RuntimeError("La base de datos aún no soporta perfiles de voz (v7).")
        with conn:
            src = conn.execute("SELECT id FROM speakers WHERE id = ?", (source_id,)).fetchone()
            dst = conn.execute("SELECT id FROM speakers WHERE id = ?", (target_id,)).fetchone()
            if src is None or dst is None:
                raise LookupError("No se encontró el perfil de voz indicado.")
            conn.execute(
                "UPDATE speaker_samples SET speaker_id = ? WHERE speaker_id = ?",
                (target_id, source_id),
            )
            moved = conn.execute(
                "UPDATE audio_segments SET speaker_id = ? WHERE speaker_id = ?",
                (target_id, source_id),
            ).rowcount
            conn.execute("DELETE FROM speakers WHERE id = ?", (source_id,))
            recompute_centroid(conn, target_id, now)
            return int(moved)
    finally:
        conn.close()


def enroll_embedding(
    db_path: Path,
    name_or_id: str | int,
    embedding: np.ndarray,
    *,
    duration_ms: int = 0,
    source_segment_id: int | None = None,
    model: str | None = None,
) -> SpeakerRow:
    blob = pack_embedding(embedding)
    now = now_ms()
    conn = connect(db_path)
    try:
        if not _has_v7(conn):
            raise RuntimeError("La base de datos aún no soporta perfiles de voz (v7).")
        with conn:
            if isinstance(name_or_id, int):
                row = conn.execute("SELECT id FROM speakers WHERE id = ?", (name_or_id,)).fetchone()
                if row is None:
                    raise LookupError("No existe ese perfil de voz.")
                speaker_id = int(row["id"])
            else:
                speaker_id, _ = _get_or_create_speaker_conn(conn, name_or_id, model, now)
            if model:
                conn.execute(
                    "UPDATE speakers SET model = COALESCE(model, ?) WHERE id = ?",
                    (model, speaker_id),
                )
            conn.execute(
                "INSERT INTO speaker_samples"
                " (speaker_id, embedding, duration_ms, source_segment_id, created_ts)"
                " VALUES (?, ?, ?, ?, ?)",
                (speaker_id, blob, max(0, int(duration_ms)), source_segment_id, now),
            )
            recompute_centroid(conn, speaker_id, now)
            result = _fetch_speaker_row(conn, speaker_id)
            assert result is not None
            return result
    finally:
        conn.close()


def assign_segments(
    db_path: Path,
    segment_ids: list[int],
    *,
    speaker_id: int | None = None,
    speaker_name: str | None = None,
    enroll: bool = True,
    reidentify_start: int | None = None,
    reidentify_end: int | None = None,
    reidentify_all: bool = False,
    threshold: float = 0.55,
    model: str | None = None,
) -> dict:
    clean_ids = sorted({int(s) for s in segment_ids if int(s) > 0})
    if not clean_ids:
        raise ValueError("No se indicaron segmentos.")
    if speaker_id is None and not (speaker_name and speaker_name.strip()):
        raise ValueError("Indica una persona existente o un nombre nuevo.")
    now = now_ms()
    conn = connect(db_path)
    try:
        if not _has_v7(conn):
            raise RuntimeError("La base de datos aún no soporta perfiles de voz (v7).")
        with conn:
            if speaker_id is not None:
                row = conn.execute(
                    "SELECT id, name FROM speakers WHERE id = ?", (speaker_id,)
                ).fetchone()
                if row is None:
                    raise LookupError("No existe ese perfil de voz.")
                target_id, target_name = int(row["id"]), str(row["name"])
            else:
                assert speaker_name is not None
                target_id, target_name = _get_or_create_speaker_conn(conn, speaker_name, model, now)

            ph = ",".join("?" * len(clean_ids))
            seg_rows = conn.execute(
                f"SELECT id, start_ts, end_ts, embedding FROM audio_segments"
                f" WHERE id IN ({ph}) AND source = 'system'",
                clean_ids,
            ).fetchall()
            valid_ids = [int(r["id"]) for r in seg_rows]
            if not valid_ids:
                raise LookupError("No se encontraron segmentos de audio del sistema.")

            vph = ",".join("?" * len(valid_ids))
            assigned = conn.execute(
                f"UPDATE audio_segments"
                f" SET speaker_id = ?, speaker_confidence = 1.0, speaker_manual = 1"
                f" WHERE id IN ({vph})",
                [target_id, *valid_ids],
            ).rowcount

            # Remove stale samples from other speakers tied to these segments.
            affected_other_ids = {
                int(r["speaker_id"])
                for r in conn.execute(
                    f"SELECT DISTINCT speaker_id FROM speaker_samples"
                    f" WHERE source_segment_id IN ({vph}) AND speaker_id != ?",
                    [*valid_ids, target_id],
                ).fetchall()
            }
            if affected_other_ids:
                conn.execute(
                    f"DELETE FROM speaker_samples"
                    f" WHERE source_segment_id IN ({vph}) AND speaker_id != ?",
                    [*valid_ids, target_id],
                )
                for other_id in affected_other_ids:
                    recompute_centroid(conn, other_id, now)

            enrolled = 0
            if enroll:
                existing_sample_segs = {
                    int(r["source_segment_id"])
                    for r in conn.execute(
                        f"SELECT source_segment_id FROM speaker_samples"
                        f" WHERE speaker_id = ? AND source_segment_id IN ({vph})",
                        [target_id, *valid_ids],
                    ).fetchall()
                    if r["source_segment_id"] is not None
                }
                for r in seg_rows:
                    sid = int(r["id"])
                    if r["embedding"] is None or sid in existing_sample_segs:
                        continue
                    dur = max(0, int(r["end_ts"]) - int(r["start_ts"]))
                    conn.execute(
                        "INSERT INTO speaker_samples"
                        " (speaker_id, embedding, duration_ms, source_segment_id, created_ts)"
                        " VALUES (?, ?, ?, ?, ?)",
                        (target_id, bytes(r["embedding"]), dur, sid, now),
                    )
                    enrolled += 1
                if enrolled:
                    if model:
                        conn.execute(
                            "UPDATE speakers SET model = COALESCE(model, ?) WHERE id = ?",
                            (model, target_id),
                        )
                    recompute_centroid(conn, target_id, now)

            reidentified = 0
            if reidentify_all:
                reidentified = reidentify_conn(conn, threshold=threshold, only_unassigned=True)
            elif reidentify_start is not None or reidentify_end is not None:
                reidentified = reidentify_conn(
                    conn,
                    start_ts=reidentify_start,
                    end_ts=reidentify_end,
                    threshold=threshold,
                    only_unassigned=True,
                )

            return {
                "speaker_id": target_id,
                "speaker_name": target_name,
                "assigned": int(assigned),
                "enrolled": enrolled,
                "reidentified": reidentified,
            }
    finally:
        conn.close()


def unassign_segments(db_path: Path, segment_ids: list[int]) -> int:
    clean_ids = sorted({int(s) for s in segment_ids if int(s) > 0})
    if not clean_ids:
        return 0
    now = now_ms()
    conn = connect(db_path)
    try:
        if not _has_v7(conn):
            return 0
        with conn:
            ph = ",".join("?" * len(clean_ids))
            affected = {
                int(r["speaker_id"])
                for r in conn.execute(
                    f"SELECT DISTINCT speaker_id FROM speaker_samples"
                    f" WHERE source_segment_id IN ({ph})",
                    clean_ids,
                ).fetchall()
            }
            conn.execute(
                f"DELETE FROM speaker_samples WHERE source_segment_id IN ({ph})",
                clean_ids,
            )
            for sp_id in affected:
                recompute_centroid(conn, sp_id, now)
            cur = conn.execute(
                f"UPDATE audio_segments"
                f" SET speaker_id = NULL, speaker_confidence = NULL, speaker_manual = 0"
                f" WHERE id IN ({ph})",
                clean_ids,
            )
            return int(cur.rowcount)
    finally:
        conn.close()


def reidentify_segments(
    db_path: Path,
    *,
    start_ts: int | None = None,
    end_ts: int | None = None,
    threshold: float = 0.55,
    only_unassigned: bool = True,
) -> int:
    conn = connect(db_path)
    try:
        if not _has_v7(conn):
            return 0
        with conn:
            return reidentify_conn(
                conn,
                start_ts=start_ts,
                end_ts=end_ts,
                threshold=threshold,
                only_unassigned=only_unassigned,
            )
    finally:
        conn.close()


def apply_short_segment_continuity(
    conn: sqlite3.Connection,
    start_ts: int,
    end_ts: int,
    *,
    max_gap_ms: int = 1500,
) -> int:
    """Assign unidentified short system segments (no embedding) sandwiched by the same speaker.

    If segment `cur` has `speaker_id IS NULL`, `embedding IS NULL`, `speaker_manual = 0`, and both
    its immediate predecessor and successor (within `max_gap_ms`) belong to the same `speaker_id`,
    inherit that `speaker_id` with `speaker_confidence = 0.0`.
    """
    if conn.execute("PRAGMA user_version").fetchone()[0] < 7:
        return 0
    rows = conn.execute(
        "SELECT id, start_ts, end_ts, speaker_id, speaker_manual, embedding IS NOT NULL AS has_emb"
        " FROM audio_segments"
        " WHERE source = 'system' AND end_ts >= ? AND start_ts <= ?"
        " ORDER BY start_ts ASC, id ASC",
        (start_ts - max_gap_ms, end_ts + max_gap_ms),
    ).fetchall()
    if len(rows) < 3:
        return 0
    updated = 0
    for idx in range(1, len(rows) - 1):
        prev_r, cur_r, next_r = rows[idx - 1], rows[idx], rows[idx + 1]
        if cur_r["speaker_id"] is not None or cur_r["speaker_manual"] or cur_r["has_emb"]:
            continue
        p_spk = prev_r["speaker_id"]
        n_spk = next_r["speaker_id"]
        if p_spk is None or p_spk != n_spk:
            continue
        if (
            cur_r["start_ts"] - prev_r["end_ts"] <= max_gap_ms
            and next_r["start_ts"] - cur_r["end_ts"] <= max_gap_ms
        ):
            conn.execute(
                "UPDATE audio_segments SET speaker_id = ?, speaker_confidence = 0.0 WHERE id = ?",
                (int(p_spk), int(cur_r["id"])),
            )
            updated += 1
    return updated


def speaker_similarity_pairs(
    db_path: Path,
    *,
    min_similarity: float = 0.0,
    warn_threshold: float = 0.50,
) -> list[dict]:
    """Compute pairwise cosine similarities between enrolled speaker centroids."""
    conn = connect(db_path, readonly=True)
    try:
        if not _has_v7(conn):
            return []
        profiles = load_profiles_conn(conn)
    finally:
        conn.close()
    if len(profiles) < 2:
        return []
    pairs: list[dict] = []
    for i in range(len(profiles)):
        a = profiles[i]
        for j in range(i + 1, len(profiles)):
            b = profiles[j]
            sim = float(np.dot(a.centroid, b.centroid))
            if sim < min_similarity:
                continue
            pairs.append(
                {
                    "id_a": a.id,
                    "name_a": a.name,
                    "id_b": b.id,
                    "name_b": b.name,
                    "similarity": round(sim, 4),
                    "warning": sim >= warn_threshold,
                }
            )
    pairs.sort(key=lambda item: item["similarity"], reverse=True)
    return pairs
