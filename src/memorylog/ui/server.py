"""Local web UI (FastAPI). Read-only on the database; only writes config.toml."""

from __future__ import annotations

import inspect
import logging
import os
import secrets
import socket
import sqlite3
import threading
import time
import webbrowser
from datetime import date, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError
from tomlkit.exceptions import TOMLKitError

from memorylog.audio.hallucinations import normalise
from memorylog.audio.spool import Spool
from memorylog.config import Settings
from memorylog.db import queries as db_queries
from memorylog.db.queries import Reader
from memorylog.db.schema import connect as connect_db
from memorylog.logging_setup import describe_error
from memorylog.mcp_server import _fts_query
from memorylog.timeline import (
    TRANSCRIPT_MERGE_GAP_MS,
    block_titles,
    build_blocks,
    clip,
    merge_audio,
    totals,
)
from memorylog.timeutil import day_bounds, iso, now_ms, parse_time, to_local
from memorylog.ui import launcher, security, settings_io

log = logging.getLogger(__name__)

HERE = Path(__file__).parent
KINDS = {"all": None, "title": ("title",), "audio": ("audio",), "ocr": ("ocr",)}
# Measured real-time factors (cpu/int8, beam_size=5) by model and CPU thread count,
# including i7-1355U benchmarks (small / medium / large-v3-turbo); used only for status ETA.
RTF_BY_MODEL: dict[str, dict[int, float]] = {
    "tiny": {1: 0.25, 2: 0.18, 4: 0.14, 6: 0.12, 8: 0.10},
    "base": {1: 0.40, 2: 0.30, 4: 0.24, 6: 0.20, 8: 0.17},
    "small": {1: 0.64, 2: 0.48, 3: 0.43, 4: 0.39, 6: 0.37, 8: 0.35},
    "medium": {1: 2.80, 2: 2.10, 4: 1.48, 6: 1.15, 8: 0.98},
    "large-v3-turbo": {1: 2.40, 2: 1.80, 4: 1.38, 6: 0.89, 8: 0.75},
    "large-v3": {1: 4.50, 2: 3.40, 4: 2.40, 6: 1.80, 8: 1.45},
}
RTF_BY_THREADS = RTF_BY_MODEL["small"]

_MAX_TS_MS = 4_102_444_800_000  # 2100-01-01T00:00:00Z
_SEARCH_GROUP_WINDOW_MS = 10 * 60_000
_MONITOR_SIBLING_WINDOW_MS = 3_000
_MEETING_TITLE_MAX = 200
_MEETING_NOTES_MAX = 10_000
WEEK_BIN_MS = 5 * 60_000


def estimate_rtf(model: str, threads: int) -> float:
    """Estimate Whisper real-time factor for `model` at `threads` CPU threads."""
    name = (model or "").strip().lower()
    curve = RTF_BY_MODEL.get(name)
    if curve is None:
        if "turbo" in name:
            curve = RTF_BY_MODEL["large-v3-turbo"]
        elif "large" in name:
            curve = RTF_BY_MODEL["large-v3"]
        elif "medium" in name:
            curve = RTF_BY_MODEL["medium"]
        elif "base" in name:
            curve = RTF_BY_MODEL["base"]
        elif "tiny" in name:
            curve = RTF_BY_MODEL["tiny"]
        else:
            curve = RTF_BY_THREADS
    if threads in curve:
        return curve[threads]
    keys = sorted(curve)
    if threads <= keys[0]:
        return curve[keys[0]]
    if threads >= keys[-1]:
        return curve[keys[-1]]
    for lo, hi in zip(keys, keys[1:], strict=False):
        if lo < threads < hi:
            ratio = (threads - lo) / (hi - lo)
            return round(curve[lo] + (curve[hi] - curve[lo]) * ratio, 3)
    return curve[keys[-1]]


def _day_shots(db_path: Path, start: int, end: int) -> list[dict]:
    """Fetch screenshot metadata for a day without loading multi-KB ocr_text blobs."""
    conn = connect_db(db_path, readonly=True)
    try:
        has_ocr = conn.execute("PRAGMA user_version").fetchone()[0] >= 3
        state_col = "ocr_state" if has_ocr else "'none'"
        rows = conn.execute(
            f"SELECT id, ts, monitor, {state_col} AS ocr_state FROM screenshots"
            " WHERE ts >= ? AND ts < ? AND file_path IS NOT NULL ORDER BY ts, id",
            (start, end),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "ts": r["ts"],
                "monitor": r["monitor"],
                "ocr": r["ocr_state"],
                "has_ocr": r["ocr_state"] in ("done", "same"),
            }
            for r in rows
        ]
    finally:
        conn.close()


def _adjacent_and_monitor_shots(
    db_path: Path, shot_id: int, shot_ts: int
) -> tuple[int | None, int | None, list[dict]]:
    """Find prev/next shots on the same local day and sibling monitor shots around shot_ts."""
    d_start, d_end = day_bounds(to_local(shot_ts).date())
    conn = connect_db(db_path, readonly=True)
    try:
        prev_row = conn.execute(
            "SELECT id FROM screenshots"
            " WHERE ts >= ? AND ts < ? AND file_path IS NOT NULL"
            " AND (ts < ? OR (ts = ? AND id < ?))"
            " ORDER BY ts DESC, id DESC LIMIT 1",
            (d_start, d_end, shot_ts, shot_ts, shot_id),
        ).fetchone()
        next_row = conn.execute(
            "SELECT id FROM screenshots"
            " WHERE ts >= ? AND ts < ? AND file_path IS NOT NULL"
            " AND (ts > ? OR (ts = ? AND id > ?))"
            " ORDER BY ts ASC, id ASC LIMIT 1",
            (d_start, d_end, shot_ts, shot_ts, shot_id),
        ).fetchone()
        siblings = conn.execute(
            "SELECT id, ts, monitor FROM screenshots"
            " WHERE ts >= ? AND ts <= ? AND file_path IS NOT NULL"
            " ORDER BY monitor ASC, ABS(ts - ?) ASC, id ASC",
            (shot_ts - _MONITOR_SIBLING_WINDOW_MS, shot_ts + _MONITOR_SIBLING_WINDOW_MS, shot_ts),
        ).fetchall()
    finally:
        conn.close()
    # Keep the closest screenshot per monitor around shot_ts.
    by_monitor: dict[int, dict] = {}
    for r in siblings:
        mon = int(r["monitor"])
        if mon not in by_monitor:
            by_monitor[mon] = {
                "id": r["id"],
                "ts": r["ts"],
                "monitor": mon,
                "time": f"{to_local(r['ts']):%H:%M:%S}",
                "url": f"/shot/{r['id']}",
            }
    return (
        prev_row["id"] if prev_row else None,
        next_row["id"] if next_row else None,
        [by_monitor[m] for m in sorted(by_monitor)],
    )


def _dir_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def disk_usage(paths) -> dict[str, int]:
    """Compute disk usage breakdown (bytes) for the status view."""
    db_bytes = 0
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{paths.db}{suffix}")
        try:
            if p.is_file():
                db_bytes += p.stat().st_size
        except OSError:
            pass
    screenshots_bytes = _dir_bytes(paths.screenshots)
    audio_spool_bytes = _dir_bytes(paths.audio_spool)
    audio_archive_bytes = _dir_bytes(paths.audio_archive)
    models_bytes = _dir_bytes(paths.models)
    return {
        "db_bytes": db_bytes,
        "screenshots_bytes": screenshots_bytes,
        "audio_spool_bytes": audio_spool_bytes,
        "audio_archive_bytes": audio_archive_bytes,
        "models_bytes": models_bytes,
        "total_bytes": (
            db_bytes + screenshots_bytes + audio_spool_bytes + audio_archive_bytes + models_bytes
        ),
    }


def _meeting_dict(m, *, segment_count: int | None = None, speech_ms: int | None = None) -> dict:
    start_dt = to_local(m.start_ts)
    end_dt = to_local(m.end_ts)
    out = {
        "id": m.id,
        "start": m.start_ts,
        "end": m.end_ts,
        "duration_ms": max(0, m.end_ts - m.start_ts),
        "date": f"{start_dt:%Y-%m-%d}",
        "start_time": f"{start_dt:%H:%M}",
        "end_time": f"{end_dt:%H:%M}",
        "app": m.app,
        "service": getattr(m, "service", None),
        "title": getattr(m, "title", None),
        "notes": getattr(m, "notes", None),
        "open": not m.closed,
    }
    if segment_count is not None:
        out["segment_count"] = segment_count
    if speech_ms is not None:
        out["speech_ms"] = speech_ms
    return out


def _meetings_recent(r: Reader, limit: int, start_ms: int | None, end_ms: int | None) -> list:
    fn = getattr(r, "meetings_recent", None)
    if callable(fn):
        return fn(limit=limit, start_ms=start_ms, end_ms=end_ms)
    lo = start_ms if start_ms is not None else 0
    hi = end_ms if end_ms is not None else now_ms() + 86_400_000
    rows = r.meetings_between(lo, hi)
    return sorted(rows, key=lambda m: (m.start_ts, m.id), reverse=True)[:limit]


def _meeting_by_id(r: Reader, meeting_id: int):
    fn = getattr(r, "meeting_by_id", None)
    if callable(fn):
        return fn(meeting_id)
    fn2 = getattr(r, "meeting", None)
    return fn2(meeting_id) if callable(fn2) else None


def _update_meeting_meta(
    db_path: Path, meeting_id: int, title: str | None, notes: str | None
) -> tuple[bool, bool]:
    """Update meeting title/notes. Returns (updated, schema_supported)."""
    conn = connect_db(db_path, readonly=True)
    try:
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(meetings)").fetchall()}
    finally:
        conn.close()
    if "title" not in cols or "notes" not in cols:
        return False, False
    helper = getattr(db_queries, "update_meeting_meta", None)
    if callable(helper):
        return bool(helper(db_path, meeting_id, title, notes)), True
    conn_rw = connect_db(db_path, readonly=False)
    try:
        with conn_rw:
            cur = conn_rw.execute(
                "UPDATE meetings SET title = ?, notes = ? WHERE id = ?",
                (title, notes, meeting_id),
            )
            return cur.rowcount > 0, True
    finally:
        conn_rw.close()


def _hit_who(h) -> str | None:
    if h.session is not None:
        return h.session.process_name
    if h.audio is not None:
        return "micrófono" if h.audio.source == "mic" else h.audio.source_process
    if h.shot is not None:
        return h.shot.process_name
    return None


def _group_search_hits(hits: list, *, sort: str, grouped: bool) -> list[dict]:
    """Serialize search hits and optionally collapse consecutive near-identical hits."""
    out: list[dict] = []
    for h in hits:
        who = _hit_who(h)
        norm = normalise(h.snippet) if grouped else None
        prev = out[-1] if out else None
        if (
            grouped
            and prev is not None
            and prev["kind"] == h.kind
            and prev["who"] == who
            and prev["_norm"] == norm
            and (sort == "relevance" or abs(prev["first_ts"] - h.ts) <= _SEARCH_GROUP_WINDOW_MS)
        ):
            prev["first_ts"] = min(prev["first_ts"], h.ts)
            prev["last_ts"] = max(prev["last_ts"], h.ts)
            prev["count"] += 1
            prev["end_time"] = f"{to_local(prev['last_ts']):%H:%M}"
            continue
        dt = to_local(h.ts)
        out.append(
            {
                "kind": h.kind,
                "ts": h.ts,
                "first_ts": h.ts,
                "last_ts": h.ts,
                "date": f"{dt:%Y-%m-%d}",
                "time": f"{dt:%H:%M}",
                "end_time": f"{dt:%H:%M}",
                "who": who,
                "snippet": h.snippet,
                "count": 1,
                "_norm": norm,
            }
        )
    for item in out:
        item.pop("_norm", None)
    return out


def day_bins(sessions, day_start: int, bin_ms: int) -> list[list]:
    """[bin_index, key] for the dominant activity of each bin that has any.

    key = process name for active time, else the state (idle, locked, ...).
    Bins where less than a fifth of the time is recorded are left out.
    """
    acc: dict[int, dict[str, int]] = {}
    for s in sessions:
        key = (s.process_name or "?") if s.state == "active" else s.state
        t = s.start_ts
        while t < s.end_ts:
            idx = (t - day_start) // bin_ms
            bin_end = day_start + (idx + 1) * bin_ms
            chunk = min(s.end_ts, bin_end) - t
            acc.setdefault(idx, {})
            acc[idx][key] = acc[idx].get(key, 0) + chunk
            t += chunk
    out = []
    for idx in sorted(acc):
        keys = acc[idx]
        if sum(keys.values()) < bin_ms // 5:
            continue
        out.append([idx, max(keys.items(), key=lambda kv: kv[1])[0]])
    return out


def worker_running() -> bool:
    import psutil

    for proc in psutil.process_iter(["cmdline"]):
        cmd = proc.info.get("cmdline") or []
        if "audio-worker" in cmd and any("memorylog" in part for part in cmd):
            return True
    return False


def create_app(
    settings: Settings,
    config_path: Path,
    token: str,
    csrf: str,
    allowed_hosts: set[str],
    idle: security.IdleTracker | None = None,
) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    idle = idle or security.IdleTracker()
    security.install(app, token, csrf, allowed_hosts, idle)
    templates = Jinja2Templates(directory=str(HERE / "templates"))
    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")
    app.state.settings = settings
    paths = settings.paths

    def current_settings() -> Settings:
        return app.state.settings

    def reader() -> Reader:
        if not paths.db.exists():
            raise HTTPException(503, "Aún no hay datos: arranca el colector.")
        return Reader(paths.db)

    def page(request: Request, name: str, **ctx):
        return templates.TemplateResponse(
            request, name, {"csrf": csrf, "nav": name.split(".")[0], **ctx}
        )

    @app.get("/")
    def root():
        return RedirectResponse("/day", status_code=303)

    @app.get("/day")
    def day_page(request: Request):
        return page(request, "day.html")

    @app.get("/search")
    def search_page(request: Request):
        return page(request, "search.html")

    @app.get("/settings")
    def settings_page(request: Request):
        return page(request, "settings.html")

    @app.get("/status")
    def status_page(request: Request):
        return page(request, "status.html")

    @app.get("/meetings")
    def meetings_page(request: Request):
        return page(request, "meetings.html")

    @app.get("/api/processing")
    def api_processing():
        now = now_ms()
        hour_ago = now - 3_600_000
        collector: dict = {
            "active": False,
            "state": None,
            "last_activity": None,
            "active_meetings": [],
        }
        ocr: dict = {"counts": {}, "last_hour": 0, "last_ts": None, "oldest_pending_ts": None}
        audio_db: dict = {"segments_last_hour": 0, "speech_seconds_last_hour": 0, "last_ts": None}
        active_meetings: list[dict] = []
        if paths.db.exists():
            r = Reader(paths.db)
            try:
                last = r.last_activity_ts()
                current = r.open_sessions()
                ocr = r.ocr_stats(hour_ago)
                audio_db = r.audio_stats(hour_ago)
                open_fn = getattr(r, "open_meetings", None)
                if callable(open_fn):
                    active_meetings = [_meeting_dict(m) for m in open_fn()]
            finally:
                r.close()
            collector = {
                "active": last is not None and now - last < 60_000,
                "state": current[-1].state if current else None,
                "last_activity": last,
                "active_meetings": active_meetings,
            }
        spool = (
            Spool(paths.audio_spool).stats()
            if paths.audio_spool.exists()
            else {
                "pending_chunks": 0,
                "pending_seconds": 0,
                "oldest_pending_ts": None,
                "awaiting_ingest": 0,
            }
        )
        live = current_settings()
        audio_cfg = live.audio
        rtf = estimate_rtf(audio_cfg.model, audio_cfg.cpu_threads)
        meeting_app = None
        if active_meetings:
            meeting_app = active_meetings[-1].get("service") or active_meetings[-1]["app"]
        if meeting_app is None and audio_cfg.capture_mic and audio_cfg.mic_mode == "meetings":
            try:
                from memorylog.audio.meeting import MeetingDetector

                meeting_app = MeetingDetector(audio_cfg).detect()
            except Exception as exc:
                log.debug("meeting detection failed: %s", describe_error(exc))
        return {
            "now": now,
            "collector": collector,
            "audio": {
                "enabled": audio_cfg.enabled
                and (audio_cfg.capture_system or audio_cfg.capture_mic),
                "sources": [
                    s
                    for s, on in (
                        ("sistema", audio_cfg.capture_system),
                        ("micrófono", audio_cfg.capture_mic),
                    )
                    if on
                ],
                "model": audio_cfg.model,
                "threads": audio_cfg.cpu_threads,
                "mic_mode": audio_cfg.mic_mode if audio_cfg.capture_mic else "off",
                "meeting_app": meeting_app,
                "worker_running": worker_running(),
                **spool,
                "eta_seconds": round(spool["pending_seconds"] * rtf),
                **audio_db,
            },
            "ocr": {"enabled": live.ocr.enabled, **ocr},
            "disk": disk_usage(paths),
        }

    @app.get("/api/day")
    def api_day(day: str | None = Query(None, alias="date")):
        try:
            d = date.fromisoformat(day) if day else date.today()
            start, end = day_bounds(d)
        except (ValueError, OSError, OverflowError):
            raise HTTPException(400, "Fecha no válida") from None
        shown_end = min(end, max(start, now_ms()))
        r = reader()
        try:
            sessions = clip(r.sessions_between(start, end), start, shown_end)
            audio = r.audio_between(start, end)
            meetings = r.meetings_between(start, end)
        finally:
            r.close()
        shots = _day_shots(paths.db, start, end)
        cfg = current_settings().timeline
        blocks = []
        for b in build_blocks(sessions, 0):
            blocks.append(
                {
                    "start": b.start,
                    "end": b.end,
                    "state": b.state,
                    "process": b.process,
                    "titles": block_titles(b, cfg),
                    "open": b.open,
                }
            )
        app_totals, state_totals = totals(sessions)
        return {
            "date": d.isoformat(),
            "start": start,
            "end": end,
            "now": now_ms(),
            "blocks": blocks,
            "audio": [
                {
                    "start": s.start,
                    "end": s.end,
                    "who": s.who,
                    "language": s.language,
                    "text": s.text,
                }
                for s in merge_audio(audio, TRANSCRIPT_MERGE_GAP_MS)
            ],
            "shots": shots,
            "app_totals": sorted(app_totals.items(), key=lambda kv: kv[1], reverse=True),
            "state_totals": state_totals,
            "meetings": [
                {
                    "id": m.id,
                    "start": m.start_ts,
                    "end": m.end_ts,
                    "app": m.app,
                    "service": getattr(m, "service", None),
                    "title": getattr(m, "title", None),
                    "open": not m.closed,
                }
                for m in meetings
            ],
        }

    @app.get("/api/week")
    def api_week(start: str | None = None):
        """Seven days from the Monday of `start`, binned for an overview."""
        try:
            base = date.fromisoformat(start) if start else date.today()
            monday = base - timedelta(days=base.weekday())
            bounds = [day_bounds(monday + timedelta(days=i)) for i in range(7)]
        except (ValueError, OSError, OverflowError):
            raise HTTPException(400, "Fecha no válida") from None
        now = now_ms()
        days = []
        r = reader()
        try:
            for i, (d_start, d_end) in enumerate(bounds):
                d = monday + timedelta(days=i)
                shown_end = min(d_end, max(d_start, now))
                sessions = clip(r.sessions_between(d_start, d_end), d_start, shown_end)
                meetings = r.meetings_between(d_start, d_end)
                app_totals, state_totals = totals(sessions)
                active = [s for s in sessions if s.state == "active"]
                days.append(
                    {
                        "date": d.isoformat(),
                        "start": d_start,
                        "bins": day_bins(sessions, d_start, WEEK_BIN_MS),
                        "first": min((s.start_ts for s in active), default=None),
                        "last": max((s.end_ts for s in active), default=None),
                        "active_ms": state_totals.get("active", 0),
                        "app_totals": sorted(
                            app_totals.items(), key=lambda kv: kv[1], reverse=True
                        ),
                        "meetings": [
                            {"start": m.start_ts, "end": m.end_ts, "app": m.app} for m in meetings
                        ],
                    }
                )
        finally:
            r.close()
        return {"monday": monday.isoformat(), "bin_ms": WEEK_BIN_MS, "now": now, "days": days}

    @app.get("/week")
    def week_page(request: Request):
        return page(request, "week.html")

    @app.get("/api/meetings")
    def api_meetings(start: str | None = None, end: str | None = None, limit: int = 100):
        try:
            start_ms = parse_time(start) if start else None
            end_ms = parse_time(end, is_end=True) if end else None
        except (ValueError, OSError, OverflowError):
            raise HTTPException(400, "Fecha no válida") from None
        lim = max(1, min(limit, 500))
        r = reader()
        try:
            meetings = _meetings_recent(r, lim, start_ms, end_ms)
            if meetings:
                lo = min(m.start_ts for m in meetings)
                hi = max(m.end_ts for m in meetings)
                audio = r.audio_between(lo, hi)
            else:
                audio = []
        finally:
            r.close()
        out = []
        for m in meetings:
            segs = [a for a in audio if a.start_ts < m.end_ts and a.end_ts > m.start_ts]
            speech = sum(a.duration_ms for a in segs)
            out.append(_meeting_dict(m, segment_count=len(segs), speech_ms=speech))
        return {"meetings": out}

    @app.get("/api/meetings/{meeting_id}")
    def api_meeting_detail(meeting_id: int):
        r = reader()
        try:
            m = _meeting_by_id(r, meeting_id)
            if m is None:
                raise HTTPException(404, "Reunión no encontrada")
            audio = r.audio_between(m.start_ts, m.end_ts)
        finally:
            r.close()
        shots = _day_shots(paths.db, m.start_ts, m.end_ts + 1)
        spans = merge_audio(audio, TRANSCRIPT_MERGE_GAP_MS)
        transcript = [
            {
                "start": s.start,
                "end": s.end,
                "time": f"{to_local(s.start):%H:%M:%S}",
                "source": s.source,
                "speaker": "Tú" if s.source == "mic" else s.who,
                "language": s.language,
                "text": s.text,
            }
            for s in spans
        ]
        speech = sum(a.duration_ms for a in audio)
        return {
            "meeting": _meeting_dict(m, segment_count=len(audio), speech_ms=speech),
            "transcript": transcript,
            "shots": [
                {
                    **sh,
                    "time": f"{to_local(sh['ts']):%H:%M:%S}",
                    "url": f"/shot/{sh['id']}",
                }
                for sh in shots
            ],
        }

    @app.post("/api/meetings/{meeting_id}")
    async def api_meeting_update(meeting_id: int, request: Request):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "JSON no válido") from None
        if not isinstance(body, dict):
            raise HTTPException(400, "JSON no válido")
        raw_title = body.get("title")
        raw_notes = body.get("notes")
        if raw_title is not None and not isinstance(raw_title, str):
            raise HTTPException(400, "Título no válido")
        if raw_notes is not None and not isinstance(raw_notes, str):
            raise HTTPException(400, "Notas no válidas")
        title = raw_title.strip() or None if isinstance(raw_title, str) else None
        notes = raw_notes.strip() or None if isinstance(raw_notes, str) else None
        if title and len(title) > _MEETING_TITLE_MAX:
            raise HTTPException(400, f"El título no puede superar {_MEETING_TITLE_MAX} caracteres")
        if notes and len(notes) > _MEETING_NOTES_MAX:
            raise HTTPException(400, f"Las notas no pueden superar {_MEETING_NOTES_MAX} caracteres")
        if not paths.db.exists():
            raise HTTPException(503, "Aún no hay datos: arranca el colector.")
        updated, supported = _update_meeting_meta(paths.db, meeting_id, title, notes)
        if not supported:
            return JSONResponse(
                {
                    "ok": False,
                    "detail": (
                        "La base de datos aún no tiene soporte para notas de reunión; "
                        "reinicia el colector para migrarla."
                    ),
                },
                status_code=409,
            )
        if not updated:
            raise HTTPException(404, "Reunión no encontrada")
        r = reader()
        try:
            m = _meeting_by_id(r, meeting_id)
        finally:
            r.close()
        return {"ok": True, "meeting": _meeting_dict(m) if m else None}

    @app.get("/api/detail")
    def api_detail(ts: str, shot_id: str | None = None):
        try:
            ts_int = int(ts)
            if ts_int < 0 or ts_int > _MAX_TS_MS:
                raise ValueError("out of range")
            time_str = f"{to_local(ts_int):%H:%M:%S}"
        except (ValueError, OSError, OverflowError):
            raise HTTPException(400, "Instante no válido") from None
        shot_id_int: int | None = None
        if shot_id is not None:
            try:
                shot_id_int = int(shot_id)
                if shot_id_int <= 0:
                    raise ValueError("invalid shot_id")
            except ValueError:
                raise HTTPException(400, "Captura no válida") from None
        r = reader()
        try:
            shot = r.screenshot(shot_id_int) if shot_id_int is not None else r.screenshot_at(ts_int)
            lookup_ts = shot.ts if (shot_id_int is not None and shot is not None) else ts_int
            session = r.session_at(lookup_ts)
            ocr_text, ocr_note = None, None
            if shot is not None:
                if shot.ocr_state == "done":
                    ocr_text = shot.ocr_text
                elif shot.ocr_state == "same":
                    ocr_text, ocr_note = r.last_text_before(shot), "igual que la captura anterior"
                elif shot.ocr_state in ("pending", "none"):
                    ocr_note = "sin OCR" if shot.ocr_state == "none" else "OCR pendiente"
            audio = merge_audio(
                r.audio_between(lookup_ts - 60_000, lookup_ts + 60_000), TRANSCRIPT_MERGE_GAP_MS
            )
        finally:
            r.close()
        has_file = bool(shot and shot.file_path and (paths.root / shot.file_path).is_file())
        prev_shot_id: int | None = None
        next_shot_id: int | None = None
        monitor_shots: list[dict] = []
        if shot is not None:
            prev_shot_id, next_shot_id, monitor_shots = _adjacent_and_monitor_shots(
                paths.db, shot.id, shot.ts
            )
        return {
            "ts": lookup_ts,
            "time": f"{to_local(lookup_ts):%H:%M:%S}" if lookup_ts != ts_int else time_str,
            "session": None
            if session is None
            else {
                "state": session.state,
                "process": session.process_name,
                "title": session.window_title,
                "start": session.start_ts,
                "end": session.end_ts,
            },
            "shot": None
            if shot is None
            else {
                "id": shot.id,
                "ts": shot.ts,
                "time": f"{to_local(shot.ts):%H:%M:%S}",
                "monitor": shot.monitor,
                "url": f"/shot/{shot.id}" if has_file else None,
                "ocr_text": ocr_text,
                "ocr_note": ocr_note,
                "prev_id": prev_shot_id,
                "next_id": next_shot_id,
                "monitors": monitor_shots,
            },
            "audio": [
                {"start": s.start, "end": s.end, "who": s.who, "text": s.text} for s in audio
            ],
        }

    @app.get("/shot/{shot_id}")
    def shot_file(shot_id: int):
        r = reader()
        try:
            shot = r.screenshot(shot_id)
        finally:
            r.close()
        if shot is None or not shot.file_path:
            raise HTTPException(404)
        base = paths.screenshots.resolve()
        path = (paths.root / shot.file_path).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise HTTPException(404)
        return FileResponse(
            path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"}
        )

    @app.get("/api/search")
    def api_search(
        q: str,
        kind: str = "all",
        start: str | None = None,
        end: str | None = None,
        app: str | None = None,
        sort: str = "recent",
        after: str | None = None,
        offset: int = 0,
        limit: int = 100,
        paged: int = 0,
        grouped: int = 1,
    ):
        if kind not in KINDS:
            raise HTTPException(400, "Tipo no válido")
        if sort not in ("recent", "relevance"):
            raise HTTPException(400, "Orden no válido")
        if offset < 0:
            raise HTTPException(400, "Desplazamiento no válido")
        page_limit = max(1, min(limit, 200))
        app_filter = app.strip().lower() if app and app.strip() else None
        try:
            start_ts = parse_time(start) if start else None
            end_ts = parse_time(end, is_end=True) if end else None
            after_ts: int | None = None
            if after:
                after_ts = int(after) if after.lstrip("-").isdigit() else parse_time(after)
        except (ValueError, OSError, OverflowError):
            raise HTTPException(400, "Fecha no válida") from None
        # When paginating by timestamp cursor (recent), fetch hits strictly older than after_ts.
        eff_end = end_ts
        if sort == "recent" and after_ts is not None:
            eff_end = min(eff_end, after_ts) if eff_end is not None else after_ts

        r = reader()
        try:
            sig = inspect.signature(r.search).parameters
            exact_sql_app = bool(
                app_filter
                and "app" in sig
                and ("." in app_filter or app_filter in ("mic", "micrófono", "microfono"))
            )
            fetch_limit = (
                page_limit + 1 if (sort == "recent" and offset == 0) else offset + page_limit + 1
            )
            if app_filter and not exact_sql_app:
                fetch_limit = min(1000, max(fetch_limit * 4, 400))
            kwargs: dict = {"kinds": KINDS[kind]}
            if exact_sql_app:
                kwargs["app"] = app_filter
            if "sort" in sig:
                kwargs["sort"] = sort
            hits = r.search(_fts_query(q), start_ts, eff_end, limit=fetch_limit, **kwargs)
        except sqlite3.OperationalError:
            raise HTTPException(400, "Consulta no válida") from None
        finally:
            r.close()

        if app_filter and not exact_sql_app:
            hits = [h for h in hits if app_filter in (_hit_who(h) or "").lower()]
        if sort == "recent" and after_ts is not None:
            hits = [h for h in hits if h.ts < after_ts]

        if offset:
            hits = hits[offset:]
        has_more = len(hits) > page_limit
        page_hits = hits[:page_limit]
        grouped_out = _group_search_hits(page_hits, sort=sort, grouped=bool(grouped))
        if not paged:
            return grouped_out
        next_after = (
            str(page_hits[-1].ts) if (has_more and sort == "recent" and page_hits) else None
        )
        next_offset = offset + len(page_hits) if has_more else offset
        return {
            "hits": grouped_out,
            "raw_count": len(page_hits),
            "has_more": has_more,
            "next_after": next_after,
            "next_offset": next_offset,
        }

    @app.get("/api/settings")
    def api_settings_get():
        sections, warning = settings_io.describe_file(config_path)
        payload: dict = {"sections": sections, "path": str(config_path)}
        if warning is not None:
            payload["warning"] = warning
        return payload

    @app.post("/api/settings")
    async def api_settings_post(request: Request):
        try:
            changes = await request.json()
        except Exception:
            raise HTTPException(400, "JSON no válido") from None
        if not isinstance(changes, dict):
            raise HTTPException(400, "JSON no válido")
        try:
            validated = settings_io.save(config_path, changes)
        except ValidationError as exc:
            errors = [
                {"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]}
                for e in exc.errors()
            ]
            return JSONResponse({"ok": False, "errors": errors}, status_code=422)
        except KeyError as exc:
            return JSONResponse(
                {"ok": False, "errors": [{"field": str(exc), "message": "campo desconocido"}]},
                status_code=422,
            )
        except TOMLKitError:
            return JSONResponse(
                {
                    "ok": False,
                    "errors": [
                        {"field": "config", "message": "config.toml tiene sintaxis TOML no válida"}
                    ],
                },
                status_code=422,
            )
        app.state.settings = validated
        return {"ok": True}

    @app.post("/api/exclusions/quick")
    async def api_exclusions_quick(request: Request):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "JSON no válido") from None
        if not isinstance(body, dict):
            raise HTTPException(400, "JSON no válido")
        proc = body.get("process")
        mode = body.get("mode")
        if not isinstance(proc, str) or mode not in ("full", "screen"):
            raise HTTPException(400, "Parámetros no válidos")
        try:
            validated, added = settings_io.add_exclusion(config_path, proc, mode)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except (ValidationError, TOMLKitError) as exc:
            log.warning("quick exclusion failed: %s", describe_error(exc))
            return JSONResponse(
                {"ok": False, "detail": "No se pudo guardar config.toml."}, status_code=422
            )
        app.state.settings = validated
        return {"ok": True, "added": added, "process": proc.strip().lower(), "mode": mode}

    @app.get("/api/status")
    def api_status():
        last = None
        state = None
        ocr = {}
        if paths.db.exists():
            r = Reader(paths.db)
            try:
                last = r.last_activity_ts()
                current = r.open_sessions()
                state = current[-1].state if current else None
                ocr = r.ocr_counts()
            finally:
                r.close()
        active = last is not None and now_ms() - last < 60_000
        return {
            "daemon_active": active,
            "state": state,
            "last_activity": iso(last) if last else None,
            "ocr": ocr,
            "audio_pending": Spool(paths.audio_spool).pending_count()
            if paths.audio_spool.exists()
            else 0,
        }

    return app


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


HOST = "127.0.0.1"


def run_ui(settings: Settings, config_path: Path, open_browser: bool = True) -> int:
    import uvicorn

    from memorylog.logging_setup import setup_logging

    paths = settings.paths
    setup_logging(paths.logs, "ui.log")
    existing = launcher.live_state(paths.root)
    if existing is not None:
        if open_browser:
            webbrowser.open(launcher.url(existing))
        return 0
    token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    port = free_port()
    idle = security.IdleTracker()
    app = create_app(
        settings, config_path, token, csrf, {f"{HOST}:{port}", f"localhost:{port}"}, idle
    )
    server = uvicorn.Server(
        uvicorn.Config(app, host=HOST, port=port, log_config=None, access_log=False, lifespan="off")
    )

    def watchdog() -> None:
        while not server.should_exit:
            time.sleep(5)
            limit = app.state.settings.ui.idle_exit_min * 60
            if idle.idle_seconds() > limit:
                log.info("ui idle, exiting")
                server.should_exit = True

    threading.Thread(target=watchdog, name="ui-idle", daemon=True).start()
    state = launcher.write_state(paths.root, port, token)
    log.info("ui listening on %s:%d", HOST, port)
    if open_browser:

        def _open_when_ready() -> None:
            if launcher.wait_until_listening(HOST, port, stop_check=lambda: server.should_exit):
                webbrowser.open(launcher.url(state))

        threading.Thread(target=_open_when_ready, name="ui-browser", daemon=True).start()
    try:
        server.run()
    except Exception as exc:
        log.error("ui server failed: %s", describe_error(exc))
        return 1
    finally:
        launcher.clear_state(paths.root)
    return 0
