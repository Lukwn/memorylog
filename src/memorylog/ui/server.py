"""Local web UI (FastAPI). Reads the DB; narrow validated writes only (config.toml, meeting
title/notes, voice labels, privacy purge)."""

from __future__ import annotations

import functools
import io
import logging
import os
import socket
import sqlite3
import threading
import time
import webbrowser
from datetime import date, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool
from tomlkit.exceptions import TOMLKitError

from memorylog.audio import speakers as spk_audio
from memorylog.audio.clips import available_clip_ids
from memorylog.audio.hallucinations import normalise
from memorylog.audio.spool import Spool
from memorylog.config import Settings
from memorylog.db import queries as db_queries
from memorylog.db import speakers as spk_db
from memorylog.db.queries import Reader
from memorylog.db.schema import connect as connect_db
from memorylog.health import describe_status, read_status
from memorylog.logging_setup import describe_error
from memorylog.mcp_server import _fts_query
from memorylog.timeline import (
    TRANSCRIPT_MERGE_GAP_MS,
    annotate_meeting_speakers,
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
PURGE_CONFIRM_WORD = "BORRAR"
_MAX_WAV_BYTES = 20 * 1024 * 1024


class PurgeRequest(BaseModel):
    start: str | None = None
    end: str | None = None
    process: str | None = None
    pattern: str | None = None
    apply: bool = False
    confirm: str | None = None


# Same vocabulary as the MCP `search` tool ('screen' is the MCP name for OCR text).
KINDS = {
    "all": None,
    "title": ("title",),
    "audio": ("audio",),
    "ocr": ("ocr",),
    "screen": ("ocr",),
    "meeting": ("meeting",),
}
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
    voice_clips_bytes = _dir_bytes(paths.voice_clips)
    models_bytes = _dir_bytes(paths.models)
    return {
        "db_bytes": db_bytes,
        "screenshots_bytes": screenshots_bytes,
        "audio_spool_bytes": audio_spool_bytes,
        "audio_archive_bytes": audio_archive_bytes,
        "voice_clips_bytes": voice_clips_bytes,
        "models_bytes": models_bytes,
        "total_bytes": (
            db_bytes
            + screenshots_bytes
            + audio_spool_bytes
            + audio_archive_bytes
            + voice_clips_bytes
            + models_bytes
        ),
    }


def _first_clip_id(segment_ids: list[int], clip_ids: set[int]) -> int | None:
    for sid in segment_ids:
        if sid in clip_ids:
            return sid
    return None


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
        if getattr(h.audio, "speaker_name", None):
            return h.audio.speaker_name
        return "micrófono" if h.audio.source == "mic" else h.audio.source_process
    if h.shot is not None:
        return h.shot.process_name
    if getattr(h, "meeting", None) is not None:
        return h.meeting.service or h.meeting.app
    return None


def _hit_sem_key(h) -> tuple[str, int]:
    if h.audio is not None:
        return ("audio", h.audio.id)
    if getattr(h, "meeting", None) is not None:
        return ("meeting", h.meeting.id)
    return (h.kind, h.ts)


def _group_search_hits(
    hits: list,
    *,
    sort: str,
    grouped: bool,
    scores: dict[tuple[str, int], float] | None = None,
) -> list[dict]:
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
        item = {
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
        if getattr(h, "meeting", None) is not None:
            item["meeting_id"] = h.meeting.id
        if scores is not None:
            sc = scores.get(_hit_sem_key(h))
            if sc is not None:
                item["score"] = round(float(sc), 3)
        out.append(item)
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


class _TtlValue:
    """Thread-safe value recomputed at most every `ttl_s` seconds (or when `key` changes)."""

    def __init__(self, ttl_s: float, fn):
        self._ttl = ttl_s
        self._fn = fn
        self._lock = threading.Lock()
        self._at: float | None = None
        self._key = None
        self._value = None

    def get(self, key=None):
        with self._lock:
            now = time.monotonic()
            if self._at is None or key != self._key or now - self._at >= self._ttl:
                self._value = self._fn()
                self._at = now
                self._key = key
            return self._value


def worker_running() -> bool:
    import psutil

    for proc in psutil.process_iter(["cmdline"]):
        cmd = proc.info.get("cmdline") or []
        if "audio-worker" in cmd and any("memorylog" in part for part in cmd):
            return True
    return False


# Same drawing as the tray icon: (paused, meeting) per state.
ICON_STATES = {"active": (False, False), "paused": (True, False), "meeting": (False, True)}
_ICON_CACHE = "public, max-age=86400"


@functools.cache
def icon_bytes(state: str, fmt: str) -> bytes:
    from memorylog.collector.tray import make_icon

    paused, meeting = ICON_STATES[state]
    buf = io.BytesIO()
    img = make_icon(paused, meeting=meeting)
    if fmt == "ico":
        img.save(buf, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
    else:
        img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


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
    app.state.semantic_embedder = None
    paths = settings.paths

    def current_settings() -> Settings:
        return app.state.settings

    def _detect_meeting_app():
        from memorylog.audio.meeting import MeetingDetector

        try:
            return MeetingDetector(current_settings().audio).detect()
        except Exception as exc:
            log.debug("meeting detection failed: %s", describe_error(exc))
            return None

    # /api/processing is polled every few seconds by the status page: walking the data
    # dir, enumerating processes and probing audio sessions are cached briefly.
    disk_cache = _TtlValue(60.0, lambda: disk_usage(paths))
    worker_cache = _TtlValue(5.0, lambda: worker_running())
    meeting_cache = _TtlValue(10.0, _detect_meeting_app)

    def _semantic_embedder():
        live = current_settings()
        if not live.semantic.enabled:
            return None
        cached = app.state.semantic_embedder
        if cached is not None and getattr(cached, "model_name", None) == live.semantic.model:
            return cached
        from memorylog import search_semantic

        if not search_semantic.is_semantic_model_present(paths.models, live.semantic.model):
            app.state.semantic_embedder = None
            return None
        app.state.semantic_embedder = search_semantic.OnnxTextEmbedder(
            search_semantic.semantic_model_dir(paths.models, live.semantic.model),
            live.semantic.model,
            cpu_threads=live.audio.cpu_threads,
        )
        return app.state.semantic_embedder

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

    @app.get("/favicon.ico")
    def favicon():
        return Response(
            icon_bytes("active", "ico"),
            media_type="image/x-icon",
            headers={"Cache-Control": _ICON_CACHE},
        )

    @app.get("/icon/{state}.png")
    def state_icon(state: str):
        if state not in ICON_STATES:
            raise HTTPException(404)
        return Response(
            icon_bytes(state, "png"), media_type="image/png", headers={"Cache-Control": _ICON_CACHE}
        )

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

    @app.get("/speakers")
    def speakers_page(request: Request):
        return page(request, "speakers.html")

    @app.get("/privacy")
    def privacy_page(request: Request):
        return page(request, "privacy.html")

    @app.post("/api/privacy/purge")
    def api_privacy_purge(req: PurgeRequest):
        """Dry-run (default) or apply a filtered purge; sync def = runs in the threadpool."""
        import re

        from memorylog.db.store import Store
        from memorylog.export_md import refresh_exports

        try:
            start_ms = parse_time(req.start) if req.start else None
            end_ms = parse_time(req.end, is_end=True) if req.end else None
        except ValueError:
            raise HTTPException(400, "Fecha no válida") from None
        if req.apply and (req.confirm or "").strip() != PURGE_CONFIRM_WORD:
            raise HTTPException(400, f"Escribe {PURGE_CONFIRM_WORD} para confirmar el borrado.")
        if not paths.db.exists():
            raise HTTPException(503, "Aún no hay datos: arranca el colector.")
        store = Store(paths.db)
        try:
            summary = store.purge(
                start_ms=start_ms,
                end_ms=end_ms,
                process=req.process,
                pattern=req.pattern,
                dry_run=not req.apply,
                data_root=paths.root,
            )
        except re.error:
            raise HTTPException(400, "Expresión regular no válida.") from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None  # Spanish messages from Store.purge
        finally:
            store.close()
        rewritten = 0
        if req.apply:
            live = current_settings()
            rewritten = refresh_exports(paths.db, live.export_dir, summary.days, live.timeline)
            log.info(
                "privacy purge applied from the ui: %d rows, %d files",
                summary.total_rows,
                summary.files_removed,
            )
        return {
            "dry_run": summary.dry_run,
            "sessions": summary.sessions,
            "screenshots": summary.screenshots,
            "audio_segments": summary.audio_segments,
            "meetings": summary.meetings,
            "fts_rows": summary.fts_rows,
            "files_removed": summary.files_removed,
            "days": [d.isoformat() for d in summary.days],
            "markdown_rewritten": rewritten,
        }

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
        speaker_count = 0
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
                spk_fn = getattr(r, "speaker_stats", None)
                if callable(spk_fn):
                    speaker_count = spk_fn().get("speakers", 0)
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
            meeting_app = meeting_cache.get(key=id(audio_cfg))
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
                "worker_running": worker_cache.get(),
                **spool,
                "eta_seconds": round(spool["pending_seconds"] * rtf),
                **audio_db,
            },
            "ocr": {"enabled": live.ocr.enabled, **ocr},
            "speakers": {
                "enabled": live.speakers.enabled,
                "model": live.speakers.model,
                "model_present": spk_audio.is_speaker_model_present(
                    paths.models, live.speakers.model
                ),
                "speaker_count": speaker_count,
            },
            "disk": disk_cache.get(),
            "daemon": _daemon_health(),
        }

    def _daemon_health() -> dict:
        st = read_status(paths.root)
        return {
            "known": st is not None,
            "stale": bool(st and st.get("stale")),
            "lines": describe_status(st),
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
        clip_ids = available_clip_ids(paths.voice_clips)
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
                    "source": s.source,
                    "process": s.process,
                    "who": s.who,
                    "speaker_id": s.speaker_id,
                    "speaker_name": s.speaker_name,
                    "segment_ids": s.segment_ids,
                    "has_embedding": s.has_embedding,
                    "clip_id": _first_clip_id(s.segment_ids, clip_ids),
                    "manual": s.speaker_manual,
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
        live = current_settings()
        r = reader()
        try:
            m = _meeting_by_id(r, meeting_id)
            if m is None:
                raise HTTPException(404, "Reunión no encontrada")
            audio = r.audio_between(m.start_ts, m.end_ts)
            emb_fn = getattr(r, "audio_embeddings_between", None)
            embeddings = (
                emb_fn(m.start_ts, m.end_ts)
                if callable(emb_fn) and live.speakers.cluster_unknown
                else {}
            )
            spk_fn = getattr(r, "speakers_list", None)
            enrolled = spk_fn() if callable(spk_fn) else []
        finally:
            r.close()
        shots = _day_shots(paths.db, m.start_ts, m.end_ts + 1)
        annotated, clusters = annotate_meeting_speakers(
            audio,
            embeddings,
            self_name=live.speakers.self_name,
            cluster_unknown=live.speakers.cluster_unknown,
            cluster_threshold=live.speakers.cluster_threshold,
        )
        cluster_seg_ids: dict[str, list[int]] = {}
        for seg_id, label in clusters.items():
            cluster_seg_ids.setdefault(label, []).append(seg_id)

        spans = merge_audio(annotated, TRANSCRIPT_MERGE_GAP_MS)
        clip_ids = available_clip_ids(paths.voice_clips)
        transcript = []
        part_map: dict[tuple[str, int | None, str], dict] = {}
        for s in spans:
            cid = clusters.get(s.segment_ids[0]) if s.speaker_id is None and s.segment_ids else None
            c_seg_ids = cluster_seg_ids.get(cid, []) if cid else []
            seg_clip = _first_clip_id(s.segment_ids, clip_ids)
            transcript.append(
                {
                    "start": s.start,
                    "end": s.end,
                    "time": f"{to_local(s.start):%H:%M:%S}",
                    "source": s.source,
                    "process": s.process,
                    "speaker": s.who,
                    "speaker_id": s.speaker_id,
                    "segment_ids": s.segment_ids,
                    "cluster_id": cid,
                    "cluster_segment_ids": c_seg_ids,
                    "has_embedding": s.has_embedding,
                    "clip_id": seg_clip,
                    "manual": s.speaker_manual,
                    "language": s.language,
                    "text": s.text,
                }
            )
            p_key = (s.source, s.speaker_id, s.who)
            entry = part_map.get(p_key)
            if entry is None:
                entry = {
                    "label": s.who,
                    "source": s.source,
                    "speaker_id": s.speaker_id,
                    "cluster_id": cid,
                    "segment_ids": list(c_seg_ids if cid else s.segment_ids),
                    "speech_ms": 0,
                    "has_embedding": s.has_embedding,
                    "clip_id": _first_clip_id(c_seg_ids if cid else s.segment_ids, clip_ids),
                }
                part_map[p_key] = entry
            elif not cid:
                entry["segment_ids"].extend(s.segment_ids)
                entry["has_embedding"] = entry["has_embedding"] or s.has_embedding
                if entry["clip_id"] is None:
                    entry["clip_id"] = seg_clip
            entry["speech_ms"] += s.speech_ms

        participants = sorted(part_map.values(), key=lambda p: p["speech_ms"], reverse=True)
        speech = sum(a.duration_ms for a in audio)
        return {
            "meeting": _meeting_dict(m, segment_count=len(audio), speech_ms=speech),
            "transcript": transcript,
            "participants": participants,
            "speakers": [
                {"id": sp.id, "name": sp.name, "sample_count": sp.sample_count} for sp in enrolled
            ],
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
        clip_ids = available_clip_ids(paths.voice_clips)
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
                {
                    "start": s.start,
                    "end": s.end,
                    "source": s.source,
                    "process": s.process,
                    "who": s.who,
                    "speaker_id": s.speaker_id,
                    "speaker_name": s.speaker_name,
                    "segment_ids": s.segment_ids,
                    "has_embedding": s.has_embedding,
                    "clip_id": _first_clip_id(s.segment_ids, clip_ids),
                    "manual": s.speaker_manual,
                    "text": s.text,
                }
                for s in audio
            ],
        }

    @app.get("/clip/{segment_id}")
    def clip_file(segment_id: int):
        if segment_id <= 0:
            raise HTTPException(404)
        base = paths.voice_clips.resolve()
        path = (paths.voice_clips / f"{segment_id}.wav").resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})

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

    @app.get("/api/search/semantic-status")
    def api_search_semantic_status():
        from memorylog import search_semantic

        live = current_settings()
        cached = app.state.semantic_embedder
        present = (
            cached is not None and getattr(cached, "model_name", None) == live.semantic.model
        ) or search_semantic.is_semantic_model_present(paths.models, live.semantic.model)
        stats = search_semantic.semantic_stats(paths.db, live.semantic.model)
        return {
            "enabled": live.semantic.enabled,
            "model": live.semantic.model,
            "model_present": present,
            "min_score": live.semantic.min_score,
            **stats,
        }

    @app.post("/api/search/reindex")
    def api_search_reindex():
        from memorylog import search_semantic

        if not paths.db.exists():
            raise HTTPException(503, "Aún no hay datos: arranca el colector.")
        live = current_settings()
        conn = connect_db(paths.db, readonly=True)
        try:
            v = int(conn.execute("PRAGMA user_version").fetchone()[0])
        finally:
            conn.close()
        if v < 8:
            return JSONResponse(
                {
                    "ok": False,
                    "detail": (
                        "La base de datos aún no tiene esquema v8 para búsqueda semántica; "
                        "reinicia el colector."
                    ),
                },
                status_code=409,
            )
        embedder = _semantic_embedder()
        if embedder is None:
            return JSONResponse(
                {
                    "ok": False,
                    "detail": (
                        f"Falta descargar el modelo '{live.semantic.model}': "
                        f"ejecuta `memorylog search download-model --model {live.semantic.model}`."
                    ),
                },
                status_code=409,
            )
        counts = search_semantic.index_semantic_db(paths.db, embedder)
        return {
            "ok": True,
            **counts,
            "stats": search_semantic.semantic_stats(paths.db, live.semantic.model),
        }

    @app.get("/api/search")
    def api_search(
        q: str,
        kind: str = "all",
        start: str | None = None,
        end: str | None = None,
        app: str | None = None,
        speaker: str | None = None,
        sort: str = "recent",
        after: str | None = None,
        offset: int = 0,
        limit: int = 100,
        paged: int = 0,
        grouped: int = 1,
        mode: str = "keyword",
    ):
        if kind not in KINDS:
            raise HTTPException(400, "Tipo no válido")
        if sort not in ("recent", "relevance"):
            raise HTTPException(400, "Orden no válido")
        if mode not in ("keyword", "semantic", "hybrid"):
            raise HTTPException(400, "Modo de búsqueda no válido")
        if offset < 0:
            raise HTTPException(400, "Desplazamiento no válido")
        page_limit = max(1, min(limit, 200))
        app_filter = app.strip().lower() if app and app.strip() else None
        speaker_filter = speaker.strip() if speaker and speaker.strip() else None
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
        if sort == "recent" and after_ts is not None and mode == "keyword":
            eff_end = min(eff_end, after_ts) if eff_end is not None else after_ts

        if mode in ("semantic", "hybrid"):
            if not paths.db.exists():
                raise HTTPException(503, "Aún no hay datos: arranca el colector.")
            from memorylog import search_semantic

            live = current_settings()
            embedder = _semantic_embedder()
            if mode == "semantic":
                if embedder is None:
                    return JSONResponse(
                        {
                            "ok": False,
                            "detail": (
                                f"Falta el modelo semántico '{live.semantic.model}'. "
                                "Descárgalo con "
                                f"`memorylog search download-model --model {live.semantic.model}`."
                            ),
                        },
                        status_code=409,
                    )
                sem_hits = search_semantic.semantic_search(
                    paths.db,
                    q,
                    embedder,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    kinds=KINDS[kind],
                    app=app_filter,
                    speaker=speaker_filter,
                    limit=offset + page_limit + 1,
                    min_score=live.semantic.min_score,
                )
                scores = {_hit_sem_key(h): sc for h, sc in sem_hits}
                hits = [h for h, _ in sem_hits]
                if offset:
                    hits = hits[offset:]
                has_more = len(hits) > page_limit
                page_hits = hits[:page_limit]
                grouped_out = _group_search_hits(
                    page_hits, sort="relevance", grouped=False, scores=scores
                )
                if not paged:
                    return grouped_out
                return {
                    "hits": grouped_out,
                    "raw_count": len(page_hits),
                    "has_more": has_more,
                    "next_after": None,
                    "next_offset": offset + len(page_hits) if has_more else offset,
                }

            # hybrid mode
            sem_hits = (
                search_semantic.semantic_search(
                    paths.db,
                    q,
                    embedder,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    kinds=KINDS[kind],
                    app=app_filter,
                    speaker=speaker_filter,
                    limit=offset + page_limit + 1,
                    min_score=live.semantic.min_score,
                )
                if embedder is not None
                else []
            )
            scores = {_hit_sem_key(h): sc for h, sc in sem_hits}
            r = reader()
            try:
                fts_hits = r.search(
                    _fts_query(q),
                    start_ts,
                    end_ts,
                    limit=offset + page_limit + 1,
                    kinds=KINDS[kind],
                    app=app_filter,
                    speaker=speaker_filter,
                    sort="relevance",
                )
            except sqlite3.OperationalError:
                fts_hits = []
            finally:
                r.close()
            merged = search_semantic.hybrid_merge(fts_hits, sem_hits, limit=offset + page_limit + 1)
            if offset:
                merged = merged[offset:]
            has_more = len(merged) > page_limit
            page_hits = merged[:page_limit]
            grouped_out = _group_search_hits(
                page_hits, sort="relevance", grouped=bool(grouped), scores=scores
            )
            if not paged:
                return grouped_out
            return {
                "hits": grouped_out,
                "raw_count": len(page_hits),
                "has_more": has_more,
                "next_after": None,
                "next_offset": offset + len(page_hits) if has_more else offset,
            }

        r = reader()
        try:
            fetch_limit = (
                page_limit + 1 if (sort == "recent" and offset == 0) else offset + page_limit + 1
            )
            # The app filter runs in SQL (substring, like MCP and semantic search):
            # no more fetching 1000 rows to filter them in Python.
            hits = r.search(
                _fts_query(q),
                start_ts,
                eff_end,
                limit=fetch_limit,
                kinds=KINDS[kind],
                app=app_filter,
                speaker=speaker_filter,
                sort=sort,
            )
        except sqlite3.OperationalError:
            raise HTTPException(400, "Consulta no válida") from None
        finally:
            r.close()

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
        if (
            validated.semantic.model != app.state.settings.semantic.model
            or not validated.semantic.enabled
        ):
            app.state.semantic_embedder = None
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

    def _ensure_v7_db() -> JSONResponse | None:
        if not paths.db.exists():
            raise HTTPException(503, "Aún no hay datos: arranca el colector.")
        conn = connect_db(paths.db, readonly=True)
        try:
            v = conn.execute("PRAGMA user_version").fetchone()[0]
        finally:
            conn.close()
        if v < 7:
            return JSONResponse(
                {
                    "ok": False,
                    "detail": (
                        "La base de datos aún no tiene soporte para perfiles de voz (v7); "
                        "reinicia el colector para migrarla."
                    ),
                },
                status_code=409,
            )
        return None

    @app.get("/api/speakers")
    def api_speakers():
        live = current_settings()
        spk_cfg = live.speakers
        model_present = spk_audio.is_speaker_model_present(paths.models, spk_cfg.model)
        speakers_out: list[dict] = []
        stats = {"speakers": 0, "with_embedding": 0, "identified": 0}
        recent_out: list[dict] = []
        similar_pairs: list[dict] = []
        if paths.db.exists():
            r = Reader(paths.db)
            try:
                if hasattr(r, "speakers_list"):
                    speakers_out = [
                        {
                            "id": sp.id,
                            "name": sp.name,
                            "sample_count": sp.sample_count,
                            "segment_count": sp.segment_count,
                            "model": sp.model,
                            "created_ts": sp.created_ts,
                            "updated_ts": sp.updated_ts,
                        }
                        for sp in r.speakers_list()
                    ]
                if hasattr(r, "speaker_stats"):
                    stats = r.speaker_stats()
                if hasattr(r, "recent_unidentified_audio"):
                    clip_ids = available_clip_ids(paths.voice_clips)
                    for seg in r.recent_unidentified_audio(50):
                        dt = to_local(seg.start_ts)
                        recent_out.append(
                            {
                                "id": seg.id,
                                "start": seg.start_ts,
                                "end": seg.end_ts,
                                "date": f"{dt:%Y-%m-%d}",
                                "time": f"{dt:%H:%M:%S}",
                                "process": seg.source_process or "audio del sistema",
                                "language": seg.language,
                                "clip_id": seg.id if seg.id in clip_ids else None,
                                "text": seg.transcript,
                            }
                        )
            finally:
                r.close()
            if len(speakers_out) >= 2:
                warn_thr = max(0.35, spk_cfg.threshold - 0.05)
                similar_pairs = spk_db.speaker_similarity_pairs(
                    paths.db,
                    min_similarity=warn_thr,
                    warn_threshold=warn_thr,
                )
        return {
            "enabled": spk_cfg.enabled,
            "model": spk_cfg.model,
            "model_present": model_present,
            "threshold": spk_cfg.threshold,
            "speakers": speakers_out,
            "stats": stats,
            "recent_unidentified": recent_out,
            "similar_pairs": similar_pairs,
        }

    @app.post("/api/speakers")
    async def api_speakers_create(request: Request):
        err = _ensure_v7_db()
        if err is not None:
            return err
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "JSON no válido") from None
        if not isinstance(body, dict) or not isinstance(body.get("name"), str):
            raise HTTPException(400, "Falta el nombre de la persona")
        live = current_settings()
        try:
            sp = spk_db.create_speaker(paths.db, body["name"], model=live.speakers.model)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return {
            "ok": True,
            "speaker": {
                "id": sp.id,
                "name": sp.name,
                "sample_count": sp.sample_count,
                "segment_count": sp.segment_count,
            },
        }

    @app.post("/api/speakers/assign")
    async def api_speakers_assign(request: Request):
        err = _ensure_v7_db()
        if err is not None:
            return err
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "JSON no válido") from None
        if not isinstance(body, dict):
            raise HTTPException(400, "JSON no válido")
        raw_ids = body.get("segment_ids")
        if not isinstance(raw_ids, list) or not raw_ids:
            raise HTTPException(400, "Faltan segment_ids")
        try:
            seg_ids = [int(x) for x in raw_ids]
        except (TypeError, ValueError):
            raise HTTPException(400, "segment_ids no válidos") from None

        if body.get("unassign"):
            cleared = spk_db.unassign_segments(paths.db, seg_ids)
            return {"ok": True, "unassigned": cleared}

        speaker_id = body.get("speaker_id")
        if speaker_id is not None:
            try:
                speaker_id = int(speaker_id)
            except (TypeError, ValueError):
                raise HTTPException(400, "speaker_id no válido") from None
        speaker_name = body.get("speaker_name")
        if speaker_name is not None and not isinstance(speaker_name, str):
            raise HTTPException(400, "speaker_name no válido")
        enroll = bool(body.get("enroll", True))
        reidentify_all = bool(body.get("reidentify_all", False))
        re_start = body.get("reidentify_start")
        re_end = body.get("reidentify_end")
        try:
            re_start_i = int(re_start) if re_start is not None else None
            re_end_i = int(re_end) if re_end is not None else None
        except (TypeError, ValueError):
            raise HTTPException(400, "Rango de re-identificación no válido") from None

        live = current_settings()
        try:
            res = await run_in_threadpool(
                spk_db.assign_segments,
                paths.db,
                seg_ids,
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                enroll=enroll,
                reidentify_start=re_start_i,
                reidentify_end=re_end_i,
                reidentify_all=reidentify_all,
                threshold=live.speakers.threshold,
                model=live.speakers.model,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from None
        return {"ok": True, **res}

    @app.post("/api/speakers/reidentify")
    async def api_speakers_reidentify(request: Request):
        err = _ensure_v7_db()
        if err is not None:
            return err
        try:
            body = await request.json()
        except Exception:
            body = {}
        if body is None:
            body = {}
        if not isinstance(body, dict):
            raise HTTPException(400, "JSON no válido")
        only_unassigned = bool(body.get("only_unassigned", True))
        try:
            start_ms = parse_time(body["start"]) if body.get("start") else None
            end_ms = parse_time(body["end"], is_end=True) if body.get("end") else None
        except (ValueError, TypeError, OverflowError):
            raise HTTPException(400, "Fecha no válida") from None
        live = current_settings()
        updated = await run_in_threadpool(
            spk_db.reidentify_segments,
            paths.db,
            start_ts=start_ms,
            end_ts=end_ms,
            threshold=live.speakers.threshold,
            only_unassigned=only_unassigned,
        )
        return {"ok": True, "updated": updated}

    @app.post("/api/speakers/enroll-wav")
    async def api_speakers_enroll_wav(name: str, request: Request):
        err = _ensure_v7_db()
        if err is not None:
            return err
        live = current_settings()
        if not spk_audio.is_speaker_model_present(paths.models, live.speakers.model):
            return JSONResponse(
                {
                    "ok": False,
                    "detail": (
                        f"Falta el modelo de voz '{live.speakers.model}'. "
                        "Descárgalo con `memorylog speakers download-model`."
                    ),
                },
                status_code=409,
            )
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > _MAX_WAV_BYTES:
            raise HTTPException(413, "El archivo WAV supera el límite de 20 MB")
        raw = await request.body()
        if not raw:
            raise HTTPException(400, "Archivo WAV vacío")
        if len(raw) > _MAX_WAV_BYTES:
            raise HTTPException(413, "El archivo WAV supera el límite de 20 MB")

        def _enroll():
            # VAD + ONNX embedding take seconds: run them off the event loop.
            try:
                samples = spk_audio.read_wav_bytes_16k(raw)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from None

            from memorylog.audio.worker import _VAD_PARAMS, _collect_speech, _silero_vad

            speech = _silero_vad(samples, _VAD_PARAMS["system"])
            clean = _collect_speech(samples, speech) if speech else samples
            embedder = spk_audio.OnnxSpeakerEmbedder(
                spk_audio.speaker_model_path(paths.models, live.speakers.model),
                cpu_threads=live.audio.cpu_threads,
            )
            vec = embedder.embed(clean)
            if vec is None:
                raise HTTPException(400, "No se detectó suficiente voz útil en el WAV.")
            dur_ms = int(round(clean.size * 1000 / 16000))
            try:
                return spk_db.enroll_embedding(
                    paths.db, name, vec, duration_ms=dur_ms, model=live.speakers.model
                )
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from None

        sp = await run_in_threadpool(_enroll)
        return {
            "ok": True,
            "speaker": {
                "id": sp.id,
                "name": sp.name,
                "sample_count": sp.sample_count,
                "segment_count": sp.segment_count,
            },
        }

    @app.post("/api/speakers/{speaker_id}/rename")
    async def api_speakers_rename(speaker_id: int, request: Request):
        err = _ensure_v7_db()
        if err is not None:
            return err
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "JSON no válido") from None
        if not isinstance(body, dict) or not isinstance(body.get("name"), str):
            raise HTTPException(400, "Falta el nuevo nombre")
        try:
            ok = spk_db.rename_speaker(paths.db, speaker_id, body["name"])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        if not ok:
            raise HTTPException(404, "Perfil de voz no encontrado")
        return {"ok": True}

    @app.post("/api/speakers/{speaker_id}/merge")
    async def api_speakers_merge(speaker_id: int, request: Request):
        err = _ensure_v7_db()
        if err is not None:
            return err
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "JSON no válido") from None
        if not isinstance(body, dict) or body.get("target_id") is None:
            raise HTTPException(400, "Falta target_id")
        try:
            target_id = int(body["target_id"])
        except (TypeError, ValueError):
            raise HTTPException(400, "target_id no válido") from None
        try:
            moved = spk_db.merge_speakers(paths.db, speaker_id, target_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from None
        return {"ok": True, "moved": moved}

    @app.post("/api/speakers/{speaker_id}/delete")
    def api_speakers_delete(speaker_id: int):
        err = _ensure_v7_db()
        if err is not None:
            return err
        if not spk_db.delete_speaker(paths.db, speaker_id):
            raise HTTPException(404, "Perfil de voz no encontrado")
        return {"ok": True}

    @app.get("/api/status")
    def api_status():
        last = None
        state = None
        meeting = False
        ocr = {}
        if paths.db.exists():
            r = Reader(paths.db)
            try:
                last = r.last_activity_ts()
                current = r.open_sessions()
                state = current[-1].state if current else None
                ocr = r.ocr_counts()
                open_fn = getattr(r, "open_meetings", None)
                try:
                    meeting = bool(open_fn()) if callable(open_fn) else False
                except sqlite3.Error:  # older DB without the meetings table
                    meeting = False
            finally:
                r.close()
        active = last is not None and now_ms() - last < 60_000
        return {
            "daemon_active": active,
            "state": state,
            "meeting_active": active and meeting,
            "last_activity": iso(last) if last else None,
            "ocr": ocr,
            "audio_pending": Spool(paths.audio_spool).pending_count()
            if paths.audio_spool.exists()
            else 0,
        }

    return app


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


HOST = launcher.HOST


def _listen(port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # nobody else may bind our address
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((HOST, port))
        sock.listen(128)
    except OSError:
        sock.close()
        raise
    sock.set_inheritable(True)
    return sock


def bind_socket(port: int) -> socket.socket:
    """Listen on 127.0.0.1:<port>, or on a free port if it is taken (port 0 = free port)."""
    if port:
        try:
            return _listen(port)
        except OSError as exc:
            log.warning("ui port %d unavailable (%s), using a free port", port, describe_error(exc))
    return _listen(0)


def run_ui(settings: Settings, config_path: Path, open_browser: bool = True) -> int:
    import uvicorn

    from memorylog.logging_setup import install_excepthooks, setup_logging

    paths = settings.paths
    setup_logging(paths.logs, "ui.log")
    install_excepthooks()
    existing = launcher.live_state(paths.root)
    if existing is not None:
        if open_browser:
            webbrowser.open(launcher.url(existing))
        return 0
    try:
        token = launcher.load_or_create_secret(paths.root)
        sock = bind_socket(settings.ui.port)
    except OSError as exc:
        log.error("ui could not start: %s", describe_error(exc))
        launcher.clear_starting(paths.root)
        return 1
    csrf = launcher.csrf_for(token)
    port = sock.getsockname()[1]
    host_name = settings.ui.host_name
    idle = security.IdleTracker()
    app = create_app(
        settings, config_path, token, csrf, launcher.allowed_hosts(port, host_name), idle
    )
    server = uvicorn.Server(
        uvicorn.Config(app, host=HOST, port=port, log_config=None, access_log=False, lifespan="off")
    )

    def watchdog() -> None:
        while not server.should_exit:
            time.sleep(5)
            ui_cfg = app.state.settings.ui
            if ui_cfg.always_on:
                idle.touch()
                continue
            if idle.idle_seconds() > ui_cfg.idle_exit_min * 60:
                log.info("ui idle, exiting")
                server.should_exit = True

    threading.Thread(target=watchdog, name="ui-idle", daemon=True).start()
    state = launcher.write_state(paths.root, port, token, host_name)
    log.info("ui listening on %s:%d (always_on=%s)", HOST, port, settings.ui.always_on)
    if open_browser:

        def _open_when_ready() -> None:
            if launcher.wait_until_listening(HOST, port, stop_check=lambda: server.should_exit):
                webbrowser.open(launcher.url(state))

        threading.Thread(target=_open_when_ready, name="ui-browser", daemon=True).start()
    try:
        server.run(sockets=[sock])
    except Exception as exc:
        log.error("ui server failed: %s", describe_error(exc))
        return 1
    finally:
        sock.close()
        launcher.clear_state(paths.root)
    return 0
