"""Daemon health snapshot shared with the MCP server, `doctor` and the web UI.

The daemon writes `<data>/status.json` every few seconds (atomically). Readers
treat a missing or stale file as "daemon not running". Only states and counters
are stored: never titles, OCR text or transcripts.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

STATUS_FILE = "status.json"
STALE_AFTER_S = 60.0


def status_path(data_root: Path) -> Path:
    return data_root / STATUS_FILE


def write_status(data_root: Path, snapshot: dict) -> None:
    path = status_path(data_root)
    data = dict(snapshot, updated_at=time.time(), pid=os.getpid())
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_status(data_root: Path) -> dict | None:
    """The last snapshot plus `age_s` and `stale`, or None if there is none."""
    try:
        data = json.loads(status_path(data_root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    updated = data.get("updated_at")
    age = max(0.0, time.time() - float(updated)) if isinstance(updated, (int, float)) else None
    data["age_s"] = age
    data["stale"] = age is None or age > STALE_AFTER_S or bool(data.get("stopped"))
    return data


def mark_stopped(data_root: Path) -> None:
    current = read_status(data_root) or {}
    current.pop("age_s", None)
    current.pop("stale", None)
    current["stopped"] = True
    try:
        write_status(data_root, current)
    except OSError:
        pass


def describe_status(data: dict | None) -> list[str]:
    """Spanish summary lines for get_status / doctor."""
    if data is None:
        return ["Daemon: sin señal (no hay status.json; ¿está arrancado?)"]
    age = data.get("age_s")
    age_txt = f"hace {int(age)} s" if isinstance(age, (int, float)) else "hora desconocida"
    if data.get("stopped"):
        return [f"Daemon: detenido ({age_txt})"]
    if data.get("stale"):
        return [f"Daemon: sin señal reciente (último latido {age_txt})"]
    state = "en pausa" if data.get("paused") else "capturando"
    lines = [f"Daemon: {state} (pid {data.get('pid')}, latido {age_txt})"]
    ocr = data.get("ocr") or {}
    if ocr.get("enabled") and ocr.get("broken"):
        lines.append("OCR: detenido (motor no disponible; revisa `memorylog ocr status`)")
    audio = data.get("audio") or {}
    if audio:
        parts = [f"estado {audio.get('status', '?')}"]
        if not audio.get("capture_alive", True):
            parts.append("captura detenida")
        last_chunk = audio.get("last_chunk_at")
        if isinstance(last_chunk, (int, float)):
            parts.append(f"último trozo hace {int(max(0, time.time() - last_chunk))} s")
        if audio.get("worker_failures"):
            parts.append(
                f"transcriptor: {audio['worker_failures']} fallos seguidos"
                f" (último código {audio.get('last_exit_code')})"
            )
        if audio.get("dropped_chunks"):
            parts.append(f"{audio['dropped_chunks']} trozos descartados por max_spool_mb")
        if audio.get("capture_restarts"):
            parts.append(f"captura reiniciada {audio['capture_restarts']} veces")
        lines.append("Audio (daemon): " + ", ".join(parts))
    return lines
