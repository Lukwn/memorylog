"""Start the web UI on demand (from the tray) or reuse the running instance."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import webbrowser
from collections.abc import Callable
from pathlib import Path

STATE_FILE = "ui.json"
_CREATE_NO_WINDOW = 0x08000000


def url(state: dict) -> str:
    return f"http://127.0.0.1:{state['port']}/?t={state['token']}"


def write_state(root: Path, port: int, token: str) -> dict:
    state = {"pid": os.getpid(), "port": port, "token": token}
    path = root / STATE_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    os.replace(tmp, path)
    return state


def clear_state(root: Path) -> None:
    path = root / STATE_FILE
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("pid") == os.getpid():
            path.unlink()
    except (OSError, ValueError):
        pass


def live_state(root: Path) -> dict | None:
    """State of a running UI instance, or None if there is none."""
    try:
        state = json.loads((root / STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    try:
        with socket.create_connection(("127.0.0.1", int(state["port"])), timeout=0.5):
            return state
    except (OSError, KeyError, ValueError):
        return None


def open_ui(settings, config_path: Path, notify: Callable[[str], None] | None = None) -> None:
    state = live_state(settings.paths.root)
    if state is not None:
        webbrowser.open(url(state))
        return
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    subprocess.Popen(
        [
            str(pythonw if pythonw.exists() else exe),
            "-m",
            "memorylog",
            "--config",
            str(config_path),
            "ui",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=_CREATE_NO_WINDOW,
    )
    if notify:
        notify("Abriendo la interfaz en el navegador…")
