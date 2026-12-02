"""Start the web UI on demand (from the tray) or reuse the running instance."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path

STATE_FILE = "ui.json"
STARTING_FILE = "ui.starting"
_STARTING_TTL_S = 15.0
_CREATE_NO_WINDOW = 0x08000000


def url(state: dict) -> str:
    return f"http://127.0.0.1:{state['port']}/?t={state['token']}"


def _pid_alive(pid: int) -> bool:
    """Verify the recorded UI process is still running (avoids connecting to a recycled port)."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        import psutil
    except ImportError:
        return True
    try:
        proc = psutil.Process(pid)
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return False
        try:
            cmd = proc.cmdline()
        except (psutil.AccessDenied, psutil.ZombieProcess):
            return True
        if cmd:
            joined = " ".join(cmd).lower()
            if "memorylog" not in joined and "python" not in joined:
                return False
        return True
    except psutil.NoSuchProcess:
        return False
    except (psutil.Error, OSError):
        return False


def clear_starting(root: Path) -> None:
    try:
        (root / STARTING_FILE).unlink(missing_ok=True)
    except OSError:
        pass


def _acquire_starting(root: Path, ttl_s: float = _STARTING_TTL_S) -> bool:
    """Atomic lock file to prevent rapid double-clicks from spawning two UI servers."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / STARTING_FILE
    for _ in range(2):
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age = time.time() - path.stat().st_mtime
            except OSError:
                continue
            if age > ttl_s:
                clear_starting(root)
                continue
            return False
        try:
            os.write(fd, f"{os.getpid()}\n".encode())
        finally:
            os.close(fd)
        return True
    return False


def write_state(root: Path, port: int, token: str) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    state = {"pid": os.getpid(), "port": port, "token": token}
    path = root / STATE_FILE
    fd, tmp_name = tempfile.mkstemp(dir=root, prefix=f"{STATE_FILE}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(state))
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    clear_starting(root)
    return state


def clear_state(root: Path) -> None:
    path = root / STATE_FILE
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("pid") == os.getpid():
            path.unlink()
    except (OSError, ValueError):
        pass
    clear_starting(root)


def live_state(root: Path) -> dict | None:
    """State of a running UI instance, or None if there is none."""
    try:
        state = json.loads((root / STATE_FILE).read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            return None
        pid = int(state["pid"])
        port = int(state["port"])
        token = state["token"]
        if not isinstance(token, str) or not token or not (1 <= port <= 65535):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not _pid_alive(pid):
        return None
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return state
    except OSError:
        return None


def wait_until_listening(
    host: str,
    port: int,
    *,
    stop_check: Callable[[], bool] | None = None,
    timeout_s: float = 10.0,
    poll_s: float = 0.05,
) -> bool:
    """Wait until a local TCP server accepts connections on host:port."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if stop_check is not None and stop_check():
            return False
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return True
        except OSError:
            time.sleep(poll_s)
    return False


def open_ui(settings, config_path: Path, notify: Callable[[str], None] | None = None) -> None:
    root = settings.paths.root
    state = live_state(root)
    if state is not None:
        webbrowser.open(url(state))
        return
    if not _acquire_starting(root):
        # Another launch is already starting; wait briefly for it to write ui.json.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            state = live_state(root)
            if state is not None:
                webbrowser.open(url(state))
                return
            time.sleep(0.1)
        return
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    try:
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
    except Exception:
        clear_starting(root)
        raise
    if notify:
        notify("Abriendo la interfaz en el navegador…")
