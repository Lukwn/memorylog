"""Start the web UI (always-on from the daemon, or on demand) or reuse the running one."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)

STATE_FILE = "ui.json"
STARTING_FILE = "ui.starting"
SECRET_FILE = "ui_secret"
HOST = "127.0.0.1"
_STARTING_TTL_S = 15.0
_CREATE_NO_WINDOW = 0x08000000


def load_or_create_secret(root: Path) -> str:
    """Access token kept across UI restarts, so the browser cookie stays valid.

    It lives in the per-user data directory (same ACL as the database). Delete
    the file to revoke every browser that was given access.
    """
    root.mkdir(parents=True, exist_ok=True)
    path = root / SECRET_FILE
    try:
        value = path.read_text(encoding="ascii").strip()
        if len(value) >= 32:
            return value
    except (OSError, UnicodeDecodeError):
        pass
    value = secrets.token_urlsafe(32)
    fd, tmp_name = tempfile.mkstemp(dir=root, prefix=f"{SECRET_FILE}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="ascii") as fh:
            fh.write(value)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return value


def csrf_for(secret: str) -> str:
    """Stable CSRF token derived from the secret (open tabs survive a UI restart)."""
    return hmac.new(secret.encode(), b"memorylog-ui-csrf", hashlib.sha256).hexdigest()


def allowed_hosts(port: int, host_name: str = "") -> set[str]:
    """Host header values accepted by the UI (browsers omit ':80')."""
    names = [HOST, "localhost"] + ([host_name] if host_name else [])
    hosts = {f"{name}:{port}" for name in names}
    if port == 80:
        hosts.update(names)
    return hosts


def is_localhost_name(name: str) -> bool:
    """*.localhost always means loopback (RFC 6761): browsers and Windows resolve it
    without a hosts file entry, so no administrator rights are needed."""
    return name.lower().rstrip(".").endswith(".localhost")


def resolves_to_loopback(name: str) -> bool:
    """True if `name` resolves (hosts file / DNS) only to 127.x addresses."""
    if not name:
        return False
    if is_localhost_name(name):
        return True
    try:
        infos = socket.getaddrinfo(name, None, socket.AF_INET, socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return False
    addrs = {info[4][0] for info in infos}
    return bool(addrs) and all(a.startswith("127.") for a in addrs)


def base_url(state: dict, *, check_host: bool = True) -> str:
    port = int(state["port"])
    host = state.get("host") or ""
    if not host or (check_host and not resolves_to_loopback(host)):
        host = HOST
    return f"http://{host}/" if port == 80 else f"http://{host}:{port}/"


def url(state: dict) -> str:
    return f"{base_url(state)}?t={state['token']}"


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


def write_state(root: Path, port: int, token: str, host: str = "") -> dict:
    root.mkdir(parents=True, exist_ok=True)
    state = {"pid": os.getpid(), "port": port, "token": token, "host": host}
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
        with socket.create_connection((HOST, port), timeout=0.5):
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


def _spawn(config_path: Path, *, open_browser: bool) -> None:
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    args = [str(pythonw if pythonw.exists() else exe), "-m", "memorylog"]
    args += ["--config", str(config_path), "ui"]
    if not open_browser:
        args.append("--no-browser")
    subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=_CREATE_NO_WINDOW,
    )


def start_background(root: Path, config_path: Path) -> bool:
    """Start the UI without opening a browser. Returns True if a process was spawned."""
    if live_state(root) is not None or not _acquire_starting(root):
        return False
    try:
        _spawn(config_path, open_browser=False)
    except Exception:
        clear_starting(root)
        raise
    return True


def _is_ui_process(proc) -> bool:
    try:
        cmd = [part.lower() for part in proc.cmdline()]
    except Exception:
        return False
    joined = " ".join(cmd)
    return "memorylog" in joined and "ui" in cmd


def stop_running(root: Path, timeout_s: float = 5.0) -> bool:
    """Terminate the running UI process (verified by its command line). True if stopped."""
    try:
        state = json.loads((root / STATE_FILE).read_text(encoding="utf-8"))
        pid = int(state["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if pid <= 0 or pid == os.getpid():
        return False
    try:
        import psutil

        proc = psutil.Process(pid)
        if not _is_ui_process(proc):
            return False
        proc.terminate()
        try:
            proc.wait(timeout_s)
        except psutil.TimeoutExpired:
            proc.kill()
    except Exception:
        return False
    try:
        if json.loads((root / STATE_FILE).read_text(encoding="utf-8")).get("pid") == pid:
            (root / STATE_FILE).unlink()
    except (OSError, ValueError):
        pass
    return True


class UiSupervisor:
    """Keeps the always-on UI running from the daemon (checked every `check_s`)."""

    def __init__(
        self,
        config_path: Path,
        *,
        check_s: float = 30.0,
        retry_s: float = 60.0,
        start: Callable[[Path, Path], bool] = start_background,
        stop: Callable[[Path], bool] = stop_running,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config_path = config_path
        self.check_s = check_s
        self.retry_s = retry_s
        self._start = start
        self._stop = stop
        self._clock = clock
        self._last_check: float | None = None
        self._last_spawn: float | None = None

    def tick(self, settings, *, force: bool = False) -> None:
        if not settings.ui.always_on:
            return
        now = self._clock()
        if not force and self._last_check is not None and now - self._last_check < self.check_s:
            return
        self._last_check = now
        if self._last_spawn is not None and now - self._last_spawn < self.retry_s:
            return
        try:
            if self._start(settings.paths.root, self.config_path):
                self._last_spawn = now
                log.info("ui started (always_on)")
        except Exception as exc:
            from memorylog.logging_setup import describe_error

            self._last_spawn = now
            log.warning("could not start the ui: %s", describe_error(exc))

    def apply(self, old, new) -> None:
        """Restart the UI when its listening address changes or always_on is turned off."""
        o, n = old.ui, new.ui
        if (o.port, o.host_name) != (n.port, n.host_name) or (o.always_on and not n.always_on):
            if self._stop(new.paths.root):
                log.info("ui stopped to apply new settings")
            self._last_spawn = None
        self.tick(new, force=True)

    def shutdown(self, settings) -> None:
        if settings.ui.always_on:
            self._stop(settings.paths.root)


def open_ui(settings, config_path: Path, notify: Callable[[str], None] | None = None) -> None:
    root = settings.paths.root
    state = live_state(root)
    if state is not None:
        webbrowser.open(url(state))
        return
    if not _acquire_starting(root):
        # Another launch is already starting; wait briefly for it to write ui.json.
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            state = live_state(root)
            if state is not None:
                webbrowser.open(url(state))
                return
            time.sleep(0.1)
        return
    try:
        _spawn(config_path, open_browser=True)
    except Exception:
        clear_starting(root)
        raise
    if notify:
        notify("Abriendo la interfaz en el navegador…")
