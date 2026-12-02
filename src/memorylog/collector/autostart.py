"""Windows shortcuts: Start menu entry (launch like an app) and optional start at logon."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from memorylog.paths import config_dir

SHORTCUT_NAME = "memorylog.lnk"
DESCRIPTION = "memorylog: registro local de actividad"


def _programs_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / "AppData/Roaming")
    return Path(base) / "Microsoft/Windows/Start Menu/Programs"


def startup_dir() -> Path:
    return _programs_dir() / "Startup"


def shortcut_path() -> Path:
    """Startup-folder shortcut (start at logon)."""
    return startup_dir() / SHORTCUT_NAME


def start_menu_path() -> Path:
    return _programs_dir() / SHORTCUT_NAME


def pythonw_path() -> Path:
    exe = Path(sys.executable)
    candidate = exe.with_name("pythonw.exe")
    return candidate if candidate.exists() else exe


def icon_path() -> Path:
    """The tray icon as a .ico, kept next to config.toml (survives data wipes)."""
    from memorylog.collector.tray import make_icon

    path = config_dir() / "memorylog.ico"
    path.parent.mkdir(parents=True, exist_ok=True)
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    make_icon(False).resize((256, 256)).save(path, format="ICO", sizes=sizes)
    return path


def _create(path: Path) -> Path:
    import win32com.client

    path.parent.mkdir(parents=True, exist_ok=True)
    shell = win32com.client.Dispatch("WScript.Shell")
    link = shell.CreateShortCut(str(path))
    link.TargetPath = str(pythonw_path())
    link.Arguments = "-m memorylog daemon"
    link.WorkingDirectory = str(Path.home())
    link.Description = DESCRIPTION
    link.IconLocation = f"{icon_path()},0"
    link.save()
    return path


def _remove(path: Path) -> bool:
    if path.exists():
        path.unlink()
        return True
    return False


def enable() -> Path:
    return _create(shortcut_path())


def disable() -> bool:
    return _remove(shortcut_path())


def is_enabled() -> bool:
    return shortcut_path().exists()


def enable_start_menu() -> Path:
    return _create(start_menu_path())


def disable_start_menu() -> bool:
    return _remove(start_menu_path())


def start_menu_enabled() -> bool:
    return start_menu_path().exists()
