"""Map a custom UI host name (e.g. memorylog.local) to 127.0.0.1 in the Windows hosts file.

Not needed for the default *.localhost names, which are always loopback.

Editing the hosts file needs administrator rights: when not elevated, the CLI
re-launches itself through a UAC prompt (ShellExecuteEx "runas") and waits.
Only lines tagged with MARKER are ever added or removed.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

MARKER = "# memorylog"
LOOPBACK = "127.0.0.1"


def hosts_path() -> Path:
    root = os.environ.get("SystemRoot", r"C:\Windows")
    return Path(root) / "System32" / "drivers" / "etc" / "hosts"


def _decode(raw: bytes) -> str:
    return raw.decode("utf-8-sig", errors="surrogateescape")


def _encode(text: str) -> bytes:
    return text.encode("utf-8", errors="surrogateescape")


def _names(line: str) -> tuple[str, list[str]]:
    body = line.split("#", 1)[0].split()
    if len(body) < 2:
        return "", []
    return body[0], [n.lower() for n in body[1:]]


def has_entry(text: str, name: str) -> bool:
    """True if a non-comment line maps `name` to a loopback address."""
    name = name.lower()
    for line in text.splitlines():
        addr, names = _names(line)
        if name in names and addr.startswith("127."):
            return True
    return False


def conflicting(text: str, name: str) -> list[str]:
    """Addresses (not loopback) that other lines map `name` to."""
    name = name.lower()
    out = []
    for line in text.splitlines():
        addr, names = _names(line)
        if name in names and not addr.startswith("127."):
            out.append(addr)
    return out


def with_entry(text: str, name: str) -> str:
    if has_entry(text, name):
        return text
    newline = "\r\n" if "\r\n" in text or not text else "\n"
    if text and not text.endswith(("\n", "\r")):
        text += newline
    return f"{text}{LOOPBACK}\t{name}\t{MARKER}{newline}"


def without_entry(text: str, name: str) -> str:
    name = name.lower()
    kept = []
    for line in text.splitlines(keepends=True):
        _, names = _names(line)
        if line.rstrip().endswith(MARKER) and name in names:
            continue
        kept.append(line)
    return "".join(kept)


def read_hosts(path: Path | None = None) -> str:
    return _decode((path or hosts_path()).read_bytes())


def write_hosts(text: str, path: Path | None = None) -> None:
    # Rewrite in place (no temp file + rename) so the file keeps its ACL.
    with open(path or hosts_path(), "r+b") as fh:
        fh.seek(0)
        fh.write(_encode(text))
        fh.truncate()


def flush_dns() -> None:
    try:
        subprocess.run(
            ["ipconfig", "/flushdns"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            creationflags=0x08000000,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError):
        return False


class _ShellExecuteInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("fMask", ctypes.c_ulong),
        ("hwnd", wintypes.HWND),
        ("lpVerb", wintypes.LPCWSTR),
        ("lpFile", wintypes.LPCWSTR),
        ("lpParameters", wintypes.LPCWSTR),
        ("lpDirectory", wintypes.LPCWSTR),
        ("nShow", ctypes.c_int),
        ("hInstApp", wintypes.HINSTANCE),
        ("lpIDList", ctypes.c_void_p),
        ("lpClass", wintypes.LPCWSTR),
        ("hkeyClass", wintypes.HKEY),
        ("dwHotKey", wintypes.DWORD),
        ("hIconOrMonitor", wintypes.HANDLE),
        ("hProcess", wintypes.HANDLE),
    ]


def run_elevated(args: list[str], timeout_s: float = 120.0) -> int | None:
    """Run `python -m memorylog <args>` elevated (UAC). Exit code, or None if declined."""
    see_mask_nocloseprocess = 0x40
    info = _ShellExecuteInfo()
    info.cbSize = ctypes.sizeof(info)
    info.fMask = see_mask_nocloseprocess
    info.lpVerb = "runas"
    info.lpFile = sys.executable
    info.lpParameters = subprocess.list2cmdline(["-m", "memorylog", *args])
    info.nShow = 0  # SW_HIDE
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    if not shell32.ShellExecuteExW(ctypes.byref(info)) or not info.hProcess:
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        kernel32.WaitForSingleObject(info.hProcess, int(timeout_s * 1000))
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code)):
            return None
        return int(code.value)
    finally:
        kernel32.CloseHandle(info.hProcess)
