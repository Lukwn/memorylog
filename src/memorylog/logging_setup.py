"""Logging configuration.

Privacy rule: log records must never contain window titles, OCR text or
transcripts. Log states, counters, durations and exception types only.

Our own loggers follow that rule by construction (`describe_error`). Third-party
libraries (mcp, uvicorn, starlette, faster_whisper...) may log exception messages
or arguments, so `PrivacyFilter` reduces their records to the bare message template
and replaces tracebacks with `describe_error`.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s"
LOG_LEVEL_ENV = "MEMORYLOG_LOG_LEVEL"
_OWN_PREFIX = "memorylog"


def describe_error(exc: BaseException) -> str:
    """Exception summary safe for logs: type and code location, never the message.

    Messages from Win32/PIL/sqlite can embed paths or titles, so they are dropped.
    """
    frames = traceback.extract_tb(exc.__traceback__)
    where = " <- ".join(f"{Path(f.filename).name}:{f.lineno}" for f in reversed(frames[-4:]))
    return f"{type(exc).__name__} at {where}" if where else type(exc).__name__


class PrivacyFilter(logging.Filter):
    """Strip arguments and exception text from third-party log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        own = record.name == _OWN_PREFIX or record.name.startswith(_OWN_PREFIX + ".")
        if own and not record.exc_info:
            return True
        exc = record.exc_info[1] if record.exc_info else None
        if not own:
            # Keep the template ("Tool %r failed: %r"), never the values.
            record.msg = str(record.msg)
            record.args = ()
        if exc is not None:
            record.msg = f"{record.msg} [{describe_error(exc)}]"
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        return True


class SafeRotatingFileHandler(RotatingFileHandler):
    """RotatingFileHandler that tolerates rollover failures.

    Several processes (e.g. one MCP server per client) may append to the same file;
    on Windows renaming a file another process holds open fails with WinError 32.
    Instead of reporting an error on every record, skip the rollover and keep
    appending; the next process that is alone with the file rotates it.
    """

    def doRollover(self) -> None:  # noqa: N802 (stdlib name)
        try:
            super().doRollover()
        except OSError:
            if self.stream is None:
                self.stream = self._open()
            # Do not retry for every record: wait until the file grows another 10%.
            self.maxBytes = int(self.maxBytes * 1.1) if self.maxBytes else 0


def log_level_from_env(default: int = logging.INFO) -> int:
    name = os.environ.get(LOG_LEVEL_ENV, "").strip().upper()
    if not name:
        return default
    level = logging.getLevelName(name)
    return level if isinstance(level, int) else default


def setup_logging(log_dir: Path, filename: str, level: int | None = None) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = SafeRotatingFileHandler(
        log_dir / filename, maxBytes=1_000_000, backupCount=5, encoding="utf-8", delay=True
    )
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    handler.addFilter(PrivacyFilter())
    root = logging.getLogger()
    for old in list(root.handlers):
        root.removeHandler(old)
        try:
            old.close()
        except Exception:
            pass
    root.addHandler(handler)
    root.setLevel(level if level is not None else log_level_from_env())


def install_excepthooks() -> None:
    """Log uncaught exceptions (main and worker threads) without their messages.

    Under pythonw (autostart) stderr goes nowhere, so without this a crash at
    start-up or in a thread would leave no trace at all.
    """
    log = logging.getLogger(f"{_OWN_PREFIX}.crash")

    def _hook(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        if exc is not None and exc.__traceback__ is None:
            exc = exc.with_traceback(tb)
        log.critical("uncaught exception: %s", describe_error(exc) if exc else exc_type.__name__)

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        name = args.thread.name if args.thread is not None else "?"
        exc = args.exc_value
        log.critical(
            "uncaught exception in thread %s: %s",
            name,
            describe_error(exc) if exc is not None else args.exc_type.__name__,
        )

    sys.excepthook = _hook
    threading.excepthook = _thread_hook
