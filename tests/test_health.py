import logging
import threading

from memorylog import health
from memorylog.logging_setup import PrivacyFilter, SafeRotatingFileHandler, log_level_from_env


def _record(name, msg, args=(), exc=None):
    exc_info = (type(exc), exc, exc.__traceback__) if exc is not None else None
    return logging.LogRecord(name, logging.ERROR, __file__, 1, msg, args, exc_info)


def test_privacy_filter_strips_third_party_values_and_tracebacks():
    try:
        raise ValueError("Banca Secreta - window title")
    except ValueError as exc:
        err = exc
    flt = PrivacyFilter()

    rec = _record("mcp.server", "Tool %r failed: %r", ("search", "Banca Secreta"))
    assert flt.filter(rec)
    assert "Banca" not in rec.getMessage() and rec.getMessage() == "Tool %r failed: %r"

    rec = _record("uvicorn.error", "Exception in ASGI application", exc=err)
    flt.filter(rec)
    assert rec.exc_info is None and "ValueError at" in rec.getMessage()
    assert "Banca" not in logging.Formatter().format(rec)

    # Our own records keep their (already safe) arguments...
    rec = _record("memorylog.audio", "dropped %d chunks", (3,))
    flt.filter(rec)
    assert rec.getMessage() == "dropped 3 chunks"
    # ...but never a traceback with the exception message.
    rec = _record("memorylog.ui", "failed", exc=err)
    flt.filter(rec)
    assert "Banca" not in logging.Formatter().format(rec)


def test_safe_rotating_handler_survives_a_locked_file(tmp_path, monkeypatch):
    handler = SafeRotatingFileHandler(tmp_path / "mcp.log", maxBytes=50, backupCount=1)
    handler.setFormatter(logging.Formatter("%(message)s"))

    def locked(*_a, **_k):
        raise PermissionError(32, "in use by another process")

    monkeypatch.setattr("os.rename", locked)
    monkeypatch.setattr("os.replace", locked, raising=False)
    errors = []
    monkeypatch.setattr(handler, "handleError", lambda record: errors.append(record))
    for i in range(20):
        handler.emit(logging.LogRecord("memorylog", logging.INFO, "", 0, f"line {i:03d}", (), None))
    handler.close()
    assert errors == []
    assert "line 019" in (tmp_path / "mcp.log").read_text(encoding="utf-8")


def test_log_level_from_env(monkeypatch):
    monkeypatch.delenv("MEMORYLOG_LOG_LEVEL", raising=False)
    assert log_level_from_env() == logging.INFO
    monkeypatch.setenv("MEMORYLOG_LOG_LEVEL", "debug")
    assert log_level_from_env() == logging.DEBUG
    monkeypatch.setenv("MEMORYLOG_LOG_LEVEL", "nonsense")
    assert log_level_from_env() == logging.INFO


def test_excepthooks_log_without_message(monkeypatch, caplog):
    import sys

    from memorylog.logging_setup import install_excepthooks

    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    install_excepthooks()
    caplog.set_level(logging.CRITICAL)

    def boom():
        raise RuntimeError("Banca Secreta")

    t = threading.Thread(target=boom, name="sampler")
    t.start()
    t.join()
    assert any("thread sampler" in r.getMessage() for r in caplog.records)
    assert all("Banca" not in r.getMessage() for r in caplog.records)


def test_status_roundtrip_and_description(tmp_path):
    assert health.read_status(tmp_path) is None
    assert "sin señal" in health.describe_status(None)[0]
    health.write_status(
        tmp_path,
        {
            "paused": False,
            "ocr": {"enabled": True, "running": False, "broken": True},
            "audio": {
                "status": "3 pendientes",
                "capture_alive": False,
                "worker_failures": 2,
                "last_exit_code": 4,
                "dropped_chunks": 5,
            },
        },
    )
    data = health.read_status(tmp_path)
    assert data is not None and data["stale"] is False and data["age_s"] < 5
    text = "\n".join(health.describe_status(data))
    assert "capturando" in text and "OCR: detenido" in text
    assert "captura detenida" in text and "2 fallos seguidos" in text and "código 4" in text
    assert "5 trozos descartados" in text
    health.mark_stopped(tmp_path)
    assert "detenido" in health.describe_status(health.read_status(tmp_path))[0]
    assert list(tmp_path.glob("*.tmp")) == []
