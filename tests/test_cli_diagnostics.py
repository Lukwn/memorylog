from conftest import MIN, T0

from memorylog.cli import main
from memorylog.db.store import Store
from memorylog.models import Activity


def _write_cfg(tmp_path, extra: str = ""):
    data_dir = tmp_path / "data"
    cfg_path = tmp_path / "config.toml"
    data_str = str(data_dir).replace("\\", "/")
    cfg_path.write_text(
        f'[storage]\ndata_dir = "{data_str}"\n'
        "[audio]\nenabled = false\n"
        "[ocr]\nenabled = false\n"
        f"{extra}",
        encoding="utf-8",
    )
    return cfg_path, data_dir


def test_cli_purge_db_stats_vacuum_and_doctor(tmp_path, capsys):
    cfg_path, data_dir = _write_cfg(tmp_path)
    store = Store(data_dir / "memorylog.db")
    s1 = store.open_session(T0, Activity("active", "chrome.exe", None, "Banca privada"))
    store.close_session(s1, T0 + 5 * MIN)
    s2 = store.open_session(T0 + 10 * MIN, Activity("active", "code.exe", None, "proyecto"))
    store.close_session(s2, T0 + 20 * MIN)
    store.close()

    # Dry-run purge
    assert main(["--config", str(cfg_path), "purge", "--process", "chrome.exe"]) == 0
    out = capsys.readouterr().out
    assert "Se borrarían:" in out and "sesiones de ventana: 1" in out and "--apply" in out

    # Unfiltered purge rejected
    assert main(["--config", str(cfg_path), "purge"]) == 2
    assert "Filtro no válido" in capsys.readouterr().out

    # Apply purge
    assert (
        main(["--config", str(cfg_path), "purge", "--process", "chrome.exe", "--apply", "--yes"])
        == 0
    )
    out = capsys.readouterr().out
    assert "Borrados:" in out and "sesiones de ventana: 1" in out

    # db stats
    assert main(["--config", str(cfg_path), "db", "stats"]) == 0
    stats_out = capsys.readouterr().out
    assert (
        "esquema v9" in stats_out
        and "window_sessions: 1" in stats_out
        and "speakers: 0" in stats_out
        and "semantic_embeddings: 0" in stats_out
    )

    # db vacuum
    assert main(["--config", str(cfg_path), "db", "vacuum"]) == 0
    assert "Compactación completada" in capsys.readouterr().out

    # doctor (must NEVER print titles/OCR/transcripts)
    assert main(["--config", str(cfg_path), "doctor"]) == 0
    doc_out = capsys.readouterr().out
    assert "[OK] Configuración" in doc_out
    assert "[OK] Base de datos: v9" in doc_out
    assert "proyecto" not in doc_out


def test_cli_doctor_reports_invalid_config(tmp_path, capsys):
    cfg_path = tmp_path / "bad.toml"
    cfg_path.write_text('[hotkey]\npause = "not-valid"\n', encoding="utf-8")
    assert main(["--config", str(cfg_path), "doctor"]) == 1
    out = capsys.readouterr().out
    assert "[ERROR] Configuración" in out


def test_cli_mcp_config_prints_all_clients(capsys):
    assert main(["mcp-config"]) == 0
    out = capsys.readouterr().out
    assert "--cursor claude" in out
    assert "claude-desktop" in out
    assert "antigravity" in out
    assert "-m" in out and "memorylog" in out
