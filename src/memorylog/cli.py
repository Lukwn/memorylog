"""Command line entry point. User-facing messages are in Spanish."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date
from pathlib import Path

from memorylog.config import load_settings
from memorylog.paths import default_config_path


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="memorylog", description="Registro local de actividad")
    p.add_argument("--config", type=Path, default=None, help="ruta de config.toml")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("daemon", help="arranca el colector con icono en la bandeja")
    mcp = sub.add_parser("mcp", help="servidor MCP por stdio (lo lanza el cliente de Claude)")
    mcp.add_argument(
        "--cursor",
        default=None,
        help="cursor para get_pending/mark_processed (defecto: MEMORYLOG_CURSOR o 'claude')",
    )
    exp = sub.add_parser("export", help="regenera el Markdown de un día")
    exp.add_argument("--date", type=date.fromisoformat, default=None, help="YYYY-MM-DD (hoy)")
    tl = sub.add_parser("timeline", help="muestra la línea de tiempo en la consola")
    tl.add_argument("start", nargs="?", default=None, help="YYYY-MM-DD o ISO 8601 (hoy)")
    tl.add_argument("end", nargs="?", default=None)
    tl.add_argument("--after", default=None, help="continuar desde esta marca ISO 8601")
    tl.add_argument("--all", action="store_true", help="mostrar todo sin paginar")
    auto = sub.add_parser("autostart", help="arranque automático al iniciar sesión")
    auto.add_argument("action", choices=["on", "off", "status"])
    menu = sub.add_parser("shortcut", help="acceso directo en el menú Inicio (como una app)")
    menu.add_argument("action", choices=["on", "off", "status"])
    sub.add_parser("config-path", help="muestra dónde está config.toml")
    audio = sub.add_parser("audio", help="modelo de transcripción y estado del audio")
    audio_sub = audio.add_subparsers(dest="audio_command", required=True)
    dl = audio_sub.add_parser("download-model", help="descarga el modelo (conexión de red)")
    dl.add_argument("--model", default=None, help="por defecto, el de config.toml")
    dl.add_argument("--yes", action="store_true", help="no pedir confirmación")
    audio_sub.add_parser("status", help="estado del modelo y de la cola de transcripción")
    bench = audio_sub.add_parser("benchmark", help="mide la velocidad de transcripción")
    bench.add_argument("file", type=Path, help="fichero de audio WAV PCM de 16 bits")
    bench.add_argument("--model", default=None, help="por defecto, el de config.toml")
    bench.add_argument("--threads", type=int, default=None, help="hilos de CPU (cpu_threads)")
    bench.add_argument("--device", choices=["cpu", "cuda"], default=None)
    bench.add_argument("--compute-type", default=None)
    bench.add_argument("--beam-size", type=int, default=None)
    bench.add_argument("--show-text", action="store_true")
    sub.add_parser("audio-worker", help=argparse.SUPPRESS)
    ui = sub.add_parser("ui", help="interfaz web local (127.0.0.1)")
    ui.add_argument("--no-browser", action="store_true", help="no abrir el navegador")
    ocr = sub.add_parser("ocr", help="estado del OCR de las capturas")
    ocr.add_argument("action", choices=["status"])
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config_path = args.config or default_config_path()

    if args.command == "config-path":
        print(config_path)
        return 0

    if args.command == "autostart":
        from memorylog.collector import autostart

        if args.action == "on":
            print(f"Arranque automático activado: {autostart.enable()}")
        elif args.action == "off":
            removed = autostart.disable()
            print("Arranque automático desactivado." if removed else "No estaba activado.")
        else:
            print("Activado." if autostart.is_enabled() else "Desactivado.")
        return 0

    if args.command == "shortcut":
        from memorylog.collector import autostart

        if args.action == "on":
            path = autostart.enable_start_menu()
            _print(
                f"Acceso directo creado: {path}\n"
                "Búscalo como «memorylog» en el menú Inicio. Para anclarlo a la barra de tareas:"
                " clic derecho → Anclar a la barra de tareas."
            )
        elif args.action == "off":
            removed = autostart.disable_start_menu()
            print("Acceso directo eliminado." if removed else "No existía.")
        else:
            print("Creado." if autostart.start_menu_enabled() else "No creado.")
        return 0

    settings = load_settings(config_path)

    if args.command == "daemon":
        from memorylog.collector.daemon import run_daemon

        return run_daemon(settings, config_path)

    if args.command == "mcp":
        from memorylog.mcp_server import CURSOR, run_mcp

        cursor = args.cursor or os.environ.get("MEMORYLOG_CURSOR") or CURSOR
        try:
            return run_mcp(settings, cursor=cursor)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2

    if args.command == "export":
        from memorylog.export_md import export_day

        dest = export_day(
            settings.paths.db, settings.export_dir, args.date or date.today(), settings.timeline
        )
        _print(str(dest))
        return 0

    if args.command == "timeline":
        from memorylog.mcp_server import Tools

        tl_cfg = (
            settings.timeline.model_copy(update={"max_output_chars": 10_000_000})
            if args.all
            else settings.timeline
        )
        tools = Tools(
            db_path=settings.paths.db,
            cfg=tl_cfg,
            excerpt_chars=settings.audio.excerpt_chars,
        )
        _print(tools.get_timeline(args.start or date.today().isoformat(), args.end, args.after))
        return 0

    if args.command == "audio":
        return _audio_command(args, settings)

    if args.command == "audio-worker":
        return _audio_worker(settings)

    if args.command == "ui":
        from memorylog.ui.server import run_ui

        return run_ui(settings, config_path, open_browser=not args.no_browser)

    if args.command == "ocr":
        return _ocr_status(settings)

    return 1


def _ocr_status(settings) -> int:
    from memorylog.db.queries import Reader

    labels = {
        "pending": "pendientes",
        "done": "con texto",
        "same": "repetidas (texto no guardado)",
        "missing": "imagen ya borrada",
        "error": "con error",
        "none": "anteriores al OCR",
    }
    try:
        from memorylog.ocr.engine import available_languages

        langs = ", ".join(available_languages()) or "ninguno"
    except Exception:
        langs = "no disponible"
    lines = [
        f"OCR: {'activado' if settings.ocr.enabled else 'desactivado'}"
        f" · idioma: {settings.ocr.language} · instalados en Windows: {langs}"
    ]
    if settings.paths.db.exists():
        r = Reader(settings.paths.db)
        try:
            counts = r.ocr_counts()
        finally:
            r.close()
        for state, label in labels.items():
            if counts.get(state):
                lines.append(f"  {label}: {counts[state]}")
    _print("\n".join(lines))
    return 0


def _audio_command(args, settings) -> int:
    from memorylog.audio import models

    cfg = settings.audio
    root = settings.paths.models
    if args.audio_command == "download-model":
        name = args.model or cfg.model
        size = models.APPROX_MB.get(name)
        dest = models.model_dir(root, name)
        _print(
            f"Se va a descargar el modelo '{name}'"
            + (f" (~{size} MB)" if size else "")
            + f" desde Hugging Face ({models.repo_id(name)}) a {dest}.\n"
            "Es la única conexión de red que hace memorylog."
        )
        if not args.yes and input("¿Continuar? [s/N] ").strip().lower() not in (
            "s",
            "si",
            "sí",
            "y",
        ):
            print("Cancelado.")
            return 1
        models.download(root, name)
        ok = models.is_present(root, name)
        print("Modelo descargado." if ok else "La descarga no está completa.")
        return 0 if ok else 1

    if args.audio_command == "status":
        from memorylog.audio.spool import Spool

        present = models.is_present(root, cfg.model)
        _print(
            f"Audio: {'activado' if cfg.enabled else 'desactivado'}"
            f" (sistema: {'sí' if cfg.capture_system else 'no'},"
            f" micrófono: {'sí' if cfg.capture_mic else 'no'})\n"
            f"Modelo '{cfg.model}': {'presente' if present else 'NO descargado'}"
            f" en {models.model_dir(root, cfg.model)}\n"
            f"Trozos pendientes de transcribir: {Spool(settings.paths.audio_spool).pending_count()}"
        )
        return 0

    if args.audio_command == "benchmark":
        return _benchmark(args, settings)
    return 1


def _benchmark(args, settings) -> int:
    import time

    from memorylog.audio import models

    if args.threads is not None and not (1 <= args.threads <= 64):
        raise SystemExit("--threads debe estar entre 1 y 64.")
    cfg = settings.audio.model_copy(
        update={
            k: v
            for k, v in {
                "model": args.model,
                "cpu_threads": args.threads,
                "device": args.device,
                "compute_type": args.compute_type,
                "beam_size": args.beam_size,
            }.items()
            if v is not None
        }
    )
    if not models.is_present(settings.paths.models, cfg.model):
        _print(
            f"Falta el modelo '{cfg.model}':"
            f" ejecuta `memorylog audio download-model --model {cfg.model}`."
        )
        return 1
    models.force_offline()
    from memorylog.audio.worker import whisper_transcriber

    samples = _read_wav_16k(args.file)
    t0 = time.perf_counter()
    model = models.load(settings.paths.models, cfg)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    result = whisper_transcriber(model, cfg)(samples)
    elapsed = time.perf_counter() - t0
    audio_s = samples.size / 16000
    _print(
        f"Modelo {cfg.model} · {cfg.device}/{cfg.compute_type} · beam {cfg.beam_size}"
        f" · {cfg.cpu_threads} hilos\n"
        f"Carga del modelo: {load_s:.1f} s\n"
        f"Audio: {audio_s:.1f} s · transcripción: {elapsed:.1f} s"
        f" · factor de tiempo real: {elapsed / audio_s:.2f}\n"
        f"Idioma: {result.language} ({result.language_probability}) · "
        f"{len(result.segments)} segmentos"
    )
    if args.show_text:
        _print("\n".join(s.text for s in result.segments))
    return 0


def _read_wav_16k(path: Path):
    """PCM16 WAV -> 16 kHz mono float32 (stdlib + our resampler; no FFmpeg needed)."""
    import wave

    import numpy as np

    from memorylog.audio.resample import Resampler, to_mono

    try:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                raise SystemExit("Solo se admiten ficheros WAV PCM de 16 bits.")
            rate, channels = w.getframerate(), w.getnchannels()
            data = w.readframes(w.getnframes())
    except wave.Error as exc:
        raise SystemExit(
            "El fichero no es un WAV PCM de 16 bits válido (convierte antes mp3/m4a a WAV)."
        ) from exc
    mono = to_mono(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0, channels)
    return Resampler(rate).process(mono)


def _audio_worker(settings) -> int:
    from memorylog.audio import models
    from memorylog.audio.spool import Spool
    from memorylog.audio.worker import run_worker, set_low_priority, whisper_transcriber
    from memorylog.logging_setup import setup_logging

    models.force_offline()
    setup_logging(settings.paths.logs, "audio-worker.log")
    # Third-party loggers could include transcribed text at DEBUG level.
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    set_low_priority()
    cfg = settings.audio
    if not models.is_present(settings.paths.models, cfg.model):
        return 3

    def factory():
        return whisper_transcriber(models.load(settings.paths.models, cfg), cfg)

    run_worker(Spool(settings.paths.audio_spool), factory, cfg.worker_idle_exit_s)
    return 0


def _print(text: str) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    raise SystemExit(main())
