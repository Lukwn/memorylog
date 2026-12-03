"""Command line entry point. User-facing messages are in Spanish."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tomllib
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from memorylog.config import load_settings, summarise_config_error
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

    spk = sub.add_parser("speakers", help="perfiles de voz e identificación de personas")
    spk_sub = spk.add_subparsers(dest="speakers_command", required=True)
    spk_dl = spk_sub.add_parser("download-model", help="descarga el modelo ONNX de voces")
    spk_dl.add_argument("--model", default=None, help="por defecto, el de config.toml")
    spk_dl.add_argument("--yes", action="store_true", help="no pedir confirmación")
    spk_sub.add_parser("status", help="estado del modelo de voz y perfiles")
    spk_sub.add_parser("list", help="lista los perfiles de voz registrados")
    spk_enroll = spk_sub.add_parser("enroll", help="registra una voz desde ficheros WAV")
    spk_enroll.add_argument("name", help="nombre de la persona")
    spk_enroll.add_argument("files", nargs="+", type=Path, help="ficheros WAV PCM de 16 bits")
    spk_rename = spk_sub.add_parser("rename", help="cambia el nombre de un perfil")
    spk_rename.add_argument("old_name", help="nombre actual")
    spk_rename.add_argument("new_name", help="nombre nuevo")
    spk_merge = spk_sub.add_parser("merge", help="fusiona un perfil en otro")
    spk_merge.add_argument("source_name", help="perfil origen (se eliminará)")
    spk_merge.add_argument("target_name", help="perfil destino")
    spk_merge.add_argument("--yes", action="store_true", help="no pedir confirmación")
    spk_del = spk_sub.add_parser("delete", help="elimina un perfil de voz")
    spk_del.add_argument("name", help="nombre del perfil")
    spk_del.add_argument("--yes", action="store_true", help="no pedir confirmación")
    spk_reid = spk_sub.add_parser("reidentify", help="re-identifica segmentos guardados")
    spk_reid.add_argument(
        "--from", dest="from_ts", default=None, help="inicio ISO 8601 o YYYY-MM-DD"
    )
    spk_reid.add_argument("--to", dest="to_ts", default=None, help="fin ISO 8601 o YYYY-MM-DD")
    spk_reid.add_argument(
        "--all",
        action="store_true",
        help="reevaluar también segmentos ya asignados automáticamente",
    )
    spk_sub.add_parser(
        "check", help="diagnostica similitud entre perfiles registrados para detectar solapamientos"
    )

    sem = sub.add_parser("search", help="búsqueda semántica local (ONNX) e indexación")
    sem_sub = sem.add_subparsers(dest="search_command", required=True)
    sem_dl = sem_sub.add_parser("download-model", help="descarga el modelo ONNX semántico")
    sem_dl.add_argument(
        "--model", default=None, help="nombre del modelo (multilingual-e5-small...)"
    )
    sem_dl.add_argument("--yes", action="store_true", help="no pedir confirmación")
    sem_idx = sem_sub.add_parser("index", help="indexa segmentos de audio y notas de reuniones")
    sem_idx.add_argument(
        "--limit", type=int, default=None, help="máximo de elementos por ejecución"
    )
    sem_sub.add_parser("status", help="estado del modelo semántico e índice vectorial")
    sem_q = sem_sub.add_parser("query", help="busca en la actividad (exacta, semántica o híbrida)")
    sem_q.add_argument("query_text", help="texto o concepto a buscar")
    sem_q.add_argument(
        "--mode",
        choices=["keyword", "semantic", "hybrid"],
        default="hybrid",
        help="modo de búsqueda",
    )
    sem_q.add_argument("--speaker", default=None, help="filtrar por persona")
    sem_q.add_argument("--limit", type=int, default=20, help="máximo de resultados")

    ui = sub.add_parser("ui", help="interfaz web local (127.0.0.1)")
    ui.add_argument("--no-browser", action="store_true", help="no abrir el navegador")
    ui_hosts = sub.add_parser(
        "ui-hosts",
        help="asocia [ui] host_name a 127.0.0.1 en el archivo hosts (innecesario con *.localhost)",
    )
    ui_hosts.add_argument("action", choices=["status", "install", "remove"])
    ui_hosts.add_argument("--no-elevate", action="store_true", help=argparse.SUPPRESS)
    ocr = sub.add_parser("ocr", help="estado del OCR de las capturas")
    ocr.add_argument("action", choices=["status"])
    purge = sub.add_parser(
        "purge", help="borra datos grabados por rango, proceso o patrón (simulación por defecto)"
    )
    purge.add_argument("--from", dest="from_ts", default=None, help="inicio ISO 8601 o YYYY-MM-DD")
    purge.add_argument("--to", dest="to_ts", default=None, help="fin ISO 8601 o YYYY-MM-DD")
    purge.add_argument("--process", default=None, help="nombre del ejecutable (ej. chrome.exe)")
    purge.add_argument("--pattern", default=None, help="expresión regular sobre títulos/OCR/audio")
    purge.add_argument(
        "--apply", action="store_true", help="ejecutar el borrado definitivo (sin esto solo simula)"
    )
    purge.add_argument("--yes", action="store_true", help="con --apply, no pedir confirmación")
    db = sub.add_parser("db", help="estadísticas y mantenimiento de la base de datos")
    db_sub = db.add_subparsers(dest="db_command", required=True)
    db_sub.add_parser("stats", help="tamaño, filas por tabla y uso de disco")
    db_sub.add_parser("vacuum", help="compacta la base de datos (VACUUM + optimize)")
    sub.add_parser("doctor", help="diagnóstico de configuración, BD, OCR, audio y disco")
    sub.add_parser(
        "mcp-config",
        help="muestra fragmentos MCP para Claude Code, Claude Desktop y Antigravity",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config_path = args.config or default_config_path()

    if args.command == "config-path":
        print(config_path)
        return 0

    if args.command == "mcp-config":
        return _mcp_config_command()

    if args.command == "doctor":
        return _doctor_command(config_path)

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

    try:
        settings = load_settings(config_path)
    except (ValidationError, tomllib.TOMLDecodeError) as exc:
        msg = f"config.toml no válido ({summarise_config_error(exc)}): {config_path}"
        print(msg, file=sys.stderr)
        if args.command == "daemon":
            # Autostart runs under pythonw: without a window nobody would see the error.
            _show_message_box(msg)
        return 2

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

    if args.command == "speakers":
        return _speakers_command(args, settings)

    if args.command == "search":
        return _search_command(args, settings)

    if args.command == "ui":
        from memorylog.ui.server import run_ui

        return run_ui(settings, config_path, open_browser=not args.no_browser)

    if args.command == "ui-hosts":
        return _ui_hosts_command(args, settings, config_path)

    if args.command == "ocr":
        return _ocr_status(settings)

    if args.command == "purge":
        return _purge_command(args, settings)

    if args.command == "db":
        return _db_command(args, settings)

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
            "Las descargas de modelos son las únicas conexiones de red de memorylog."
        )
        if not args.yes and not _confirm():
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
    from memorylog.audio.speakers import (
        OnnxSpeakerEmbedder,
        is_speaker_model_present,
        speaker_model_path,
    )
    from memorylog.audio.spool import Spool
    from memorylog.audio.worker import (
        WORKER_EXIT_MODEL_LOAD,
        WORKER_EXIT_NO_MODEL,
        ModelLoadError,
        run_worker,
        set_low_priority,
        whisper_transcriber,
    )
    from memorylog.logging_setup import describe_error, install_excepthooks, setup_logging

    models.force_offline()
    setup_logging(settings.paths.logs, "audio-worker.log")
    install_excepthooks()
    # Third-party loggers could include transcribed text at DEBUG level.
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    set_low_priority()
    cfg = settings.audio
    spk_cfg = settings.speakers
    if not models.is_present(settings.paths.models, cfg.model):
        logging.getLogger(__name__).error("audio worker: model files missing")
        return WORKER_EXIT_NO_MODEL

    def factory():
        embedder = None
        if spk_cfg.enabled and is_speaker_model_present(settings.paths.models, spk_cfg.model):
            try:
                embedder = OnnxSpeakerEmbedder(
                    speaker_model_path(settings.paths.models, spk_cfg.model),
                    cpu_threads=models.effective_cpu_threads(cfg),
                )
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "speaker embedder disabled: %s", describe_error(exc)
                )
        return whisper_transcriber(
            models.load(settings.paths.models, cfg),
            cfg,
            embedder=embedder,
            min_speaker_segment_s=spk_cfg.min_segment_s,
        )

    try:
        run_worker(Spool(settings.paths.audio_spool), factory, cfg.worker_idle_exit_s)
    except ModelLoadError:
        return WORKER_EXIT_MODEL_LOAD
    except Exception as exc:
        # stderr goes to DEVNULL: leave the cause in audio-worker.log.
        logging.getLogger(__name__).critical("audio worker crashed: %s", describe_error(exc))
        return 1
    return 0


def _speakers_command(args, settings) -> int:
    from memorylog.audio import speakers as spk_audio
    from memorylog.audio.worker import _VAD_PARAMS, _collect_speech, _silero_vad
    from memorylog.db import speakers as spk_db
    from memorylog.db.queries import Reader
    from memorylog.db.store import Store
    from memorylog.timeutil import parse_time

    spk_cfg = settings.speakers
    models_root = settings.paths.models
    db_path = settings.paths.db
    cmd = args.speakers_command

    if cmd == "download-model":
        name = args.model or spk_cfg.model
        if name not in spk_audio.SPEAKER_MODELS:
            opts = ", ".join(spk_audio.SPEAKER_MODELS)
            _print(f"Modelo de voz desconocido: '{name}'. Opciones: {opts}")
            return 2
        spec = spk_audio.SPEAKER_MODELS[name]
        dest = spk_audio.speaker_model_path(models_root, name)
        _print(
            f"Se va a descargar el modelo de voz '{name}' (~{spec['approx_mb']} MB)"
            f" desde Hugging Face ({spec['repo']}) a {dest}.\n"
            "Es una descarga explícita sin telemetría."
        )
        if not args.yes and not _confirm():
            print("Cancelado.")
            return 1
        spk_audio.download_speaker_model(models_root, name)
        ok = spk_audio.is_speaker_model_present(models_root, name)
        _print("Modelo de voz descargado." if ok else "La descarga no está completa.")
        return 0 if ok else 1

    if cmd == "status":
        present = spk_audio.is_speaker_model_present(models_root, spk_cfg.model)
        lines = [
            f"Voces: {'activado' if spk_cfg.enabled else 'desactivado'}"
            f" · umbral {spk_cfg.threshold:.2f} · mínimo {spk_cfg.min_segment_s:.1f} s",
            f"Modelo '{spk_cfg.model}': {'presente' if present else 'NO descargado'}"
            f" en {spk_audio.speaker_model_path(models_root, spk_cfg.model)}",
        ]
        if db_path.exists():
            r = Reader(db_path)
            try:
                stats = r.speaker_stats()
            finally:
                r.close()
            lines.append(
                f"Perfiles registrados: {stats['speakers']}"
                f" · segmentos con vector: {stats['with_embedding']}"
                f" · identificados: {stats['identified']}"
            )
        else:
            lines.append("Base de datos: aún no creada.")
        _print("\n".join(lines))
        return 0

    if cmd == "list":
        if not db_path.exists():
            _print("Aún no existe la base de datos.")
            return 0
        r = Reader(db_path)
        try:
            items = r.speakers_list()
        finally:
            r.close()
        if not items:
            _print("No hay perfiles de voz registrados.")
            return 0
        lines = [f"{len(items)} perfiles de voz:"]
        for s in items:
            lines.append(
                f"  #{s.id} {s.name} · {s.sample_count} muestras · {s.segment_count} segmentos"
            )
        _print("\n".join(lines))
        return 0

    if cmd == "enroll":
        if not spk_audio.is_speaker_model_present(models_root, spk_cfg.model):
            _print(
                f"Falta el modelo de voz '{spk_cfg.model}':"
                f" ejecuta `memorylog speakers download-model --model {spk_cfg.model}`."
            )
            return 1
        # Ensure DB exists and is migrated to v7 before enrolling.
        Store(db_path).close()
        embedder = spk_audio.OnnxSpeakerEmbedder(
            spk_audio.speaker_model_path(models_root, spk_cfg.model),
            cpu_threads=settings.audio.cpu_threads,
        )
        added = 0
        row = None
        for wav_path in args.files:
            try:
                samples = spk_audio.read_wav_file_16k(wav_path)
            except (OSError, ValueError) as exc:
                _print(f"Error leyendo {wav_path}: {exc}")
                return 2
            speech = _silero_vad(samples, _VAD_PARAMS["system"])
            clean = _collect_speech(samples, speech) if speech else samples
            vec = embedder.embed(clean)
            if vec is None:
                _print(
                    f"No se pudo extraer vector de voz útil de {wav_path} (muy corto o silencio)."
                )
                return 2
            dur_ms = int(round(clean.size * 1000 / 16000))
            try:
                row = spk_db.enroll_embedding(
                    db_path, args.name, vec, duration_ms=dur_ms, model=spk_cfg.model
                )
            except ValueError as exc:
                _print(str(exc))
                return 2
            added += 1
        assert row is not None
        _print(
            f"Registradas {added} muestra(s) para '{row.name}'"
            f" (#{row.id}, total {row.sample_count} muestras)."
        )
        return 0

    if not db_path.exists():
        _print("Aún no existe la base de datos.")
        return 0

    if cmd == "rename":
        target = spk_db.get_speaker_by_name(db_path, args.old_name)
        if target is None:
            _print(f"No existe el perfil '{args.old_name}'.")
            return 1
        try:
            spk_db.rename_speaker(db_path, target.id, args.new_name)
        except ValueError as exc:
            _print(str(exc))
            return 2
        _print(f"Perfil renombrado a '{args.new_name.strip()}'.")
        return 0

    if cmd == "merge":
        src = spk_db.get_speaker_by_name(db_path, args.source_name)
        dst = spk_db.get_speaker_by_name(db_path, args.target_name)
        if src is None or dst is None:
            _print("No se encontró alguno de los perfiles indicados.")
            return 1
        _print(f"Se fusionará '{src.name}' en '{dst.name}' y se eliminará '{src.name}'.")
        if not args.yes and not _confirm():
            print("Cancelado.")
            return 1
        try:
            moved = spk_db.merge_speakers(db_path, src.id, dst.id)
        except (ValueError, LookupError) as exc:
            _print(str(exc))
            return 2
        _print(f"Perfil '{src.name}' fusionado en '{dst.name}' ({moved} segmentos movidos).")
        return 0

    if cmd == "delete":
        target = spk_db.get_speaker_by_name(db_path, args.name)
        if target is None:
            _print(f"No existe el perfil '{args.name}'.")
            return 1
        _print(f"Se eliminará el perfil '{target.name}' (sus segmentos quedarán sin asignar).")
        if not args.yes and not _confirm():
            print("Cancelado.")
            return 1
        spk_db.delete_speaker(db_path, target.id)
        _print(f"Perfil '{target.name}' eliminado.")
        return 0

    if cmd == "reidentify":
        try:
            start_ms = parse_time(args.from_ts) if args.from_ts else None
            end_ms = parse_time(args.to_ts, is_end=True) if args.to_ts else None
        except ValueError:
            _print("Fecha no válida: usa ISO 8601 o YYYY-MM-DD.")
            return 2
        updated = spk_db.reidentify_segments(
            db_path,
            start_ts=start_ms,
            end_ts=end_ms,
            threshold=spk_cfg.threshold,
            only_unassigned=not args.all,
        )
        _print(f"Re-identificación completada: {updated} segmento(s) actualizado(s).")
        return 0

    if cmd == "check":
        warn_thr = max(0.35, spk_cfg.threshold - 0.05)
        pairs = spk_db.speaker_similarity_pairs(
            db_path, min_similarity=0.0, warn_threshold=warn_thr
        )
        if not pairs:
            _print("Se necesitan al menos 2 perfiles con muestras para comparar similitud.")
            return 0
        lines = [
            f"Comparativa entre perfiles (umbral: {spk_cfg.threshold:.2f}"
            f" · aviso desde {warn_thr:.2f}):"
        ]
        warned = False
        for p in pairs:
            mark = " [AVISO: posible duplicado]" if p["warning"] else ""
            if p["warning"]:
                warned = True
            lines.append(f"  {p['name_a']} ↔ {p['name_b']}: {p['similarity']:.3f}{mark}")
        if warned:
            lines.append(
                "Sugerencia: fusiona los pares marcados con "
                "`memorylog speakers merge <origen> <destino>`."
            )
        _print("\n".join(lines))
        return 0

    return 1


def _search_command(args, settings) -> int:
    from memorylog import search_semantic
    from memorylog.db.store import Store
    from memorylog.mcp_server import Tools

    cmd = args.search_command
    sem_cfg = settings.semantic
    models_root = settings.paths.models
    db_path = settings.paths.db

    if cmd == "download-model":
        model_name = args.model or sem_cfg.model
        spec = search_semantic.SEMANTIC_MODELS.get(model_name)
        if spec is None:
            supported = ", ".join(search_semantic.SEMANTIC_MODELS)
            _print(f"Modelo desconocido '{model_name}'. Disponibles: {supported}.")
            return 2
        _print(
            f"Se va a descargar el modelo semántico '{model_name}' (~{spec['size_mb']} MB)"
            f" desde Hugging Face a {models_root}.\n"
            "Las descargas de modelos son las únicas conexiones de red de memorylog."
        )
        if not args.yes and not _confirm():
            print("Cancelado.")
            return 1
        dest = search_semantic.download_semantic_model(models_root, model_name)
        _print(f"Modelo listo en {dest}")
        return 0

    if cmd == "status":
        present = search_semantic.is_semantic_model_present(models_root, sem_cfg.model)
        st = search_semantic.semantic_stats(db_path, sem_cfg.model)
        lines = [
            f"Búsqueda semántica: {'activada' if sem_cfg.enabled else 'desactivada'}"
            f" · modelo: {sem_cfg.model}"
            f" ({'descargado' if present else 'no descargado'})"
            f" · umbral: {sem_cfg.min_score}",
            f"Índice vectorial: {st['indexed_audio']}/{st['total_audio']} audios · "
            f"{st['indexed_meetings']}/{st['total_meetings']} reuniones",
        ]
        _print("\n".join(lines))
        return 0

    if cmd == "index":
        if not search_semantic.is_semantic_model_present(models_root, sem_cfg.model):
            _print(
                f"Falta el modelo semántico '{sem_cfg.model}': "
                f"ejecuta `memorylog search download-model --model {sem_cfg.model}`."
            )
            return 1
        Store(db_path).close()  # ensure DB exists and is migrated to v8
        embedder = search_semantic.OnnxTextEmbedder(
            search_semantic.semantic_model_dir(models_root, sem_cfg.model),
            sem_cfg.model,
            cpu_threads=settings.audio.cpu_threads,
        )
        counts = search_semantic.index_semantic_db(db_path, embedder, max_items=args.limit)
        _print(
            f"Indexación semántica completada: {counts['audio']} audio(s), "
            f"{counts['meeting']} reunión(es) ({counts['total']} en total)."
        )
        return 0

    if cmd == "query":
        tools = Tools(
            db_path=db_path,
            cfg=settings.timeline,
            excerpt_chars=settings.audio.excerpt_chars,
            speakers_cfg=settings.speakers,
            semantic_cfg=sem_cfg,
            models_dir=models_root,
        )
        _print(
            tools.search(args.query_text, speaker=args.speaker, mode=args.mode, limit=args.limit)
        )
        return 0

    return 1


def _fmt_bytes(n: int) -> str:
    value = float(max(0, n))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{n} B"


def _dir_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def _file_bytes(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def _purge_command(args, settings) -> int:
    import re

    from memorylog.db.store import Store
    from memorylog.export_md import refresh_exports
    from memorylog.timeutil import parse_time

    try:
        start_ms = parse_time(args.from_ts) if args.from_ts else None
        end_ms = parse_time(args.to_ts, is_end=True) if args.to_ts else None
    except ValueError:
        _print("Fecha no válida: usa ISO 8601 o YYYY-MM-DD.")
        return 2
    if not settings.paths.db.exists():
        _print("Aún no existe la base de datos: no hay nada que borrar.")
        return 0

    def _run(dry_run: bool):
        store = Store(settings.paths.db)
        try:
            return store.purge(
                start_ms=start_ms,
                end_ms=end_ms,
                process=args.process,
                pattern=args.pattern,
                dry_run=dry_run,
                data_root=settings.paths.root,
            )
        finally:
            store.close()

    def _render(summary) -> list[str]:
        verb = "Se borrarían" if summary.dry_run else "Borrados"
        return [
            f"{verb}:",
            f"  sesiones de ventana: {summary.sessions}",
            f"  capturas: {summary.screenshots}",
            f"  segmentos de audio: {summary.audio_segments}",
            f"  reuniones: {summary.meetings}",
            f"  entradas de búsqueda (FTS): {summary.fts_rows}",
            f"  ficheros en disco: {summary.files_removed}",
        ]

    try:
        preview = _run(dry_run=True)
    except (ValueError, re.error) as exc:
        _print(f"Filtro no válido: {exc}")
        return 2
    nothing = not (preview.total_rows or preview.fts_rows or preview.files_removed)
    if nothing:
        _print("Sin coincidencias para los filtros indicados.")
        return 0
    lines = _render(preview)
    if not args.apply:
        lines.append("Simulación (sin cambios). Añade --apply para borrar definitivamente.")
        _print("\n".join(lines))
        return 0
    _print("\n".join(lines))
    if not args.yes and not _confirm("¿Borrar definitivamente? No se puede deshacer. [s/N] "):
        print("Cancelado.")
        return 1
    summary = _run(dry_run=False)
    lines = _render(summary)
    rewritten = refresh_exports(
        settings.paths.db, settings.export_dir, summary.days, settings.timeline
    )
    if rewritten:
        lines.append(f"  Markdown regenerados: {rewritten}")
    _print("\n".join(lines))
    return 0


def _db_command(args, settings) -> int:
    import sqlite3

    from memorylog.db.queries import Reader
    from memorylog.db.schema import connect
    from memorylog.timeutil import to_local

    db_path = settings.paths.db
    if not db_path.exists():
        _print("Aún no existe la base de datos.")
        return 0

    if args.db_command == "stats":
        reader = Reader(db_path)
        try:
            stats = reader.db_stats()
        finally:
            reader.close()
        wal_path = db_path.with_name(db_path.name + "-wal")
        shm_path = db_path.with_name(db_path.name + "-shm")
        db_b = _file_bytes(db_path)
        wal_b = _file_bytes(wal_path)
        shm_b = _file_bytes(shm_path)
        dirs = {
            "capturas": _dir_bytes(settings.paths.screenshots),
            "cola de audio": _dir_bytes(settings.paths.audio_spool),
            "audio archivado": _dir_bytes(settings.paths.audio_archive),
            "clips de voces": _dir_bytes(settings.paths.voice_clips),
            "modelos": _dir_bytes(settings.paths.models),
            "exportación diaria": _dir_bytes(settings.paths.daily),
            "logs": _dir_bytes(settings.paths.logs),
        }
        total_b = db_b + wal_b + shm_b + sum(dirs.values())
        span = "sin registros"
        if stats["earliest_ts"] is not None and stats["latest_ts"] is not None:
            e = to_local(stats["earliest_ts"])
            la = to_local(stats["latest_ts"])
            span = f"{e:%Y-%m-%d %H:%M} → {la:%Y-%m-%d %H:%M}"
        lines = [
            f"Base de datos: {db_path} (esquema v{stats['schema_version']})",
            f"  tamaño: {_fmt_bytes(db_b)} · WAL: {_fmt_bytes(wal_b)} · SHM: {_fmt_bytes(shm_b)}",
            f"  rango: {span}",
            "Filas por tabla:",
            f"  window_sessions: {stats['window_sessions']}",
            f"  screenshots: {stats['screenshots']}",
            f"  audio_segments: {stats['audio_segments']}",
            f"  meetings: {stats['meetings']}",
            f"  speakers: {stats['speakers']}",
            f"  semantic_embeddings: {stats['semantic_embeddings']}",
            f"  search_fts: {stats['search_fts']}",
            f"  cursors: {stats['cursors']}",
            "Uso de disco en carpeta de datos:",
            *[f"  {k}: {_fmt_bytes(v)}" for k, v in dirs.items()],
            f"  total estimado: {_fmt_bytes(total_b)}",
        ]
        _print("\n".join(lines))
        return 0

    if args.db_command == "vacuum":
        wal_path = db_path.with_name(db_path.name + "-wal")
        before = _file_bytes(db_path) + _file_bytes(wal_path)
        conn = connect(db_path)
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("VACUUM")
            conn.execute("PRAGMA optimize")
        except sqlite3.OperationalError:
            _print(
                "La base de datos está ocupada (cierra el colector antes de ejecutar `db vacuum`)."
            )
            return 1
        finally:
            conn.close()
        after = _file_bytes(db_path) + _file_bytes(wal_path)
        saved = max(0, before - after)
        _print(
            f"Compactación completada: {_fmt_bytes(before)} → {_fmt_bytes(after)}"
            f" (liberados {_fmt_bytes(saved)})."
        )
        return 0

    return 1


def _recent_log_problems(logs_dir: Path, hours: int = 24) -> dict[str, int]:
    """Count ERROR/CRITICAL lines per log file in the last `hours` (counts only)."""
    from datetime import datetime, timedelta

    cutoff = (datetime.now() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    counts: dict[str, int] = {}
    if not logs_dir.is_dir():
        return counts
    for path in logs_dir.glob("*.log"):
        n = 0
        try:
            with path.open(encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    # LOG_FORMAT: "YYYY-MM-DD HH:MM:SS,mmm LEVEL ..."
                    if line[:19] >= cutoff and (" ERROR " in line or " CRITICAL " in line):
                        n += 1
        except OSError:
            continue
        if n:
            counts[path.name] = n
    return counts


def _doctor_command(config_path: Path) -> int:
    import shutil
    import sqlite3
    import tomllib

    from pydantic import ValidationError

    from memorylog.audio import models
    from memorylog.audio.spool import Spool
    from memorylog.db.queries import Reader
    from memorylog.db.schema import SCHEMA_VERSION
    from memorylog.health import describe_status, read_status
    from memorylog.timeutil import fmt_duration, now_ms

    lines: list[str] = ["Diagnóstico de memorylog:"]
    ok = True

    try:
        settings = load_settings(config_path, create=False)
        exists_note = "presente" if config_path.exists() else "no existe (valores por defecto)"
        lines.append(f"  [OK] Configuración ({config_path}, {exists_note})")
    except (ValidationError, tomllib.TOMLDecodeError, OSError) as exc:
        ok = False
        detail = type(exc).__name__
        if isinstance(exc, ValidationError):
            err = exc.errors()[0]
            where = ".".join(str(p) for p in err.get("loc", ()))
            detail = f"{where}: {err.get('msg', 'valor no válido')}"
        lines.append(f"  [ERROR] Configuración ({config_path}): {detail}")
        _print("\n".join(lines))
        return 1

    db_path = settings.paths.db
    if db_path.exists():
        try:
            reader = Reader(db_path)
            try:
                stats = reader.db_stats()
                chk = reader._conn.execute("PRAGMA quick_check").fetchone()[0]
                last = reader.last_activity_ts()
                ocr_counts = reader.ocr_counts()
            finally:
                reader.close()
            db_size = _file_bytes(db_path) + _file_bytes(db_path.with_name(db_path.name + "-wal"))
            if chk == "ok":
                v_note = f"v{stats['schema_version']}" + (
                    f" (pendiente migrar a v{SCHEMA_VERSION})"
                    if stats["schema_version"] < SCHEMA_VERSION
                    else ""
                )
                lines.append(
                    f"  [OK] Base de datos: {v_note} · {_fmt_bytes(db_size)}"
                    f" · {stats['window_sessions']} sesiones · {stats['audio_segments']} audio"
                    f" · {stats['meetings']} reuniones"
                )
            else:
                ok = False
                lines.append("  [ERROR] Base de datos: fallo de integridad (PRAGMA quick_check)")
            if last is not None:
                age = max(0, now_ms() - last)
                state = "en marcha" if age < 60_000 else f"detenido hace {fmt_duration(age)}"
                lines.append(f"  [INFO] Colector (según la BD): {state}")
        except sqlite3.Error as exc:
            ok = False
            lines.append(f"  [ERROR] Base de datos: {type(exc).__name__}")
            ocr_counts = {}
    else:
        lines.append(f"  [AVISO] Base de datos aún no creada ({db_path})")
        ocr_counts = {}

    health = read_status(settings.paths.root)
    for text in describe_status(health):
        problem = health is None or health.get("stale") or "fallos" in text or "detenid" in text
        lines.append(f"  [{'AVISO' if problem else 'INFO'}] {text}")

    try:
        from memorylog.ocr.engine import available_languages

        langs = available_languages()
    except Exception:
        langs = []
    if settings.ocr.enabled:
        tag = "OK" if langs else "AVISO"
        lang_txt = ", ".join(langs) if langs else "ninguno instalado"
        pend = ocr_counts.get("pending", 0)
        oldest_txt = ""
        if pend and db_path.exists():
            try:
                r = Reader(db_path)
                try:
                    oldest = r.ocr_stats(now_ms())["oldest_pending_ts"]
                finally:
                    r.close()
                if oldest:
                    oldest_txt = f" (la más antigua hace {fmt_duration(max(0, now_ms() - oldest))})"
            except sqlite3.Error:
                pass
        lines.append(
            f"  [{tag}] OCR de Windows: idioma '{settings.ocr.language}'"
            f" · instalados: {lang_txt} · pendientes: {pend}{oldest_txt}"
        )
    else:
        lines.append("  [INFO] OCR de Windows: desactivado en configuración")

    if settings.audio.enabled:
        present = models.is_present(settings.paths.models, settings.audio.model)
        tag = "OK" if present else "AVISO"
        spool_dir = settings.paths.audio_spool
        spool_stats = (
            Spool(spool_dir).stats()
            if spool_dir.is_dir()
            else {"pending_chunks": 0, "pending_seconds": 0, "awaiting_ingest": 0}
        )
        spool_mb = _dir_bytes(spool_dir) / (1024 * 1024)
        oldest = spool_stats.get("oldest_pending_ts")
        oldest_txt = (
            f", el más antiguo de hace {fmt_duration(max(0, now_ms() - oldest))}"
            if spool_stats["pending_chunks"] and oldest
            else ""
        )
        lines.append(
            f"  [{tag}] Audio: modelo '{settings.audio.model}'"
            f" ({'presente' if present else 'NO descargado'})"
            f" · cola: {spool_stats['pending_chunks']} trozos"
            f" ({spool_mb:.1f} / {settings.audio.max_spool_mb} MB{oldest_txt})"
        )
    else:
        lines.append("  [INFO] Audio: desactivado en configuración")

    if settings.speakers.enabled:
        from memorylog.audio import speakers as spk_audio

        spk_present = spk_audio.is_speaker_model_present(
            settings.paths.models, settings.speakers.model
        )
        spk_tag = "OK" if spk_present else "INFO"
        spk_count = 0
        if db_path.exists():
            try:
                r = Reader(db_path)
                try:
                    spk_count = r.speaker_stats()["speakers"]
                finally:
                    r.close()
            except sqlite3.Error:
                pass
        lines.append(
            f"  [{spk_tag}] Voces: modelo '{settings.speakers.model}'"
            f" ({'presente' if spk_present else 'no descargado'})"
            f" · {spk_count} perfiles"
        )
    else:
        lines.append("  [INFO] Voces: desactivado en configuración")

    if settings.semantic.enabled:
        from memorylog import search_semantic

        sem_present = search_semantic.is_semantic_model_present(
            settings.paths.models, settings.semantic.model
        )
        sem_tag = "OK" if sem_present else "INFO"
        st = search_semantic.semantic_stats(db_path, settings.semantic.model)
        lines.append(
            f"  [{sem_tag}] Búsqueda semántica: modelo '{settings.semantic.model}'"
            f" ({'presente' if sem_present else 'no descargado'})"
            f" · {st['indexed_audio']}/{st['total_audio']} audios indexados"
        )
    else:
        lines.append("  [INFO] Búsqueda semántica: desactivado en configuración")

    from memorylog.ui import launcher as ui_launcher

    ui_cfg = settings.ui
    ui_state = ui_launcher.live_state(settings.paths.root)
    mode = "siempre activa" if ui_cfg.always_on else f"bajo demanda ({ui_cfg.idle_exit_min} min)"
    if ui_state is not None:
        lines.append(f"  [OK] Interfaz web: {mode} · {ui_launcher.base_url(ui_state)}")
    else:
        tag = "AVISO" if ui_cfg.always_on else "INFO"
        lines.append(f"  [{tag}] Interfaz web: {mode} · no está en marcha")
    if ui_cfg.host_name and not ui_launcher.resolves_to_loopback(ui_cfg.host_name):
        lines.append(
            f"  [AVISO] {ui_cfg.host_name} no resuelve a 127.0.0.1:"
            " ejecuta «memorylog ui-hosts install»"
        )

    try:
        from memorylog.collector import autostart

        auto_s = "activado" if autostart.is_enabled() else "desactivado"
        menu_s = "creado" if autostart.start_menu_enabled() else "no creado"
        lines.append(f"  [INFO] Integración Windows: arranque {auto_s} · menú Inicio {menu_s}")
    except Exception:
        lines.append("  [INFO] Integración Windows: no disponible")

    logs_dir = settings.paths.logs
    recent = _recent_log_problems(logs_dir)
    if recent:
        detail = ", ".join(f"{name}: {n}" for name, n in sorted(recent.items()))
        lines.append(f"  [AVISO] Logs ({logs_dir}): errores en las últimas 24 h -> {detail}")
    else:
        lines.append(f"  [OK] Logs ({logs_dir}): sin errores en las últimas 24 h")

    target_dir = settings.paths.root if settings.paths.root.exists() else settings.paths.root.parent
    try:
        free_b = shutil.disk_usage(target_dir).free
        data_b = _dir_bytes(settings.paths.root)
        lines.append(
            f"  [OK] Disco ({settings.paths.root}): usados {_fmt_bytes(data_b)}"
            f" · libres {_fmt_bytes(free_b)}"
        )
    except OSError:
        lines.append(f"  [AVISO] Disco: no se pudo consultar espacio en {target_dir}")

    _print("\n".join(lines))
    return 0 if ok else 1


def _ui_hosts_command(args, settings, config_path: Path) -> int:
    from memorylog.ui import hosts, launcher

    name = settings.ui.host_name
    if not name:
        _print("[ui] host_name está vacío: la interfaz solo usa 127.0.0.1.")
        return 1 if args.action != "status" else 0
    path = hosts.hosts_path()
    try:
        text = hosts.read_hosts(path)
    except OSError as exc:
        _print(f"No se pudo leer {path} ({type(exc).__name__}).")
        return 1
    port = settings.ui.port
    address = f"http://{name}/" if port == 80 else f"http://{name}:{port}/"
    if launcher.is_localhost_name(name) and args.action != "status":
        _print(
            f"{name} ya apunta a 127.0.0.1 sin tocar el archivo hosts (los nombres *.localhost "
            f"son siempre locales). Dirección: {address}"
        )
        return 0

    if args.action == "status":
        state = launcher.live_state(settings.paths.root)
        lines = [
            f"Entrada en hosts ({path}): {'sí' if hosts.has_entry(text, name) else 'no'}",
            f"{name} resuelve a 127.0.0.1: {'sí' if launcher.resolves_to_loopback(name) else 'no'}",
            "Interfaz: "
            + (f"en marcha en {launcher.base_url(state)}" if state else "no está en marcha"),
        ]
        if state and int(state["port"]) != port and port:
            lines.append(f"(puerto {port} ocupado al arrancar; usa el puerto {state['port']})")
        _print("\n".join(lines))
        return 0

    if args.action == "install":
        if hosts.has_entry(text, name):
            hosts.flush_dns()
            _print(f"{name} ya apunta a 127.0.0.1. Dirección: {address}")
            return 0
        if others := hosts.conflicting(text, name):
            _print(
                f"El archivo hosts ya asocia {name} a {', '.join(others)}. "
                "Quita esa línea o cambia [ui] host_name."
            )
            return 1
        new_text = hosts.with_entry(text, name)
    else:
        new_text = hosts.without_entry(text, name)
        if new_text == text:
            _print(f"No hay ninguna entrada de memorylog para {name} en el archivo hosts.")
            return 0

    if not hosts.is_admin():
        if args.no_elevate:
            return 1
        _print("Hace falta permiso de administrador: acepta el aviso de Windows (UAC)…")
        code = hosts.run_elevated(
            ["--config", str(config_path), "ui-hosts", args.action, "--no-elevate"]
        )
        if code is None:
            _print("Cancelado: no se ha modificado el archivo hosts.")
            return 1
        if code != 0:
            _print(f"No se pudo modificar el archivo hosts (código {code}).")
            return 1
    else:
        try:
            hosts.write_hosts(new_text, path)
        except OSError as exc:
            _print(f"No se pudo escribir {path} ({type(exc).__name__}).")
            return 1
        hosts.flush_dns()
    if args.action == "install":
        _print(f"Hecho: {name} -> 127.0.0.1. Abre {address} (o el menú «Abrir interfaz»).")
    else:
        _print(f"Hecho: eliminada la entrada de {name} del archivo hosts.")
    return 0


def _mcp_config_command() -> int:
    import json

    py = str(Path(sys.executable).resolve())

    def _entry(cursor_name: str) -> dict:
        return {
            "command": py,
            "args": ["-m", "memorylog", "mcp", "--cursor", cursor_name],
        }

    claude_desktop = json.dumps(
        {"mcpServers": {"memorylog": _entry("claude-desktop")}}, indent=2, ensure_ascii=False
    )
    antigravity = json.dumps(
        {"mcpServers": {"memorylog": _entry("antigravity")}}, indent=2, ensure_ascii=False
    )
    lines = [
        "Configuración MCP recomendada (usa python.exe para no bloquear memorylog.exe",
        "y un --cursor distinto por cliente para no pisar get_pending/mark_processed):",
        "",
        "1. Claude Code (CLI):",
        f'   claude mcp add --scope user memorylog -- "{py}" -m memorylog mcp --cursor claude',
        "",
        "2. Claude Desktop (%APPDATA%\\Claude\\claude_desktop_config.json):",
        claude_desktop,
        "",
        "3. Antigravity (configuración MCP):",
        antigravity,
    ]
    _print("\n".join(lines))
    return 0


def _show_message_box(text: str) -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, "memorylog", 0x30)
    except Exception:
        pass


def _confirm(question: str = "¿Continuar? [s/N] ") -> bool:
    try:
        answer = input(question)
    except (EOFError, OSError):
        return False
    return answer.strip().lower() in ("s", "si", "sí", "y", "yes")


def _print(text: str) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    raise SystemExit(main())
