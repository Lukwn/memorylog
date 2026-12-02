"""Settings form: describe editable fields and save changes to config.toml.

Writes go through tomlkit so the user's comments and layout are preserved, and
the whole resulting file is validated with `Settings` before it replaces the
original (atomically).
"""

from __future__ import annotations

import os
import tempfile
import threading
import tomllib
import types
import typing
from pathlib import Path
from typing import Any, Literal

import tomlkit
from pydantic import BaseModel, ValidationError
from tomlkit.exceptions import TOMLKitError

from memorylog.config import Settings, load_settings

_SAVE_LOCK = threading.RLock()

SECTIONS: dict[str, str] = {
    "collector": "Colector",
    "screenshots": "Capturas de pantalla",
    "exclusions": "Exclusiones",
    "retention": "Retención",
    "audio": "Audio",
    "ocr": "Texto de pantalla (OCR)",
    "export": "Exportación a Markdown",
    "timeline": "Línea de tiempo (MCP)",
    "hotkey": "Atajo de teclado",
    "ui": "Interfaz",
}

LABELS: dict[str, str] = {
    "collector.sample_interval_s": "Muestreo de la ventana activa (s)",
    "collector.idle_threshold_s": "Inactividad tras (s sin teclado ni ratón)",
    "collector.heartbeat_s": "Guardado de la sesión en curso cada (s)",
    "screenshots.enabled": "Hacer capturas",
    "screenshots.interval_s": "Intervalo entre capturas (s)",
    "screenshots.monitors": "Monitores",
    "screenshots.max_width": "Ancho máximo (px)",
    "screenshots.jpeg_quality": "Calidad JPEG (10-95)",
    "screenshots.phash_threshold": "Umbral de cambio para guardar (0-64)",
    "exclusions.processes": "Procesos excluidos (uno por línea)",
    "exclusions.title_patterns": "Títulos excluidos: expresiones regulares (una por línea)",
    "exclusions.screen_processes": (
        "Sin capturas (solo tiempo, sin título): procesos, uno por línea"
    ),
    "exclusions.screen_title_patterns": (
        "Sin capturas: títulos, expresiones regulares (una por línea)"
    ),
    "retention.screenshot_days": "Días que se conservan las capturas",
    "audio.enabled": "Audio activado",
    "audio.capture_system": "Capturar el audio del sistema",
    "audio.capture_mic": "Capturar el micrófono",
    "audio.model": "Modelo de Whisper",
    "audio.device": "Dispositivo",
    "audio.compute_type": "Tipo de cálculo",
    "audio.cpu_threads": "Hilos de CPU",
    "audio.beam_size": "Beam size (1 rápido, 5 preciso)",
    "audio.language": "Idioma (auto, es, en...)",
    "audio.languages": "Idiomas posibles con «auto» (uno por línea)",
    "audio.language_min_prob": "Probabilidad mínima para otros idiomas (0-1)",
    "audio.min_confidence": "Confianza mínima de transcripción (0-1)",
    "audio.vocabulary": "Vocabulario propio: siglas, productos, nombres (uno por línea)",
    "audio.echo_window_s": "Eco micrófono/sistema: ventana de comparación (s)",
    "audio.mic_mode": "Micrófono: solo en reuniones o siempre",
    "audio.meeting_apps": "Apps de reuniones (parte del nombre, una por línea)",
    "audio.meeting_browsers": "Navegadores (para reuniones web)",
    "audio.meeting_title_patterns": "Títulos de reunión web: expresiones regulares (una por línea)",
    "audio.meeting_grace_s": "Mantener el micrófono tras la reunión (s)",
    "screenshots.on_window_change": "Capturar también al cambiar, mover o redimensionar la ventana",
    "screenshots.min_gap_s": "Separación mínima entre capturas (s)",
    "audio.keep_raw_audio": "Conservar el audio tras transcribirlo",
    "audio.raw_audio_days": "Días que se conserva el audio",
    "audio.silence_rms": "Nivel de silencio",
    "audio.mic_noise_factor": "Micrófono: veces sobre el ruido de fondo para contar como sonido",
    "audio.max_chunk_s": "Duración máxima de cada trozo (s)",
    "audio.silence_gap_s": "Silencio que cierra un trozo (s)",
    "audio.worker_idle_exit_s": "Liberar el modelo tras (s sin trabajo)",
    "audio.attribute_process": "Detectar la aplicación que suena",
    "audio.excerpt_chars": "Longitud de los extractos en get_pending",
    "ocr.enabled": "OCR activado",
    "ocr.language": "Idioma (auto o p. ej. es-ES)",
    "ocr.similarity": "Parecido para considerar repetido (0-1)",
    "ocr.max_chars": "Máximo de caracteres por captura",
    "export.enabled": "Exportar Markdown diario",
    "export.dir": "Carpeta (vacío = por defecto)",
    "export.interval_min": "Cada (minutos)",
    "timeline.min_block_s": "Agrupar bloques más cortos de (s)",
    "timeline.max_titles": "Títulos por bloque",
    "timeline.title_max_len": "Longitud máxima de título",
    "timeline.max_output_chars": "Tope de salida (caracteres)",
    "hotkey.pause": "Pausar/reanudar",
    "ui.idle_exit_min": "Cerrar la interfaz tras (min sin uso)",
}


def _is_optional(annotation: Any) -> bool:
    origin = typing.get_origin(annotation)
    return origin in (typing.Union, types.UnionType) and type(None) in typing.get_args(annotation)


def _field_type(annotation: Any) -> tuple[str, list[str] | None]:
    origin = typing.get_origin(annotation)
    if origin is Literal:
        return "choice", [str(a) for a in typing.get_args(annotation)]
    if origin is list:
        return "list", None
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return ("path", None) if args and args[0] is Path else _field_type(args[0])
    return {bool: "bool", int: "int", float: "float", str: "str", Path: "path"}.get(
        annotation, "str"
    ), None


def describe(settings: Settings, overrides: dict[str, dict[str, Any]] | None = None) -> list[dict]:
    sections = []
    for name, title in SECTIONS.items():
        model: BaseModel = getattr(settings, name)
        raw_section = overrides.get(name, {}) if isinstance(overrides, dict) else {}
        fields = []
        for key, info in type(model).model_fields.items():
            kind, choices = _field_type(info.annotation)
            if isinstance(raw_section, dict) and key in raw_section:
                value = raw_section[key]
            else:
                value = getattr(model, key)
            if isinstance(value, Path):
                value = str(value)
            fields.append(
                {
                    "key": key,
                    "label": LABELS.get(f"{name}.{key}", key),
                    "type": kind,
                    "choices": choices,
                    "value": value,
                }
            )
        sections.append({"name": name, "title": title, "fields": fields})
    return sections


def _summarise_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        err = exc.errors()[0]
        where = ".".join(str(p) for p in err.get("loc", ()))
        return f"{where}: {err.get('msg', 'valor no válido')}"
    if isinstance(exc, (tomllib.TOMLDecodeError, TOMLKitError)):
        return "sintaxis TOML no válida"
    return type(exc).__name__


def describe_file(config_path: Path) -> tuple[list[dict], str | None]:
    """Describe editable settings for the UI, tolerating an invalid config.toml on disk."""
    try:
        current = load_settings(config_path, create=False)
        return describe(current), None
    except ValidationError as exc:
        raw: dict[str, Any] = {}
        try:
            raw = tomlkit.parse(config_path.read_text(encoding="utf-8")).unwrap()
        except (OSError, TOMLKitError):
            pass
        warning = (
            f"config.toml tiene un valor no válido ({_summarise_error(exc)}). "
            "Corrige el campo y guarda para repararlo."
        )
        return describe(Settings(), overrides=raw), warning
    except (tomllib.TOMLDecodeError, TOMLKitError, OSError) as exc:
        warning = (
            f"No se pudo leer config.toml ({_summarise_error(exc)}). "
            "Se muestran los valores por defecto; revisa el archivo antes de guardar."
        )
        return describe(Settings()), warning


def _coerce(kind: str, value: Any) -> Any:
    if kind == "list":
        if isinstance(value, str):
            value = value.splitlines()
        return [str(v).strip() for v in value if str(v).strip()]
    if kind == "path":
        return str(value).strip() or None
    if kind in ("int", "float"):
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
    return value


def _write_atomic(config_path: Path, text: str) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=config_path.parent, prefix=f"{config_path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, config_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def save(config_path: Path, changes: dict[str, dict[str, Any]]) -> Settings:
    """Apply changes; raises pydantic.ValidationError (file untouched) or KeyError."""
    with _SAVE_LOCK:
        text = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
        doc = tomlkit.parse(text)
        raw_doc = doc.unwrap()
        try:
            current: Settings | None = Settings(**raw_doc)
        except ValidationError:
            current = None
        defaults = Settings()
        candidate: dict[str, Any] = {
            sec: dict(vals) if isinstance(vals, dict) else vals for sec, vals in raw_doc.items()
        }
        pending_updates: list[tuple[str, str, str, bool, Any]] = []

        for section, values in changes.items():
            if section not in SECTIONS:
                raise KeyError(section)
            if not isinstance(values, dict):
                raise KeyError(section)
            model = getattr(current if current is not None else defaults, section)
            fields = type(model).model_fields
            cand_sec = candidate.setdefault(section, {})
            if not isinstance(cand_sec, dict):
                cand_sec = {}
                candidate[section] = cand_sec
            for key, raw in values.items():
                if key not in fields:
                    raise KeyError(f"{section}.{key}")
                annotation = fields[key].annotation
                kind, _ = _field_type(annotation)
                optional = _is_optional(annotation)
                value = _coerce(kind, raw)
                if current is not None:
                    old = getattr(model, key)
                    old_cmp = str(old) if isinstance(old, Path) else old
                else:
                    old_cmp = cand_sec.get(key)
                # Only treat cleared value as unchanged if optional and already None.
                if value == old_cmp and not (value is None and not optional):
                    continue
                if value is None and optional:
                    cand_sec.pop(key, None)
                else:
                    # Non-optional None stays in candidate so Pydantic reports ValidationError
                    # instead of silently falling back to the default.
                    cand_sec[key] = value
                pending_updates.append((section, key, kind, optional, value))

        # Validate the full candidate before mutating tomlkit or touching disk.
        Settings(**candidate)

        for section, key, kind, optional, value in pending_updates:
            table = doc.get(section)
            if table is None:
                table = tomlkit.table()
                doc[section] = table
            if value is None and optional:
                table.pop(key, None)
            elif kind == "list":
                arr = tomlkit.array()
                arr.extend(value)
                arr.multiline(True)
                table[key] = arr
            else:
                table[key] = value

        new_text = tomlkit.dumps(doc)
        validated = Settings(**tomlkit.parse(new_text).unwrap())
        _write_atomic(config_path, new_text)
        return validated


def add_exclusion(
    config_path: Path, process_name: str, mode: Literal["full", "screen"]
) -> tuple[Settings, bool]:
    """Append a process to exclusions.processes or exclusions.screen_processes.

    Returns (validated_settings, added) where added is False if already present.
    """
    if mode not in ("full", "screen"):
        raise ValueError("Modo de exclusión no válido")
    proc = process_name.strip().lower()
    if not proc or any(ch in proc for ch in ("\n", "\r", "\x00")):
        raise ValueError("Nombre de proceso no válido")
    key = "processes" if mode == "full" else "screen_processes"
    with _SAVE_LOCK:
        current = load_settings(config_path, create=False)
        existing = list(getattr(current.exclusions, key))
        if proc in {p.lower() for p in existing}:
            return current, False
        validated = save(config_path, {"exclusions": {key: [*existing, proc]}})
        return validated, True
