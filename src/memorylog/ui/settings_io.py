"""Settings form: describe editable fields and save changes to config.toml.

Writes go through tomlkit so the user's comments and layout are preserved, and
the whole resulting file is validated with `Settings` before it replaces the
original (atomically).
"""

from __future__ import annotations

import os
import types
import typing
from pathlib import Path
from typing import Any, Literal

import tomlkit
from pydantic import BaseModel

from memorylog.config import Settings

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


def describe(settings: Settings) -> list[dict]:
    sections = []
    for name, title in SECTIONS.items():
        model: BaseModel = getattr(settings, name)
        fields = []
        for key, info in type(model).model_fields.items():
            kind, choices = _field_type(info.annotation)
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


def _coerce(kind: str, value: Any) -> Any:
    if kind == "list":
        if isinstance(value, str):
            value = value.splitlines()
        return [str(v).strip() for v in value if str(v).strip()]
    if kind == "path":
        return str(value).strip() or None
    return value


def save(config_path: Path, changes: dict[str, dict[str, Any]]) -> Settings:
    """Apply changes; raises pydantic.ValidationError (file untouched) or KeyError."""
    text = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
    doc = tomlkit.parse(text)
    current = Settings(**doc.unwrap())
    for section, values in changes.items():
        if section not in SECTIONS:
            raise KeyError(section)
        model = getattr(current, section)
        fields = type(model).model_fields
        table = doc.get(section)
        if table is None:
            table = tomlkit.table()
            doc[section] = table
        for key, raw in values.items():
            if key not in fields:
                raise KeyError(f"{section}.{key}")
            kind, _ = _field_type(fields[key].annotation)
            value = _coerce(kind, raw)
            old = getattr(model, key)
            if (str(old) if isinstance(old, Path) else old) == value:
                continue
            if value is None:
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
    tmp = config_path.with_name(config_path.name + ".tmp")
    tmp.write_text(new_text, encoding="utf-8")
    os.replace(tmp, config_path)
    return validated
