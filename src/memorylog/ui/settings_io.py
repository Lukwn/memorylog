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
    "speakers": "Identificación de voces",
    "semantic": "Búsqueda semántica",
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
    "screenshots.on_window_change": "Capturar también al cambiar, mover o redimensionar la ventana",
    "screenshots.min_gap_s": "Separación mínima entre capturas (s)",
    "exclusions.processes": "Procesos excluidos (uno por línea)",
    "exclusions.title_patterns": "Títulos excluidos: expresiones regulares (una por línea)",
    "exclusions.screen_processes": (
        "Sin capturas (solo tiempo, sin título): procesos, uno por línea"
    ),
    "exclusions.screen_title_patterns": (
        "Sin capturas: títulos, expresiones regulares (una por línea)"
    ),
    "retention.screenshot_days": "Días que se conservan las capturas",
    "retention.ocr_text_days": "Días que se conserva el texto OCR (0 = siempre)",
    "audio.enabled": "Audio activado",
    "audio.capture_system": "Capturar el audio del sistema",
    "audio.capture_mic": "Capturar el micrófono",
    "audio.model": "Modelo de Whisper",
    "audio.device": "Dispositivo",
    "audio.compute_type": "Tipo de cálculo",
    "audio.cpu_threads": "Hilos de CPU",
    "audio.battery_mode": "Comportamiento con batería",
    "audio.battery_cpu_threads": "Hilos de CPU en batería",
    "audio.cpu_affinity": "Afinidad de núcleos de CPU",
    "audio.beam_size": "Beam size (1 rápido, 5 preciso)",
    "audio.language": "Idioma (auto, es, en...)",
    "audio.languages": "Idiomas posibles con «auto» (uno por línea)",
    "audio.language_min_prob": "Probabilidad mínima para otros idiomas (0-1)",
    "audio.min_confidence": "Confianza mínima de transcripción (0-1)",
    "audio.vocabulary": "Vocabulario propio: siglas, productos, nombres (uno por línea)",
    "audio.echo_window_s": "Eco micrófono/sistema: ventana de comparación (s)",
    "audio.echo_prefilter": "Pre-filtro rápido de eco (micrófono/sistema)",
    "audio.mic_mode": "Micrófono: solo en reuniones o siempre",
    "audio.meeting_apps": "Apps de reuniones (parte del nombre, una por línea)",
    "audio.meeting_browsers": "Navegadores (para reuniones web)",
    "audio.meeting_title_patterns": "Títulos de reunión web: expresiones regulares (una por línea)",
    "audio.meeting_grace_s": "Mantener el micrófono tras la reunión (s)",
    "audio.keep_raw_audio": "Conservar el audio tras transcribirlo",
    "audio.raw_audio_days": "Días que se conserva el audio",
    "audio.silence_rms": "Nivel de silencio",
    "audio.mic_noise_factor": "Micrófono: veces sobre el ruido de fondo para contar como sonido",
    "audio.max_chunk_s": "Duración máxima de cada trozo (s)",
    "audio.silence_gap_s": "Silencio que cierra un trozo (s)",
    "audio.worker_idle_exit_s": "Liberar el modelo tras (s sin trabajo)",
    "audio.max_spool_mb": "Límite máximo de la cola de audio (MB)",
    "audio.worker_stall_s": "Tiempo máximo sin avance del transcriptor (s)",
    "audio.attribute_process": "Detectar la aplicación que suena",
    "audio.loopback_mode": "Filtro de audio por proceso (Windows 11)",
    "audio.loopback_processes": "Procesos para incluir o excluir del audio (uno por línea)",
    "audio.excerpt_chars": "Longitud de los extractos en get_pending",
    "speakers.enabled": "Identificar voces",
    "speakers.model": "Modelo de vectores de voz",
    "speakers.threshold": "Similitud mínima para identificar (0.1-0.99)",
    "speakers.min_segment_s": "Duración mínima de segmento para vector (s)",
    "speakers.cluster_unknown": "Agrupar voces desconocidas en llamadas",
    "speakers.cluster_threshold": "Similitud para agrupar voces desconocidas (0.2-0.99)",
    "speakers.self_name": "Tu nombre en llamadas (micrófono)",
    "speakers.clip_cache_hours": "Horas de caché de clips para escuchar voces (0 = off)",
    "speakers.clip_cache_max_mb": "Límite en disco para clips de voz (MB)",
    "speakers.clip_max_s": "Duración máxima de cada clip de voz (s)",
    "semantic.enabled": "Búsqueda semántica activada",
    "semantic.model": "Modelo de vectores de texto",
    "semantic.min_score": "Similitud mínima semántica (0.05-0.95)",
    "semantic.auto_index_min": "Indexar en segundo plano cada (min, 0 = no)",
    "ocr.enabled": "OCR activado",
    "ocr.language": "Idioma del OCR",
    "ocr.similarity": "Parecido para considerar repetido (0-1)",
    "ocr.max_chars": "Máximo de caracteres por captura",
    "export.enabled": "Exportar Markdown diario",
    "export.dir": "Carpeta (vacío = por defecto)",
    "export.interval_min": "Cada (minutos)",
    "timeline.min_block_s": "Agrupar bloques más cortos de (s)",
    "timeline.max_titles": "Títulos por bloque",
    "timeline.title_max_len": "Longitud máxima de título",
    "timeline.max_output_chars": "Tope de salida (caracteres)",
    "timeline.fold_micro_switches": "Agrupar cambios breves entre ventanas",
    "hotkey.pause": "Pausar/reanudar",
    "ui.always_on": "Interfaz siempre activa",
    "ui.port": "Puerto (80 = sin puerto en la dirección, 0 = aleatorio)",
    "ui.host_name": "Nombre de la dirección (ej. memorylog.localhost)",
    "ui.idle_exit_min": "Cerrar la interfaz tras (min sin uso)",
}

DESCRIPTIONS: dict[str, str] = {
    "collector.sample_interval_s": "Frecuencia con la que se consulta la ventana activa.",
    "collector.idle_threshold_s": (
        "Segundos sin teclado ni ratón para marcar el tramo como inactivo."
    ),
    "collector.heartbeat_s": "Cada cuántos segundos se actualiza en SQLite la sesión en curso.",
    "screenshots.enabled": "Guarda capturas periódicas en local para el OCR y la vista de día.",
    "screenshots.interval_s": "Intervalo máximo entre capturas cuando la pantalla cambia.",
    "screenshots.monitors": "Capturar solo el monitor de la ventana activa o todos los monitores.",
    "screenshots.max_width": "Redimensiona las capturas a este ancho máximo para ahorrar espacio.",
    "screenshots.jpeg_quality": "Equilibrio entre nitidez del texto y tamaño de las imágenes JPEG.",
    "screenshots.phash_threshold": (
        "Distancia perceptual (0-64) mínima respecto a la captura previa."
    ),
    "screenshots.on_window_change": "Toma una captura adicional tras cambiar o mover de ventana.",
    "screenshots.min_gap_s": "Pausa mínima entre dos capturas consecutivas.",
    "exclusions.processes": "No guarda título, imagen, OCR ni audio; solo un hueco «excluida».",
    "exclusions.title_patterns": "Regex de Python sobre el título (ej. banca, incógnito).",
    "exclusions.screen_processes": "Registra tiempo de la app, pero sin título, capturas ni OCR.",
    "exclusions.screen_title_patterns": "Regex sobre el título para omitir capturas y OCR.",
    "retention.screenshot_days": "Purga las imágenes antiguas; las sesiones y textos se conservan.",
    "retention.ocr_text_days": "Borra texto OCR más antiguo que N días (0 = conservar siempre).",
    "audio.enabled": "Activa la captura y transcripción local con faster-whisper.",
    "audio.capture_system": "Graba el sonido reproducido por el equipo (WASAPI loopback).",
    "audio.capture_mic": "Graba el micrófono local (útil para tu voz en reuniones).",
    "audio.model": "Modelo CTranslate2 descargado en local con `memorylog audio download-model`.",
    "audio.device": "CPU (recomendado sin GPU NVIDIA) o CUDA.",
    "audio.compute_type": "int8 es el más rápido en CPU; en GPUs antiguas usa float32.",
    "audio.cpu_threads": "Número de hilos al transcribir con el equipo enchufado.",
    "audio.battery_mode": "Cómo actuar cuando el portátil funciona con batería.",
    "audio.battery_cpu_threads": "Hilos reducidos cuando el modo en batería es «throttle».",
    "audio.cpu_affinity": "Fija el transcriptor a núcleos E, P o deja decidir a Windows.",
    "audio.beam_size": "1 es más rápido; 5 ofrece mayor precisión en términos técnicos.",
    "audio.language": "«auto» detecta entre los idiomas permitidos, o fija un código (es, en…).",
    "audio.languages": (
        "Con «auto», el primer idioma es el preferido y el resto requieren alta probabilidad."
    ),
    "audio.language_min_prob": "Seguridad mínima para aceptar un idioma distinto al preferido.",
    "audio.min_confidence": (
        "Descarta segmentos transcritos con confianza por debajo de este valor."
    ),
    "audio.vocabulary": "Siglas, nombres propios o productos para guiar al transcriptor.",
    "audio.echo_window_s": "Ventana (±s) para descartar eco del sistema captado por el micrófono.",
    "audio.echo_prefilter": (
        "Descarta trozos de micrófono que coinciden con eco antes de transcribir."
    ),
    "audio.mic_mode": "«meetings» abre el micrófono solo durante llamadas detectadas.",
    "audio.meeting_apps": "Fragmentos del nombre de apps de videoconferencia que activan reunión.",
    "audio.meeting_browsers": "Navegadores cuyos títulos se comprueban al usar el micrófono.",
    "audio.meeting_title_patterns": (
        "Regex sobre pestañas del navegador para detectar reuniones web."
    ),
    "audio.meeting_grace_s": "Segundos extra con el micrófono abierto al colgar la reunión.",
    "audio.keep_raw_audio": "Archiva los WAV originales tras transcribir en lugar de borrarlos.",
    "audio.raw_audio_days": (
        "Días que se conservan los WAV archivados si keep_raw_audio está activo."
    ),
    "audio.silence_rms": "Nivel RMS por debajo del cual se considera silencio.",
    "audio.mic_noise_factor": (
        "Múltiplo sobre el ruido de fondo para considerar voz en el micrófono."
    ),
    "audio.max_chunk_s": "Duración máxima de cada fragmento enviado al transcriptor.",
    "audio.silence_gap_s": "Silencio seguido necesario para cerrar un fragmento de audio.",
    "audio.worker_idle_exit_s": (
        "Libera la RAM del modelo tras estos segundos sin trozos pendientes."
    ),
    "audio.max_spool_mb": (
        "Límite de disco para la cola pendiente; evita llenar el disco si se acumula."
    ),
    "audio.worker_stall_s": "Reinicia el worker si un trozo tarda más que este límite sin avanzar.",
    "audio.attribute_process": "Identifica qué aplicación emitía el sonido mediante WASAPI/pycaw.",
    "audio.loopback_mode": (
        "En Windows 11 permite excluir un juego (exclude) o grabar solo una app (include)."
    ),
    "audio.loopback_processes": (
        "Ejecutables para loopback_mode = exclude/include (ej. League of Legends.exe, Discord.exe)."
    ),
    "audio.excerpt_chars": "Longitud máxima de cada extracto de audio en resúmenes MCP.",
    "speakers.enabled": (
        "Extrae vectores de voz locales de todo el audio del sistema para identificar personas."
    ),
    "speakers.model": "Modelo ONNX descargado en local con `memorylog speakers download-model`.",
    "speakers.threshold": "Similitud coseno mínima para asignar automáticamente una voz conocida.",
    "speakers.min_segment_s": "Segmentos más cortos que este límite no generan vector de voz.",
    "speakers.cluster_unknown": (
        "Agrupa las voces sin perfil como Voz 1, Voz 2… dentro de las llamadas."
    ),
    "speakers.cluster_threshold": (
        "Similitud coseno mínima para juntar segmentos en un mismo Voz N."
    ),
    "speakers.self_name": "Etiqueta usada para tu micrófono en transcripciones de llamadas.",
    "speakers.clip_cache_hours": (
        "Guarda temporalmente fragmentos WAV breves para poder reproducir una voz al etiquetarla."
    ),
    "speakers.clip_cache_max_mb": "Espacio máximo para los clips temporales de vista previa.",
    "speakers.clip_max_s": "Segundos máximos por fragmento al generar una vista previa.",
    "semantic.enabled": "Permite buscar por significado o sinónimos además de palabras exactas.",
    "semantic.model": "Modelo ONNX descargado con `memorylog search download-model`.",
    "semantic.min_score": "Similitud coseno mínima para mostrar un resultado semántico.",
    "semantic.auto_index_min": (
        "El colector añade al índice semántico el audio y las notas nuevas cada N minutos"
        " (con poca prioridad y solo enchufado a la corriente)."
    ),
    "ocr.enabled": "Extrae texto de las capturas usando el OCR local integrado en Windows.",
    "ocr.language": "«auto» usa el idioma del perfil o elige un paquete de Windows instalado.",
    "ocr.similarity": "Similitud (0-1) a partir de la cual se omite guardar texto repetido.",
    "ocr.max_chars": "Límite de caracteres OCR guardados por cada captura.",
    "export.enabled": "Genera y actualiza un archivo Markdown diario en la carpeta configurada.",
    "export.dir": "Ruta personalizada para los Markdown diarios (vacío = carpeta de datos).",
    "export.interval_min": "Frecuencia de regeneración automática del Markdown de hoy.",
    "timeline.min_block_s": "Los bloques más breves se agrupan en la línea de tiempo.",
    "timeline.max_titles": "Máximo de títulos distintos mostrados por cada bloque de app.",
    "timeline.title_max_len": "Recorte máximo por título de ventana en resúmenes.",
    "timeline.max_output_chars": "Tamaño máximo por página en las respuestas MCP.",
    "timeline.fold_micro_switches": (
        "Pliega saltos fugaces entre ventanas para una línea de tiempo más limpia."
    ),
    "hotkey.pause": "Combinación global de Windows (ej. ctrl+alt+shift+p).",
    "ui.always_on": (
        "El colector arranca la interfaz y la mantiene abierta, lista para un marcador."
    ),
    "ui.port": "Si el puerto está ocupado se usa uno libre. Se aplica reiniciando la interfaz.",
    "ui.host_name": (
        "Los nombres *.localhost funcionan sin permisos de administrador; cualquier otro "
        "requiere «memorylog ui-hosts install» (archivo hosts). Vacío = solo 127.0.0.1."
    ),
    "ui.idle_exit_min": (
        "Solo sin «siempre activa»: cierra el servidor web tras estos minutos sin uso."
    ),
}

ADVANCED_FIELDS: set[str] = {
    "collector.sample_interval_s",
    "collector.heartbeat_s",
    "screenshots.max_width",
    "screenshots.jpeg_quality",
    "screenshots.phash_threshold",
    "screenshots.min_gap_s",
    "audio.device",
    "audio.compute_type",
    "audio.battery_cpu_threads",
    "audio.cpu_affinity",
    "audio.beam_size",
    "audio.language_min_prob",
    "audio.min_confidence",
    "audio.echo_window_s",
    "audio.echo_prefilter",
    "audio.meeting_browsers",
    "audio.meeting_title_patterns",
    "audio.meeting_grace_s",
    "audio.raw_audio_days",
    "audio.silence_rms",
    "audio.mic_noise_factor",
    "audio.max_chunk_s",
    "audio.silence_gap_s",
    "audio.worker_idle_exit_s",
    "audio.max_spool_mb",
    "audio.worker_stall_s",
    "audio.attribute_process",
    "audio.loopback_mode",
    "audio.loopback_processes",
    "audio.excerpt_chars",
    "speakers.min_segment_s",
    "speakers.cluster_threshold",
    "speakers.clip_cache_max_mb",
    "speakers.clip_max_s",
    "semantic.min_score",
    "ocr.similarity",
    "ocr.max_chars",
    "export.interval_min",
    "timeline.min_block_s",
    "timeline.max_titles",
    "timeline.title_max_len",
    "timeline.max_output_chars",
}

CHOICE_LABELS: dict[str, dict[str, str]] = {
    "screenshots.monitors": {
        "active": "Solo monitor activo (active)",
        "all": "Todos los monitores (all)",
    },
    "audio.mic_mode": {
        "meetings": "Solo en reuniones (meetings)",
        "always": "Siempre activo (always)",
    },
    "audio.battery_mode": {
        "full": "Sin cambios (full)",
        "throttle": "Reducir hilos (throttle)",
        "pause": "Pausar transcripción (pause)",
    },
    "audio.cpu_affinity": {
        "auto": "Automática / Windows (auto)",
        "efficiency": "Núcleos eficientes E-cores (efficiency)",
        "performance": "Núcleos de rendimiento P-cores (performance)",
    },
    "audio.loopback_mode": {
        "all": "Todo el sistema (all)",
        "exclude": "Excluir estos procesos (exclude)",
        "include": "Solo estos procesos (include)",
    },
}

_KNOWN_WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v3-turbo", "large-v3")
_COMPUTE_TYPES = ("int8", "float16", "float32", "auto")


def _discover_whisper_models(
    models_root: Path, current_model: str
) -> tuple[list[str], dict[str, str]]:
    """Return available Whisper model choices, tagging locally downloaded ones."""
    downloaded: set[str] = set()
    try:
        from memorylog.audio import models as audio_models

        if models_root.is_dir():
            for child in sorted(models_root.iterdir()):
                if child.is_dir() and all(
                    (child / f).is_file() for f in audio_models.REQUIRED_FILES
                ):
                    downloaded.add(child.name)
        for name in _KNOWN_WHISPER_MODELS:
            if audio_models.is_present(models_root, name):
                downloaded.add(name)
    except Exception:
        pass
    ordered: list[str] = []
    for name in (*sorted(downloaded), *_KNOWN_WHISPER_MODELS, current_model):
        if name and name not in ordered:
            ordered.append(name)
    labels = {name: f"{name} (descargado)" if name in downloaded else name for name in ordered}
    return ordered, labels


def _discover_ocr_languages(current_lang: str) -> tuple[list[str], dict[str, str]]:
    """Return 'auto' plus installed Windows OCR language tags."""
    installed: list[str] = []
    try:
        from memorylog.ocr.engine import available_languages

        installed = [lang for lang in available_languages() if lang]
    except Exception:
        installed = []
    ordered: list[str] = ["auto"]
    for lang in (*installed, current_lang):
        if lang and lang not in ordered:
            ordered.append(lang)
    labels = {"auto": "auto (idioma del perfil)"}
    for lang in ordered[1:]:
        labels[lang] = f"{lang} (instalado)" if lang in installed else lang
    return ordered, labels


def _discover_speaker_models(
    models_root: Path, current_model: str
) -> tuple[list[str], dict[str, str]]:
    """Return available ONNX speaker model choices, tagging locally downloaded ones."""
    from memorylog.audio import speakers as spk_audio

    ordered: list[str] = []
    labels: dict[str, str] = {}
    for name in (*spk_audio.SPEAKER_MODELS, current_model):
        if not name or name in ordered:
            continue
        ordered.append(name)
        present = False
        try:
            present = spk_audio.is_speaker_model_present(models_root, name)
        except Exception:
            pass
        labels[name] = f"{name} (descargado)" if present else name
    return ordered, labels


def _discover_semantic_models(
    models_root: Path, current_model: str
) -> tuple[list[str], dict[str, str]]:
    """Return available ONNX semantic text models, tagging locally downloaded ones."""
    from memorylog import search_semantic

    ordered: list[str] = []
    labels: dict[str, str] = {}
    for name in (*search_semantic.SEMANTIC_MODELS, current_model):
        if not name or name in ordered:
            continue
        ordered.append(name)
        present = False
        try:
            present = search_semantic.is_semantic_model_present(models_root, name)
        except Exception:
            pass
        labels[name] = f"{name} (descargado)" if present else name
    return ordered, labels


def local_choices(settings: Settings) -> dict[str, tuple[list[str], dict[str, str]]]:
    """Build dynamic dropdown choices from local models and installed Windows OCR packs."""
    models, model_labels = _discover_whisper_models(settings.paths.models, settings.audio.model)
    spk_models, spk_labels = _discover_speaker_models(
        settings.paths.models, settings.speakers.model
    )
    sem_models, sem_labels = _discover_semantic_models(
        settings.paths.models, settings.semantic.model
    )
    ocr_langs, ocr_labels = _discover_ocr_languages(settings.ocr.language)
    compute = list(_COMPUTE_TYPES)
    if settings.audio.compute_type and settings.audio.compute_type not in compute:
        compute.append(settings.audio.compute_type)
    return {
        "audio.model": (models, model_labels),
        "audio.compute_type": (compute, {c: c for c in compute}),
        "speakers.model": (spk_models, spk_labels),
        "semantic.model": (sem_models, sem_labels),
        "ocr.language": (ocr_langs, ocr_labels),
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


def describe(
    settings: Settings,
    overrides: dict[str, dict[str, Any]] | None = None,
    *,
    dynamic_choices: dict[str, tuple[list[str], dict[str, str]]] | None = None,
) -> list[dict]:
    dyn = dynamic_choices if dynamic_choices is not None else local_choices(settings)
    sections = []
    for name, title in SECTIONS.items():
        model: BaseModel = getattr(settings, name)
        raw_section = overrides.get(name, {}) if isinstance(overrides, dict) else {}
        fields = []
        for key, info in type(model).model_fields.items():
            full_key = f"{name}.{key}"
            kind, choices = _field_type(info.annotation)
            choice_labels: dict[str, str] | None = CHOICE_LABELS.get(full_key)
            if isinstance(raw_section, dict) and key in raw_section:
                value = raw_section[key]
            else:
                value = getattr(model, key)
            if isinstance(value, Path):
                value = str(value)
            if full_key in dyn:
                dyn_vals, dyn_labels = dyn[full_key]
                choices = list(dyn_vals)
                if isinstance(value, str) and value and value not in choices:
                    choices.append(value)
                choice_labels = dict(dyn_labels)
                kind = "choice"
            fields.append(
                {
                    "key": key,
                    "label": LABELS.get(full_key, key),
                    "description": DESCRIPTIONS.get(full_key, ""),
                    "advanced": full_key in ADVANCED_FIELDS,
                    "type": kind,
                    "choices": choices,
                    "choice_labels": choice_labels,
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
