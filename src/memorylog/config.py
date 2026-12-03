"""User configuration: TOML file validated with pydantic-settings."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from memorylog.paths import DataPaths, default_config_path, default_data_dir


class _Section(BaseModel):
    model_config = {"extra": "forbid"}


class CollectorConfig(_Section):
    sample_interval_s: float = Field(2.0, gt=0)
    idle_threshold_s: int = Field(180, gt=0)
    heartbeat_s: float = Field(10.0, gt=0)


class ScreenshotConfig(_Section):
    enabled: bool = True
    interval_s: int = Field(30, gt=0)
    monitors: Literal["active", "all"] = "active"
    max_width: int = Field(1280, ge=160)
    jpeg_quality: int = Field(70, ge=10, le=95)
    phash_threshold: int = Field(6, ge=0, le=64)
    on_window_change: bool = True
    min_gap_s: float = Field(3.0, ge=0.5)


class ExclusionConfig(_Section):
    # Full exclusion: nothing at all, only an "excluded" gap.
    processes: list[str] = Field(default_factory=list)
    title_patterns: list[str] = Field(default_factory=list)
    # "No screen": time is tracked under the app name, but no title, screenshots or OCR.
    screen_processes: list[str] = Field(default_factory=list)
    screen_title_patterns: list[str] = Field(default_factory=list)

    @field_validator("processes", "screen_processes")
    @classmethod
    def _lower(cls, v: list[str]) -> list[str]:
        return [p.strip().lower() for p in v if p.strip()]

    @field_validator("title_patterns", "screen_title_patterns")
    @classmethod
    def _compile(cls, v: list[str]) -> list[str]:
        for pattern in v:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"regex no válida {pattern!r}: {exc}") from exc
        return v


class RetentionConfig(_Section):
    screenshot_days: int = Field(7, ge=1)
    ocr_text_days: int = Field(0, ge=0, le=3650)


class HotkeyConfig(_Section):
    pause: str = "ctrl+alt+shift+p"

    @field_validator("pause")
    @classmethod
    def _valid_hotkey(cls, v: str) -> str:
        from memorylog.collector.hotkey import parse_hotkey

        parse_hotkey(v)
        return v


class ExportConfig(_Section):
    enabled: bool = True
    dir: Path | None = None
    interval_min: int = Field(10, ge=1)


class TimelineConfig(_Section):
    min_block_s: int = Field(15, ge=0)
    max_titles: int = Field(3, ge=0)
    title_max_len: int = Field(60, ge=10)
    max_output_chars: int = Field(8000, ge=500)
    fold_micro_switches: bool = True


class AudioConfig(_Section):
    enabled: bool = True
    capture_system: bool = True
    capture_mic: bool = False
    model: str = "small"
    device: Literal["cpu", "cuda"] = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = Field(2, ge=1, le=64)
    battery_mode: Literal["full", "throttle", "pause"] = "throttle"
    battery_cpu_threads: int = Field(2, ge=1, le=32)
    cpu_affinity: Literal["auto", "efficiency", "performance"] = "auto"
    beam_size: int = Field(5, ge=1, le=10)
    language: str = "auto"
    languages: list[str] = Field(default_factory=lambda: ["es", "en"])
    # Languages after the first need at least this detection probability; noisy,
    # far-field audio is otherwise often "detected" as English and hallucinated.
    language_min_prob: float = Field(0.8, ge=0, le=1)
    min_confidence: float = Field(0.35, ge=0, le=1)
    vocabulary: list[str] = Field(default_factory=list)
    echo_window_s: float = Field(3.0, ge=0)
    echo_prefilter: bool = True
    mic_mode: Literal["meetings", "always"] = "meetings"
    meeting_apps: list[str] = Field(
        default_factory=lambda: ["teams", "zoom", "webex", "skype", "slack", "discord"]
    )
    meeting_browsers: list[str] = Field(
        default_factory=lambda: [
            "chrome.exe",
            "msedge.exe",
            "firefox.exe",
            "brave.exe",
            "opera.exe",
            "vivaldi.exe",
        ]
    )
    meeting_title_patterns: list[str] = Field(
        default_factory=lambda: [
            r"(?i)\bmeet\b",
            r"(?i)\bzoom\b",
            r"(?i)microsoft teams",
            r"(?i)\bwebex\b",
            r"(?i)\bjitsi\b",
            r"(?i)\bwhereby\b",
            r"(?i)\bdiscord\b",
        ]
    )
    meeting_grace_s: float = Field(20.0, ge=0)

    @field_validator("meeting_title_patterns")
    @classmethod
    def _compile_meeting_patterns(cls, v: list[str]) -> list[str]:
        for pattern in v:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"regex no válida {pattern!r}: {exc}") from exc
        return v

    keep_raw_audio: bool = False
    raw_audio_days: int = Field(7, ge=1)
    silence_rms: float = Field(0.003, ge=0)
    mic_noise_factor: float = Field(3.0, ge=1.0, le=20.0)
    max_chunk_s: int = Field(30, ge=5, le=120)
    silence_gap_s: float = Field(1.0, gt=0)
    worker_idle_exit_s: int = Field(300, ge=0)
    worker_stall_s: int = Field(300, ge=60, le=3600)
    max_spool_mb: int = Field(500, ge=50, le=10000)
    attribute_process: bool = True
    loopback_mode: Literal["all", "include", "exclude"] = "all"
    loopback_processes: list[str] = Field(default_factory=list)
    excerpt_chars: int = Field(300, ge=40)


class OcrConfig(_Section):
    enabled: bool = True
    language: str = "auto"
    similarity: float = Field(0.9, ge=0, le=1)
    max_chars: int = Field(20_000, ge=100)


class SpeakersConfig(_Section):
    enabled: bool = True
    model: str = "wespeaker-resnet34-lm"
    threshold: float = Field(0.55, ge=0.1, le=0.99)
    min_segment_s: float = Field(0.8, ge=0.3, le=10.0)
    cluster_unknown: bool = True
    cluster_threshold: float = Field(0.58, ge=0.2, le=0.99)
    self_name: str = "Tú"
    clip_cache_hours: int = Field(48, ge=0, le=720)
    clip_cache_max_mb: int = Field(50, ge=5, le=1000)
    clip_max_s: float = Field(5.0, ge=1.0, le=15.0)


class SemanticConfig(_Section):
    enabled: bool = True
    model: Literal["multilingual-e5-small", "multilingual-minilm"] = "multilingual-e5-small"
    min_score: float = Field(0.35, ge=0.05, le=0.95)
    # The daemon embeds new audio/meeting notes in the background every N minutes
    # (0 = only on demand with `memorylog search index` or the UI button).
    auto_index_min: int = Field(30, ge=0, le=1440)


_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_HOST_NAME_RX = re.compile(rf"^(?=.{{1,253}}$){_LABEL}(?:\.{_LABEL})*$")


class UiConfig(_Section):
    always_on: bool = True
    port: int = Field(80, ge=0, le=65535)
    host_name: str = "memorylog.localhost"
    idle_exit_min: int = Field(30, ge=1)

    @field_validator("host_name")
    @classmethod
    def _valid_host_name(cls, value: str) -> str:
        value = value.strip().lower().rstrip(".")
        if value and (not _HOST_NAME_RX.match(value) or value in ("localhost", "127.0.0.1")):
            raise ValueError("nombre de host no válido (ej. memorylog.localhost)")
        return value


class StorageConfig(_Section):
    data_dir: Path | None = None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="forbid")

    collector: CollectorConfig = Field(default_factory=CollectorConfig)
    screenshots: ScreenshotConfig = Field(default_factory=ScreenshotConfig)
    exclusions: ExclusionConfig = Field(default_factory=ExclusionConfig)
    retention: RetentionConfig = Field(default_factory=RetentionConfig)
    hotkey: HotkeyConfig = Field(default_factory=HotkeyConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    timeline: TimelineConfig = Field(default_factory=TimelineConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    speakers: SpeakersConfig = Field(default_factory=SpeakersConfig)
    semantic: SemanticConfig = Field(default_factory=SemanticConfig)
    ocr: OcrConfig = Field(default_factory=OcrConfig)
    ui: UiConfig = Field(default_factory=UiConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, TomlConfigSettingsSource(settings_cls))

    @property
    def paths(self) -> DataPaths:
        return DataPaths(self.storage.data_dir or default_data_dir())

    @property
    def export_dir(self) -> Path:
        return self.export.dir or self.paths.daily


DEFAULT_CONFIG_TOML = """\
# Configuración de memorylog. Los cambios se aplican solos en unos 10 segundos.

[collector]
sample_interval_s = 2      # cada cuántos segundos se mira la ventana activa
idle_threshold_s = 180     # segundos sin teclado/ratón para considerar inactividad
heartbeat_s = 10           # cada cuántos segundos se guarda el fin de la sesión en curso

[screenshots]
enabled = true
interval_s = 30
monitors = "active"        # "active" (monitor de la ventana activa) o "all"
max_width = 1280
jpeg_quality = 70
phash_threshold = 6        # distancia mínima (0-64) respecto a la anterior para guardar
on_window_change = true    # capturar también al cambiar de ventana o moverla/redimensionarla
min_gap_s = 3              # separación mínima entre dos capturas

[exclusions]
# Con una coincidencia no se guarda nada (ni título, ni imagen, ni texto):
# solo un hueco "actividad excluida" con su duración.
# processes: nombres de ejecutable, sin distinguir mayúsculas.
processes = [
    # "KeePassXC.exe",
    # "1Password.exe",
    # "Bitwarden.exe",
]
# title_patterns: expresiones regulares de Python sobre el título de la ventana.
title_patterns = [
    # "(?i)banca online|bbva|santander|caixabank",
    # "(?i)modo incógnito|inprivate",
]
# «Sin capturas»: se cuenta el tiempo con el nombre de la app, pero sin título, sin
# capturas y sin OCR. El audio no se ve afectado (las llamadas se siguen transcribiendo).
screen_processes = [
    # "ms-teams.exe",
]
screen_title_patterns = []

[retention]
screenshot_days = 7        # las imágenes se borran; sesiones y texto se conservan
ocr_text_days = 0          # días que se conserva el texto OCR (0 = conservar siempre)

[hotkey]
pause = "ctrl+alt+shift+p" # pausar/reanudar la captura

[export]
enabled = true
# dir = "C:/Users/tu_usuario/Documents/memorylog"   # por defecto %LOCALAPPDATA%/memorylog/daily
interval_min = 10

[timeline]
min_block_s = 15           # los bloques más cortos se agrupan como "cambios breves"
max_titles = 3
title_max_len = 60
max_output_chars = 8000
fold_micro_switches = true # absorber vistazos breves (A -> B < min_block_s -> A) en el bloque A

[audio]
enabled = true
capture_system = true      # audio que suena en el equipo (loopback)
capture_mic = false        # micrófono
model = "small"            # tiny, base, small, medium, large-v3-turbo... (descárgalo con
                           # `memorylog audio download-model`)
device = "cpu"             # "cpu" o "cuda" (solo GPUs NVIDIA con CUDA)
compute_type = "int8"      # "int8" en CPU; en GPUs antiguas sin fp16/int8 usar "float32"
cpu_threads = 2            # 2 para carga ligera; 4-6 en equipos modernos (ideal con large-v3-turbo)
battery_mode = "throttle"  # con batería: "full", "throttle" (menos hilos) o "pause" (diferir)
battery_cpu_threads = 2    # hilos al transcribir con batería cuando battery_mode = "throttle"
cpu_affinity = "auto"      # CPUs híbridas: "auto", "efficiency" (E-cores) o "performance"
beam_size = 5              # 1 = más rápido, 5 = más preciso
language = "auto"          # "auto" o un código como "es" o "en"
languages = ["es", "en"]   # con "auto": idiomas posibles; el primero es el preferido
language_min_prob = 0.8    # los demás idiomas solo si se detectan con esta seguridad
min_confidence = 0.35      # segmentos transcritos con menos confianza se descartan
vocabulary = []            # términos propios para la transcripción (siglas, nombres...)
echo_window_s = 3          # micrófono repetido del audio del sistema dentro de ±N s se descarta
echo_prefilter = true      # descartar eco acústico puro del micrófono antes de transcribir
mic_mode = "meetings"      # "meetings": micrófono solo en reuniones; "always": siempre
# Reunión = una de estas apps usa el micrófono, o un navegador lo usa con una ventana
# cuyo título encaja con meeting_title_patterns (Meet, Zoom, Teams web...).
meeting_apps = ["teams", "zoom", "webex", "skype", "slack", "discord"]
meeting_grace_s = 20       # el micrófono sigue abierto N s tras acabar la reunión
keep_raw_audio = false     # conservar el audio (WAV) tras transcribirlo
raw_audio_days = 7         # días que se conserva el audio si keep_raw_audio = true
silence_rms = 0.003        # nivel por debajo del cual se considera silencio
mic_noise_factor = 3.0     # micrófono: sonido = nivel por encima de N veces el ruido de fondo
max_chunk_s = 30           # duración máxima de cada trozo que se transcribe
silence_gap_s = 1.0        # silencio que cierra un trozo
worker_idle_exit_s = 300   # el transcriptor libera memoria tras este tiempo sin trabajo
worker_stall_s = 300       # reiniciar el transcriptor si no progresa durante estos segundos
max_spool_mb = 500         # límite de disco para trozos pendientes en audio_spool (MB)
attribute_process = true   # detectar qué aplicación emitía el sonido
loopback_mode = "all"      # "all" (todo), "exclude" (excluir apps) o "include" (solo estas apps)
loopback_processes = []    # procesos para exclude/include (ej. ["League of Legends.exe"])
excerpt_chars = 300        # longitud de los extractos en get_pending

[speakers]
enabled = true                        # extraer vectores de voz e identificar personas (local)
model = "wespeaker-resnet34-lm"       # descárgalo con `memorylog speakers download-model`
threshold = 0.55                      # similitud coseno mínima (0.1-0.99) para identificar una voz
min_segment_s = 0.8                   # duración mínima (s) de un segmento para generar su vector
cluster_unknown = true                # agrupar voces sin identificar en llamadas (Voz 1, Voz 2…)
cluster_threshold = 0.58              # similitud mínima para agrupar una voz desconocida
self_name = "Tú"                      # etiqueta para tu micrófono en transcripciones de llamadas
clip_cache_hours = 48                 # horas de caché de clips para escuchar voces (0 = off)
clip_cache_max_mb = 50                # tope en disco para la caché de clips de voz (MB)
clip_max_s = 5.0                      # duración máxima de cada clip de vista previa (s)

[semantic]
enabled = true                        # búsqueda por significado usando vectores locales (ONNX)
model = "multilingual-e5-small"       # descárgalo con `memorylog search download-model`
min_score = 0.35                      # similitud coseno mínima (0.05-0.95) por resultado
auto_index_min = 30                   # indexa lo nuevo en segundo plano cada N min (0 = no)

[ocr]
enabled = true             # texto de las capturas nuevas (OCR de Windows, local)
language = "auto"          # "auto" (idioma de tu perfil) o un código como "es-ES"
similarity = 0.9           # parecido (0-1) a partir del cual no se guarda el texto repetido
max_chars = 20000

[ui]
always_on = true           # la interfaz arranca con el colector y no se cierra por inactividad
port = 80                  # 80 = http://memorylog.localhost sin puerto; 0 = puerto libre aleatorio
host_name = "memorylog.localhost"  # *.localhost sin admin; otro nombre: «memorylog ui-hosts»
idle_exit_min = 30         # si always_on = false: se cierra tras estos minutos sin uso

[storage]
# data_dir = "D:/memorylog"   # por defecto %LOCALAPPDATA%/memorylog
"""


def ensure_default_config(path: Path) -> bool:
    """Write the commented default config if missing. Returns True if created."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")
    return True


def load_settings(path: Path | None = None, *, create: bool = True) -> Settings:
    path = path or default_config_path()
    if create:
        ensure_default_config(path)

    class _FileSettings(Settings):
        model_config = SettingsConfigDict(extra="forbid", toml_file=path)

    return _FileSettings()


def summarise_config_error(exc: Exception) -> str:
    """Short Spanish description for the tray (never logged: it may quote values)."""
    if isinstance(exc, ValidationError):
        err = exc.errors()[0]
        where = ".".join(str(p) for p in err.get("loc", ()))
        return f"{where}: {err.get('msg', 'valor no válido')}"
    if isinstance(exc, tomllib.TOMLDecodeError):
        return "sintaxis TOML no válida"
    return type(exc).__name__
