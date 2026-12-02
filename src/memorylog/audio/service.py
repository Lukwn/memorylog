"""Daemon-side audio orchestration: capture threads, worker supervision and ingest."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from memorylog.audio import models
from memorylog.audio.attribution import Attribution, PycawSampler
from memorylog.audio.capture import AudioPipeline, default_device_id, run_capture
from memorylog.audio.ingest import ingest_results
from memorylog.audio.spool import Spool
from memorylog.collector.exclusions import ExclusionMatcher
from memorylog.config import Settings
from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

_SUPERVISE_S = 2.0
_WORKER_RETRY_S = 60.0
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
_CREATE_NO_WINDOW = 0x08000000


class AudioService:
    def __init__(
        self,
        settings: Settings,
        store,
        config_path: Path,
        allowed: Callable[[str], bool],
        notify: Callable[[str], None] = lambda _msg: None,
        on_status: Callable[[str], None] = lambda _status: None,
    ) -> None:
        self.settings = settings
        self.cfg = settings.audio
        self.store = store
        self.config_path = config_path
        self.allowed = allowed
        self.notify = notify
        self.on_status = on_status
        self.spool = Spool(settings.paths.audio_spool)
        self.pipelines: list[AudioPipeline] = []
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._worker: subprocess.Popen | None = None
        self._worker_failed_at = 0.0
        self.status = "desactivado"
        self._echo_ms = round(self.cfg.echo_window_s * 1000)

    def start(self) -> None:
        if not self.cfg.enabled or not (self.cfg.capture_system or self.cfg.capture_mic):
            self._set_status("desactivado")
            return
        if not models.is_present(self.settings.paths.models, self.cfg.model):
            log.warning("audio disabled: model files missing")
            self._set_status("sin modelo")
            self.notify(
                "Audio desactivado: falta el modelo de transcripción. "
                "Ejecuta `memorylog audio download-model`."
            )
            return
        matcher = ExclusionMatcher(self.settings.exclusions)
        if self.cfg.capture_system:
            attribution = Attribution(matcher) if self.cfg.attribute_process else None
            self.pipelines.append(
                AudioPipeline(
                    "system",
                    self.cfg,
                    self.spool,
                    None,  # sources are opened on the shared PortAudio host by run_capture
                    lambda: self.allowed("system"),
                    attribution=attribution,
                    sampler_factory=PycawSampler if attribution else None,
                    device_id=default_device_id,
                )
            )
        if self.cfg.capture_mic:
            self.pipelines.append(
                AudioPipeline(
                    "mic",
                    self.cfg,
                    self.spool,
                    None,
                    lambda: self.allowed("mic"),
                    device_id=default_device_id,
                )
            )
        # One thread owns PortAudio for every source (it is not thread-safe).
        t = threading.Thread(
            target=run_capture, args=(self.pipelines, self._stop), name="audio-capture", daemon=True
        )
        t.start()
        self._threads.append(t)
        t = threading.Thread(target=self._supervise, name="audio-supervisor", daemon=True)
        t.start()
        self._threads.append(t)
        self._set_status("activo")
        log.info("audio service started (%s)", ", ".join(p.kind for p in self.pipelines))

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5)
        try:
            ingest_results(
                self.store, self.spool, self._archive_dir(), self._echo_ms, self.cfg.min_confidence
            )
        except Exception as exc:
            log.warning("final audio ingest failed: %s", describe_error(exc))
        if self._worker is not None and self._worker.poll() is None:
            self._worker.terminate()
            try:
                self._worker.wait(5)
            except subprocess.TimeoutExpired:
                self._worker.kill()

    def _archive_dir(self) -> Path | None:
        return self.settings.paths.audio_archive if self.cfg.keep_raw_audio else None

    def _set_status(self, status: str) -> None:
        if status != self.status:
            self.status = status
            self.on_status(status)

    def _supervise(self) -> None:
        while not self._stop.wait(_SUPERVISE_S):
            try:
                ingest_results(
                    self.store,
                    self.spool,
                    self._archive_dir(),
                    self._echo_ms,
                    self.cfg.min_confidence,
                )
                pending = self.spool.pending_count()
                if pending:
                    self._ensure_worker()
                self._set_status(f"{pending} pendientes" if pending else "activo")
            except Exception as exc:
                log.error("audio supervisor error: %s", describe_error(exc))

    def _ensure_worker(self) -> None:
        if self._worker is not None:
            code = self._worker.poll()
            if code is None:
                return
            self._worker = None
            if code != 0:
                log.warning("audio worker exited with code %d", code)
                self._worker_failed_at = time.monotonic()
        if time.monotonic() - self._worker_failed_at < _WORKER_RETRY_S:
            return
        self._worker = spawn_worker(self.config_path)
        log.info("audio worker started")


def spawn_worker(config_path: Path) -> subprocess.Popen:
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    return subprocess.Popen(
        [sys.executable, "-m", "memorylog", "--config", str(config_path), "audio-worker"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        creationflags=_BELOW_NORMAL_PRIORITY_CLASS | _CREATE_NO_WINDOW,
    )
