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
from memorylog.audio.echo import SystemAudioBuffer
from memorylog.audio.ingest import ingest_results
from memorylog.audio.power import PowerStatus, get_power_status
from memorylog.audio.process_loopback import SystemLoopbackController
from memorylog.audio.spool import Spool
from memorylog.collector.exclusions import ExclusionMatcher
from memorylog.config import Settings
from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

_SUPERVISE_S = 2.0
_WORKER_RETRY_S = 60.0
_WORKER_BUSY_RETRY_S = 5.0
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
_CREATE_NO_WINDOW = 0x08000000


class _WorkerJob:
    """Windows Job Object that kills the worker if the daemon dies unexpectedly."""

    def __init__(self) -> None:
        self._handle = None
        if sys.platform != "win32":
            return
        try:
            import win32job

            handle = win32job.CreateJobObject(None, "")
            info = win32job.QueryInformationJobObject(
                handle, win32job.JobObjectExtendedLimitInformation
            )
            info["BasicLimitInformation"]["LimitFlags"] |= (
                win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            )
            win32job.SetInformationJobObject(
                handle, win32job.JobObjectExtendedLimitInformation, info
            )
            self._handle = handle
        except Exception as exc:
            log.debug("could not create worker job object: %s", describe_error(exc))

    def assign(self, proc: subprocess.Popen) -> None:
        if self._handle is None:
            return
        proc_handle = getattr(proc, "_handle", None)
        if proc_handle is None:
            return
        try:
            import win32job

            win32job.AssignProcessToJobObject(self._handle, int(proc_handle))
        except Exception as exc:
            log.debug("could not assign worker to job object: %s", describe_error(exc))

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.Close()
            except Exception:
                pass
            self._handle = None


class AudioService:
    def __init__(
        self,
        settings: Settings,
        store,
        config_path: Path,
        allowed: Callable[[str], bool],
        notify: Callable[[str], None] = lambda _msg: None,
        on_status: Callable[[str], None] = lambda _status: None,
        *,
        power_status_fn: Callable[[], PowerStatus] = get_power_status,
        spawn_worker_fn: Callable[..., subprocess.Popen] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.cfg = settings.audio
        self.store = store
        self.config_path = config_path
        self.allowed = allowed
        self.notify = notify
        self.on_status = on_status
        self._power_status_fn = power_status_fn
        self._spawn_worker_fn = spawn_worker_fn or spawn_worker
        self._clock = clock
        self.spool = Spool(settings.paths.audio_spool)
        self.pipelines: list[AudioPipeline] = []
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._worker: subprocess.Popen | None = None
        self._worker_threads: int | None = None
        self._worker_started_at = 0.0
        self._worker_retry_at = 0.0
        self._reconfigure_after_key: str | None = None
        self._watchdog_key: str | None = None
        self._watchdog_pending = 0
        self._watchdog_since = 0.0
        self._echo_buffer: SystemAudioBuffer | None = None
        self._job: _WorkerJob | None = None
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
        self.spool.cleanup_tmp()
        matcher = ExclusionMatcher(self.settings.exclusions)
        if (
            self.cfg.capture_system
            and self.cfg.capture_mic
            and getattr(self.cfg, "echo_prefilter", True)
        ):
            self._echo_buffer = SystemAudioBuffer()
        if self.cfg.capture_system:
            # Always monitor sounding processes when process exclusions are configured,
            # even if attribute_process=False (so excluded chunks still never hit disk).
            need_attribution = self.cfg.attribute_process or bool(
                self.settings.exclusions.processes
            )
            attribution = Attribution(matcher) if need_attribution else None
            loopback_mode = getattr(self.cfg, "loopback_mode", "all")
            loopback_procs = list(getattr(self.cfg, "loopback_processes", []) or [])
            ctrl = (
                SystemLoopbackController(loopback_mode, loopback_procs)
                if loopback_mode != "all" and loopback_procs
                else None
            )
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
                    store_process=self.cfg.attribute_process,
                    flush_on_release=lambda: False,
                    echo_buffer=self._echo_buffer,
                    source_opener=ctrl.open_source if ctrl is not None else None,
                    target_id=ctrl.target_key if ctrl is not None else None,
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
                    # Flush trailing mic speech when a meeting ends (system still allowed),
                    # but drop buffered audio on pause/lock (system disallowed).
                    flush_on_release=lambda: self.allowed("system"),
                    echo_buffer=self._echo_buffer,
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
        if self.store is not None:
            try:
                spk = self.settings.speakers
                ingest_results(
                    self.store,
                    self.spool,
                    self._archive_dir(),
                    self._echo_ms,
                    self.cfg.min_confidence,
                    speakers_enabled=spk.enabled,
                    speaker_threshold=spk.threshold,
                    clips_dir=self.settings.paths.voice_clips,
                    clip_cache_hours=spk.clip_cache_hours,
                    clip_cache_max_mb=spk.clip_cache_max_mb,
                    clip_max_s=spk.clip_max_s,
                )
            except Exception as exc:
                log.warning("final audio ingest failed: %s", describe_error(exc))
        self._terminate_worker()
        if self._job is not None:
            self._job.close()
            self._job = None

    def _archive_dir(self) -> Path | None:
        return self.settings.paths.audio_archive if self.cfg.keep_raw_audio else None

    def _set_status(self, status: str) -> None:
        if status != self.status:
            self.status = status
            self.on_status(status)

    def _safe_power_status(self) -> PowerStatus:
        try:
            return self._power_status_fn()
        except Exception:
            return PowerStatus(on_ac=True, battery_pct=None, battery_saver=False)

    def _power_policy(self, power: PowerStatus) -> tuple[bool, int, str | None]:
        mode = getattr(self.cfg, "battery_mode", "throttle")
        bat_threads = max(1, int(getattr(self.cfg, "battery_cpu_threads", 2)))
        if power.battery_saver and mode != "full":
            return False, 0, "en pausa (ahorro)"
        if not power.on_ac:
            if mode == "pause":
                return False, 0, "en pausa (batería)"
            if mode == "throttle":
                return True, min(self.cfg.cpu_threads, bat_threads), None
        return True, self.cfg.cpu_threads, None

    def _terminate_worker(self) -> None:
        if self._worker is not None and self._worker.poll() is None:
            self._worker.terminate()
            try:
                self._worker.wait(5)
            except subprocess.TimeoutExpired:
                self._worker.kill()
        self._worker = None
        self._worker_threads = None
        self._reconfigure_after_key = None
        self._watchdog_key = None

    def _reap_worker(self, now: float) -> None:
        if self._worker is None:
            return
        code = self._worker.poll()
        if code is None:
            return
        self._worker = None
        self._worker_threads = None
        self._reconfigure_after_key = None
        self._watchdog_key = None
        if code != 0:
            log.warning("audio worker exited with code %d", code)
            self._worker_retry_at = now + _WORKER_RETRY_S
        elif now - self._worker_started_at < _SUPERVISE_S:
            # Exited cleanly almost immediately (e.g. another worker holds the mutex).
            self._worker_retry_at = now + _WORKER_BUSY_RETRY_S

    def _supervise_once(self) -> None:
        results_before = len(self.spool.result_keys())
        if self.store is not None:
            spk = self.settings.speakers
            ingest_results(
                self.store,
                self.spool,
                self._archive_dir(),
                self._echo_ms,
                self.cfg.min_confidence,
                speakers_enabled=spk.enabled,
                speaker_threshold=spk.threshold,
                clips_dir=self.settings.paths.voice_clips,
                clip_cache_hours=spk.clip_cache_hours,
                clip_cache_max_mb=spk.clip_cache_max_mb,
                clip_max_s=spk.clip_max_s,
            )
        max_spool_mb = int(getattr(self.cfg, "max_spool_mb", 500))
        if max_spool_mb > 0:
            self.spool.enforce_cap(max_spool_mb)

        now = self._clock()
        self._reap_worker(now)
        pending_keys = self.spool.pending_keys()
        pending = len(pending_keys)
        oldest_key = pending_keys[0] if pending_keys else None

        # Progress watchdog: restart a live worker that makes zero progress for worker_stall_s.
        if self._worker is not None and pending > 0:
            progressed = (
                results_before > 0
                or self._watchdog_key is None
                or oldest_key != self._watchdog_key
                or pending < self._watchdog_pending
            )
            if progressed:
                self._watchdog_key = oldest_key
                self._watchdog_pending = pending
                self._watchdog_since = now
            else:
                stall_s = int(getattr(self.cfg, "worker_stall_s", 300))
                if stall_s > 0 and now - self._watchdog_since >= stall_s:
                    log.warning(
                        "audio worker stalled for %ds with %d pending chunks; restarting",
                        int(now - self._watchdog_since),
                        pending,
                    )
                    self._terminate_worker()
                    self._worker_retry_at = 0.0
                    self._watchdog_since = now
        else:
            self._watchdog_key = None
            self._watchdog_pending = pending
            self._watchdog_since = now

        power = self._safe_power_status()
        allow_worker, target_threads, pause_status = self._power_policy(power)
        cpu_affinity = getattr(self.cfg, "cpu_affinity", "auto")

        if not allow_worker:
            self._reconfigure_after_key = None
            if self._worker is not None and pending == 0:
                self._terminate_worker()
            assert pause_status is not None
            self._set_status(f"{pause_status} · {pending} pendientes" if pending else pause_status)
            return

        if self._worker is not None and self._worker_threads != target_threads:
            if pending == 0:
                self._terminate_worker()
            elif self._reconfigure_after_key is None:
                # Let the current chunk finish before restarting with the new thread count.
                self._reconfigure_after_key = oldest_key
            elif oldest_key != self._reconfigure_after_key or results_before > 0:
                self._terminate_worker()
        else:
            self._reconfigure_after_key = None

        if pending:
            self._ensure_worker(target_threads, cpu_affinity)
        self._set_status(f"{pending} pendientes" if pending else "activo")

    def _supervise(self) -> None:
        while not self._stop.wait(_SUPERVISE_S):
            try:
                self._supervise_once()
            except Exception as exc:
                log.error("audio supervisor error: %s", describe_error(exc))

    def _ensure_worker(
        self, cpu_threads: int | None = None, cpu_affinity: str | None = None
    ) -> None:
        now = self._clock()
        self._reap_worker(now)
        if self._worker is not None or now < self._worker_retry_at:
            return
        if self._job is None:
            self._job = _WorkerJob()
        threads = cpu_threads if cpu_threads is not None else self.cfg.cpu_threads
        affinity = cpu_affinity or getattr(self.cfg, "cpu_affinity", "auto")
        self._worker = self._spawn_worker_fn(
            self.config_path, cpu_threads=threads, cpu_affinity=affinity
        )
        self._worker_threads = threads
        self._worker_started_at = now
        self._watchdog_since = now
        self._job.assign(self._worker)
        log.info("audio worker started (%d threads)", threads)


def spawn_worker(
    config_path: Path,
    *,
    cpu_threads: int | None = None,
    cpu_affinity: str | None = None,
) -> subprocess.Popen:
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    if cpu_threads is not None:
        env["MEMORYLOG_CPU_THREADS"] = str(cpu_threads)
    if cpu_affinity and cpu_affinity != "auto":
        env["MEMORYLOG_CPU_AFFINITY"] = cpu_affinity
    else:
        env.pop("MEMORYLOG_CPU_AFFINITY", None)
    return subprocess.Popen(
        [sys.executable, "-m", "memorylog", "--config", str(config_path), "audio-worker"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        creationflags=_BELOW_NORMAL_PRIORITY_CLASS | _CREATE_NO_WINDOW,
    )
