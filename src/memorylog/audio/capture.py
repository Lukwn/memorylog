"""Audio capture: WASAPI sources and the per-source pipeline feeding the spool."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from memorylog.audio.attribution import Attribution, PeakSampler
from memorylog.audio.chunker import Chunk, Chunker
from memorylog.audio.echo import SystemAudioBuffer, is_acoustic_echo
from memorylog.audio.resample import Resampler, to_mono
from memorylog.audio.spool import ChunkMeta, Spool, make_key
from memorylog.config import AudioConfig
from memorylog.logging_setup import describe_error
from memorylog.timeutil import now_ms

log = logging.getLogger(__name__)

_READ_TIMEOUT_S = 0.5
_MULTI_READ_TIMEOUT_S = 0.1
_MAX_DRAIN_PACKETS = 64
_DEVICE_CHECK_MS = 5000
_ATTRIBUTION_MS = 1000


class AudioSource(Protocol):
    rate: int

    def read(self, timeout: float) -> tuple[np.ndarray, int] | None:
        """Mono float32 samples at `rate` and the capture time (ms) of the last one."""
        ...

    def close(self) -> None: ...


class DeviceChanged(Exception):
    pass


# PortAudio keeps global state and is not safe to initialise, terminate or open
# streams from several threads at once (it crashed the daemon with an access
# violation). All PortAudio lifecycle calls go through this lock, and a single
# capture thread owns the one PyAudio instance (see run_capture).
_PA_LOCK = threading.Lock()


class PortAudioHost:
    """The process-wide PyAudio instance. Re-created to refresh the device list."""

    def __init__(self) -> None:
        import pyaudiowpatch as pa

        self.pa_mod = pa
        with _PA_LOCK:
            self.pa = pa.PyAudio()

    def open(self, kind: str) -> WasapiSource:
        with _PA_LOCK:
            return WasapiSource(self, kind)

    def terminate(self) -> None:
        with _PA_LOCK:
            self.pa.terminate()


class WasapiSource:
    """Loopback of the default output device ("system") or the default microphone ("mic").

    Only a stream on the shared host: closing it never terminates PortAudio.
    """

    def __init__(self, host: PortAudioHost, kind: str) -> None:
        pa, p = host.pa_mod, host.pa
        self._pa_mod = pa
        if kind == "system":
            info = p.get_default_wasapi_loopback()
        else:
            wasapi = p.get_host_api_info_by_type(pa.paWASAPI)
            info = p.get_device_info_by_index(wasapi["defaultInputDevice"])
        self.rate = int(info["defaultSampleRate"])
        self._channels = max(1, int(info["maxInputChannels"]))
        self._queue: queue.Queue[tuple[bytes, int]] = queue.Queue(maxsize=600)
        self._stream = p.open(
            format=pa.paFloat32,
            channels=self._channels,
            rate=self.rate,
            input=True,
            input_device_index=info["index"],
            frames_per_buffer=self.rate // 10,
            stream_callback=self._callback,
        )

    def _callback(self, in_data, frame_count, time_info, status):
        try:
            self._queue.put_nowait((in_data, now_ms()))
        except queue.Full:
            pass
        return (None, self._pa_mod.paContinue)

    def read(self, timeout: float) -> tuple[np.ndarray, int] | None:
        try:
            data, ts = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
        return to_mono(np.frombuffer(data, dtype=np.float32), self._channels), ts

    def read_nowait(self) -> tuple[np.ndarray, int] | None:
        """Non-blocking read to drain backlogged packets in one capture step."""
        try:
            data, ts = self._queue.get_nowait()
        except queue.Empty:
            return None
        return to_mono(np.frombuffer(data, dtype=np.float32), self._channels), ts

    def close(self) -> None:
        with _PA_LOCK:
            self._stream.stop_stream()
            self._stream.close()


_E_RENDER, _E_CAPTURE, _E_MULTIMEDIA = 0, 1, 1
_enumerators = threading.local()


def default_device_id(kind: str) -> str | None:
    """Id of the current default endpoint, to detect headset/speaker switches.

    Uses a per-thread IMMDeviceEnumerator (COM objects are apartment-bound);
    this costs ~1.5 ms versus ~30 ms for pycaw's GetSpeakers(), which also
    reads every device property.
    """
    enum = getattr(_enumerators, "enum", None)
    if enum is None:
        from pycaw.pycaw import AudioUtilities

        enum = _enumerators.enum = AudioUtilities.GetDeviceEnumerator()
    flow = _E_RENDER if kind == "system" else _E_CAPTURE
    try:
        return enum.GetDefaultAudioEndpoint(flow, _E_MULTIMEDIA).GetId()
    except OSError:  # no device of that kind
        return None


class AudioPipeline:
    """Reads one source, gates and chunks it, labels chunks and writes them to the spool."""

    def __init__(
        self,
        kind: str,
        cfg: AudioConfig,
        spool: Spool,
        source_factory: Callable[[str], AudioSource] | None,
        allowed: Callable[[], bool],
        attribution: Attribution | None = None,
        sampler_factory: Callable[[], PeakSampler] | None = None,
        device_id: Callable[[str], str | None] | None = None,
        clock: Callable[[], int] = now_ms,
        store_process: bool = True,
        flush_on_release: Callable[[], bool] | None = None,
        echo_buffer: SystemAudioBuffer | None = None,
        source_opener: Callable[[Callable[[str], AudioSource]], AudioSource] | None = None,
        target_id: Callable[[], object] | None = None,
    ) -> None:
        self.kind = kind
        self._cfg = cfg
        self._spool = spool
        self._source_factory = source_factory
        self._allowed = allowed
        self._attribution = attribution
        self._sampler_factory = sampler_factory
        self._device_id = device_id
        self._clock = clock
        self._store_process = store_process
        self._flush_on_release = flush_on_release
        self._echo_buffer = echo_buffer
        self._source_opener = source_opener
        self._target_id = target_id
        self._source: AudioSource | None = None
        self._sampler: PeakSampler | None = None
        self._resampler: Resampler | None = None
        self._device: str | None = None
        self._target: object = None
        self._last_device_check = 0
        self._last_attribution = 0
        self.chunker = self._new_chunker()
        self.written = 0
        self.dropped_excluded = 0
        self.dropped_echo = 0

    def _new_chunker(self) -> Chunker:
        c = self._cfg
        return Chunker(
            c.silence_rms,
            c.max_chunk_s,
            c.silence_gap_s,
            adaptive=self.kind == "mic",
            noise_factor=c.mic_noise_factor,
            highpass=self.kind == "mic",
        )

    @property
    def opened(self) -> bool:
        return self._source is not None

    def default_device(self) -> str | None:
        """Id of the current default endpoint for this source (None if unknown)."""
        if self._device_id is None:
            return None
        try:
            return self._device_id(self.kind)
        except Exception:
            return None

    def open(self, source_factory: Callable[[str], AudioSource] | None = None) -> None:
        factory = source_factory or self._source_factory
        if self._source_opener is not None:
            fallback = factory or (lambda _k: self._raise_no_factory())
            self._source = self._source_opener(fallback)
        else:
            if factory is None:
                raise RuntimeError("no audio source factory")
            self._source = factory(self.kind)
        self._resampler = Resampler(self._source.rate)
        self.chunker = self._new_chunker()
        if self._sampler_factory is not None and self._sampler is None:
            self._sampler = self._sampler_factory()
        self._device = self._device_id(self.kind) if self._device_id else None
        self._target = self._target_id() if self._target_id is not None else None
        self._last_device_check = self._clock()
        log.info("audio source %s opened at %d Hz", self.kind, self._source.rate)

    @staticmethod
    def _raise_no_factory() -> AudioSource:
        raise RuntimeError("no audio source factory")

    def allowed(self) -> bool:
        return self._allowed()

    def should_flush_on_release(self, peers_allowed: dict[str, bool] | None = None) -> bool:
        """Flush buffered mic speech when a meeting ends, but drop when paused or locked."""
        if self._flush_on_release is not None:
            return bool(self._flush_on_release())
        return self.kind == "mic" and bool(peers_allowed and peers_allowed.get("system"))

    def release(self, *, flush: bool = False) -> None:
        """Close the device when capture stops (pause, lock, or meeting end).

        On pause/lock (`flush=False`), buffered audio is dropped per privacy rules.
        On meeting end (`flush=True`), trailing speech is flushed before closing.
        """
        if flush:
            chunk = self.chunker.flush()
            if chunk is not None:
                self._emit(chunk)
        self.chunker.reset()
        if self.kind == "system" and self._echo_buffer is not None:
            self._echo_buffer.clear()
        self._close_source()

    def close(self) -> None:
        chunk = self.chunker.flush()
        if chunk is not None and self._allowed():
            self._emit(chunk)
        self._close_source()

    def _close_source(self) -> None:
        if self._source is not None:
            try:
                self._source.close()
            except Exception as exc:
                log.warning("closing audio source failed: %s", describe_error(exc))
            self._source = None

    def step(self, timeout: float = _READ_TIMEOUT_S) -> None:
        """One read iteration. Raises DeviceChanged when the default device switches."""
        assert self._source is not None and self._resampler is not None
        item = self._source.read(timeout)
        items = [item] if item is not None else []
        read_nowait = getattr(self._source, "read_nowait", None)
        if read_nowait is not None:
            while len(items) < _MAX_DRAIN_PACKETS:
                extra = read_nowait()
                if extra is None:
                    break
                items.append(extra)
        now = self._clock()
        if not self._allowed():
            self.chunker.reset()
            return
        if items:
            for mono, ts in items:
                resampled = self._resampler.process(mono)
                if self.kind == "system" and self._echo_buffer is not None:
                    self._echo_buffer.push(resampled, ts)
                for chunk in self.chunker.feed(resampled, ts):
                    self._emit(chunk)
        elif now - self.chunker.last_loud_ts > self._cfg.silence_gap_s * 1000:
            # WASAPI loopback delivers no packets when nothing plays: close the chunk here.
            chunk = self.chunker.flush()
            if chunk is not None:
                self._emit(chunk)
        self._sample_attribution(now)
        if (
            self._device_id or self._target_id
        ) and now - self._last_device_check >= _DEVICE_CHECK_MS:
            self._last_device_check = now
            if self._device_id and self._device_id(self.kind) != self._device:
                raise DeviceChanged
            if self._target_id is not None and self._target_id() != self._target:
                raise DeviceChanged

    def _sample_attribution(self, now: int) -> None:
        if self._attribution is None or self._sampler is None:
            return
        if now - self._last_attribution < _ATTRIBUTION_MS:
            return
        if now - self.chunker.last_loud_ts > 2000:
            return
        self._last_attribution = now
        try:
            self._attribution.observe(now, self._sampler.sounding_processes())
        except Exception as exc:
            log.debug("attribution sample failed: %s", describe_error(exc))

    def _emit(self, chunk: Chunk) -> None:
        if (
            self.kind == "mic"
            and self._echo_buffer is not None
            and getattr(self._cfg, "echo_prefilter", True)
        ):
            pre_pad_ms = 150
            sys_ref = self._echo_buffer.slice(chunk.start_ts - pre_pad_ms, chunk.end_ts)
            if is_acoustic_echo(chunk.samples, sys_ref, pre_pad_ms=float(pre_pad_ms)):
                self.dropped_echo += 1
                log.info("mic audio chunk dropped: acoustic echo of system audio")
                return
        process, excluded = None, False
        if self._attribution is not None:
            process, excluded = self._attribution.resolve(chunk.start_ts, chunk.end_ts)
        if excluded:
            self.dropped_excluded += 1
            log.info("audio chunk dropped: an excluded application was playing")
            return
        if not self._store_process:
            process = None
        meta = ChunkMeta(
            key=make_key(self.kind, chunk.start_ts),
            start_ts=chunk.start_ts,
            end_ts=chunk.end_ts,
            source=self.kind,
            source_process=process,
        )
        self._spool.write_chunk(meta, chunk.samples)
        self.written += 1


def _audio_error(exc: BaseException) -> str:
    """describe_error plus PortAudio's numeric error code (no text, no device names)."""
    code = exc.args[0] if isinstance(exc, OSError) and exc.args else None
    return describe_error(exc) + (f" code={code}" if isinstance(code, int) else "")


class _StaleHost(Exception):
    """PortAudio's device list is outdated: re-create the host."""


_STALE_AFTER_FAILURES = 3
_REFRESH_WAIT_MIN_S = 60.0
_REFRESH_WAIT_MAX_S = 600.0


def run_capture(
    pipelines: list[AudioPipeline],
    stop: threading.Event,
    host_factory: Callable[[], PortAudioHost] = PortAudioHost,
    com_init: bool = True,
) -> None:
    """Thread body: the only thread that touches PortAudio.

    Opens every source on one shared host and reads them in turn. A source that
    fails to open (e.g. the microphone) is retried with backoff without
    disturbing the others. Re-creating the host is the only way to refresh
    PortAudio's device list; it happens when the default device changes while
    capturing, before opening a source whose default device changed while it
    was released (pause, lock, outside a meeting), and when opening keeps
    failing. Those refreshes are spaced out (1 min, doubling to 10 min) so a
    device that is really unavailable does not keep interrupting the others.
    """
    if com_init:
        import comtypes

        comtypes.CoInitialize()
    host_backoff = 1.0
    refresh_wait = _REFRESH_WAIT_MIN_S
    refresh_after = 0.0
    while not stop.is_set():
        host = None
        retry_at = {p.kind: 0.0 for p in pipelines}
        backoff = {p.kind: 1.0 for p in pipelines}
        failures = {p.kind: 0 for p in pipelines}
        try:
            host = host_factory()
            host_backoff = 1.0
            host_devices = {p.kind: p.default_device() for p in pipelines}
            while not stop.is_set():
                # A source that may not record now (paused, locked, or the mic
                # outside a meeting) is released instead of read and discarded,
                # so nothing (not even Windows' mic indicator) stays on.
                allowed = {p.kind: p.allowed() for p in pipelines}
                for p in pipelines:
                    if p.opened and not allowed[p.kind]:
                        p.release(flush=p.should_flush_on_release(allowed))
                        log.info("audio %s released", p.kind)
                now = time.monotonic()
                for p in pipelines:
                    if p.opened or not allowed[p.kind] or now < retry_at[p.kind]:
                        continue
                    # The default device changed while this source was released
                    # (e.g. docked while locked): the host's list still points to
                    # the old device and opening would silently record it.
                    current = p.default_device()
                    if current is not None and current != host_devices[p.kind]:
                        raise DeviceChanged
                    try:
                        p.open(host.open)
                        backoff[p.kind] = 1.0
                        failures[p.kind] = 0
                        if all(q.opened for q in pipelines if allowed[q.kind]):
                            refresh_wait = _REFRESH_WAIT_MIN_S
                    except Exception as exc:
                        log.warning("audio %s open failed: %s", p.kind, _audio_error(exc))
                        failures[p.kind] += 1
                        retry_at[p.kind] = now + backoff[p.kind]
                        backoff[p.kind] = min(backoff[p.kind] * 2, 60.0)
                        changed = p.default_device() != host_devices[p.kind]
                        if (changed or failures[p.kind] >= _STALE_AFTER_FAILURES) and (
                            now >= refresh_after
                        ):
                            refresh_after = now + refresh_wait
                            refresh_wait = min(refresh_wait * 2, _REFRESH_WAIT_MAX_S)
                            raise _StaleHost from exc
                active = [p for p in pipelines if p.opened]
                if not active:
                    stop.wait(0.5)
                    continue
                step_timeout = (
                    _READ_TIMEOUT_S
                    if len(active) == 1
                    else min(_MULTI_READ_TIMEOUT_S, _READ_TIMEOUT_S / len(active))
                )
                for p in active:
                    try:
                        p.step(step_timeout)
                    except DeviceChanged:
                        raise
                    except Exception as exc:
                        log.warning("audio %s capture error: %s", p.kind, _audio_error(exc))
                        p.close()
                        retry_at[p.kind] = time.monotonic() + backoff[p.kind]
                        backoff[p.kind] = min(backoff[p.kind] * 2, 60.0)
        except DeviceChanged:
            log.info("default audio device changed, reopening audio sources")
        except _StaleHost:
            log.info("audio device list refreshed after an open failure")
        except Exception as exc:
            log.warning("audio host error: %s", _audio_error(exc))
            stop.wait(host_backoff)
            host_backoff = min(host_backoff * 2, 60.0)
        finally:
            for p in pipelines:
                p.close()
            if host is not None:
                try:
                    host.terminate()
                except Exception as exc:
                    log.warning("audio host terminate failed: %s", _audio_error(exc))
