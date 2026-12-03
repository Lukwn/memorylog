import threading
import time

import numpy as np
import pytest
from conftest import T0

from memorylog.audio.attribution import Attribution
from memorylog.audio.capture import AudioPipeline, DeviceChanged, run_capture
from memorylog.audio.chunker import Chunker
from memorylog.audio.resample import Resampler, to_mono
from memorylog.audio.spool import Spool
from memorylog.collector.exclusions import ExclusionMatcher
from memorylog.config import AudioConfig, ExclusionConfig
from memorylog.timeutil import now_ms

SR = 16_000


def tone(freq, seconds, rate, amp=0.3):
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def dominant_freq(x, rate):
    spectrum = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    return np.fft.rfftfreq(x.size, 1 / rate)[np.argmax(spectrum)]


@pytest.mark.parametrize("rate", [48_000, 44_100, 16_000])
def test_resampler_keeps_frequency_and_length_across_blocks(rate):
    x = tone(1000, 2.0, rate)
    r = Resampler(rate)
    out = np.concatenate([r.process(b) for b in np.array_split(x, 37)])
    assert abs(out.size - 2.0 * SR) <= 2
    assert abs(dominant_freq(out[SR // 2 :], SR) - 1000) < 20


def test_resampler_attenuates_above_nyquist():
    r = Resampler(48_000)
    out = r.process(tone(12_000, 1.0, 48_000))
    assert np.sqrt(np.mean(out[1000:] ** 2)) < 0.02  # 0.3 amplitude tone mostly removed


def test_to_mono():
    stereo = np.array([1.0, 0.0, 0.5, 0.5], dtype=np.float32)
    assert to_mono(stereo, 2).tolist() == [0.5, 0.5]


def feed_all(chunker, signal, start_ts=T0, block=1600):
    chunks = []
    ts = start_ts
    for i in range(0, signal.size, block):
        b = signal[i : i + block]
        ts += b.size * 1000 // SR
        chunks += chunker.feed(b, ts)
    return chunks


def test_chunker_cuts_at_silence_and_keeps_timestamps():
    silence = np.zeros(SR, dtype=np.float32)
    signal = np.concatenate(
        [silence, tone(440, 3, SR), silence, silence, silence, tone(440, 2, SR)]
    )
    chunker = Chunker(silence_rms=0.01, max_chunk_s=30, silence_gap_s=1.0)
    chunks = feed_all(chunker, signal) + [c for c in [chunker.flush()] if c]
    assert len(chunks) == 2
    first, second = chunks
    # Includes 150 ms leading pre-roll before voice onset.
    assert abs(first.start_ts - (T0 + 850)) <= 40
    assert 3.0 <= first.duration_s <= 3.6
    assert abs(second.start_ts - (T0 + 6850)) <= 40


def test_chunker_max_length_and_short_noise_dropped():
    chunker = Chunker(silence_rms=0.01, max_chunk_s=5, silence_gap_s=1.0)
    chunks = feed_all(chunker, tone(440, 12, SR))
    assert [round(c.duration_s) for c in chunks] == [5, 5]
    click = Chunker(silence_rms=0.01, max_chunk_s=30, silence_gap_s=1.0)
    signal = np.concatenate([tone(440, 0.2, SR), np.zeros(2 * SR, dtype=np.float32)])
    assert feed_all(click, signal) == [] and click.flush() is None


def speechlike(seconds, pause_every_s=0.8, pause_s=0.12, rate=SR):
    """Continuous 'speech': loud stretches with short inter-word pauses, never a 1 s silence."""
    x = tone(220, seconds, rate)
    t = np.arange(x.size) / rate
    x[(t % pause_every_s) > (pause_every_s - pause_s)] *= 0.01
    return x


def test_full_chunk_is_cut_at_a_pause_not_mid_word():
    signal = speechlike(70)
    chunker = Chunker(silence_rms=0.01, max_chunk_s=30, silence_gap_s=1.0)
    chunks = feed_all(chunker, signal)
    last = chunker.flush()
    chunks += [last] if last else []
    assert len(chunks) == 3
    for c in chunks[:2]:
        assert 27.0 <= c.duration_s <= 30.0
        tail = c.samples[-240:]  # last 15 ms: inside a pause
        assert np.sqrt(np.mean(tail * tail)) < 0.01
    total = sum(c.samples.size for c in chunks)
    assert abs(total - signal.size) <= 3 * 480  # nothing lost between chunks
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert abs(b.start_ts - a.end_ts) <= 1  # contiguous timestamps


def noise(seconds, rms, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(seconds * SR)) * rms).astype(np.float32)


def test_adaptive_gate_ignores_room_noise_but_keeps_speech():
    room = noise(20, 0.004)  # like the measured mic floor (~0.0037)
    speech = speechlike(3) + noise(3, 0.004, seed=1)  # talking over the same noise
    signal = np.concatenate([room, speech, noise(3, 0.004, seed=2)])
    mic = Chunker(silence_rms=0.003, max_chunk_s=30, silence_gap_s=1.0, adaptive=True)
    chunks = feed_all(mic, signal) + [c for c in [mic.flush()] if c]
    assert len(chunks) == 1
    # Starts ~150 ms before voice onset due to leading pre-roll.
    assert abs(chunks[0].start_ts - (T0 + 19_850)) <= 100
    assert 2.5 <= chunks[0].duration_s <= 3.7
    assert 0.009 <= mic.threshold <= 0.02


def test_fixed_gate_would_chunk_room_noise():
    fixed = Chunker(silence_rms=0.003, max_chunk_s=30, silence_gap_s=1.0)
    assert feed_all(fixed, noise(40, 0.004))  # the bug the adaptive gate fixes


def test_adaptive_threshold_is_capped_for_loud_rooms():
    mic = Chunker(silence_rms=0.003, max_chunk_s=30, silence_gap_s=1.0, adaptive=True)
    feed_all(mic, noise(12, 0.05))
    assert mic.threshold == pytest.approx(0.03)


def test_attribution_majority_and_exclusion():
    a = Attribution(ExclusionMatcher(ExclusionConfig(processes=["spotify.exe"])))
    for i in range(10):
        a.observe(T0 + i * 1000, ["ms-teams.exe"] + (["chrome.exe"] if i < 3 else []))
    assert a.resolve(T0, T0 + 9000) == ("ms-teams.exe", False)
    a.observe(T0 + 20_000, ["Spotify.exe"])
    assert a.resolve(T0 + 19_000, T0 + 25_000) == ("Spotify.exe", True)
    assert a.resolve(T0 + 60_000, T0 + 70_000) == (None, False)


class FakeSource:
    rate = 48_000

    def __init__(self, blocks):
        self.blocks = list(blocks)
        self.closed = False

    def read(self, timeout):
        return self.blocks.pop(0) if self.blocks else None

    def close(self):
        self.closed = True


class FakeSampler:
    def __init__(self, names):
        self.names = names

    def sounding_processes(self):
        return self.names


def make_pipeline(tmp_path, blocks, sounding, excluded=(), allowed=lambda: True, clock=None):
    clock_state = {"t": T0}

    def default_clock():
        return clock_state["t"]

    source = FakeSource(blocks)
    cfg = AudioConfig(silence_rms=0.01)
    matcher = ExclusionMatcher(ExclusionConfig(processes=list(excluded)))
    spool = Spool(tmp_path / "spool")
    p = AudioPipeline(
        "system",
        cfg,
        spool,
        lambda kind: source,
        allowed,
        attribution=Attribution(matcher),
        sampler_factory=lambda: FakeSampler(sounding),
        clock=clock or default_clock,
    )
    return p, spool, clock_state


def speech_blocks(seconds, start=T0):
    """100 ms blocks at 48 kHz, stamped with their capture time."""
    x = tone(300, seconds, 48_000)
    blocks = []
    for i, b in enumerate(np.array_split(x, int(seconds * 10))):
        blocks.append((b, start + (i + 1) * 100))
    return blocks


def run(p, clock_state, steps, dt=100):
    for _ in range(steps):
        clock_state["t"] += dt
        p.step()


def test_pipeline_writes_labelled_chunk_to_spool(tmp_path):
    p, spool, clock = make_pipeline(tmp_path, speech_blocks(3), ["ms-teams.exe"])
    p.open()
    run(p, clock, 30)
    run(p, clock, 20, dt=100)  # no more data: silence gap closes the chunk
    keys = spool.pending_keys()
    assert len(keys) == 1
    meta = spool.read_meta(keys[0])
    assert meta.source == "system" and meta.source_process == "ms-teams.exe"
    assert 2.9 <= spool.read_samples(keys[0]).size / SR <= 3.4


def test_pipeline_drops_chunk_from_excluded_app(tmp_path):
    p, spool, clock = make_pipeline(
        tmp_path, speech_blocks(3), ["Spotify.exe"], excluded=["spotify.exe"]
    )
    p.open()
    run(p, clock, 50)
    assert spool.pending_keys() == []
    assert not list(spool.root.glob("*.wav"))
    assert p.dropped_excluded == 1


def test_pipeline_discards_audio_when_not_allowed(tmp_path):
    p, spool, clock = make_pipeline(tmp_path, speech_blocks(3), ["x.exe"], allowed=lambda: False)
    p.open()
    run(p, clock, 50)
    assert spool.pending_keys() == []


class FakeHost:
    instances = 0

    def __init__(self, sources, fail_mic_times=0):
        FakeHost.instances += 1
        self.sources = sources
        self.fail_mic_times = fail_mic_times
        self.mic_attempts = 0
        self.terminated = False

    def open(self, kind):
        if kind == "mic":
            self.mic_attempts += 1
            if self.mic_attempts <= self.fail_mic_times:
                raise OSError(-9996, "Invalid device")
        return self.sources[kind]

    def terminate(self):
        self.terminated = True


class SleepySource(FakeSource):
    def read(self, timeout):
        if self.blocks:
            return self.blocks.pop(0)
        time.sleep(min(timeout, 0.01))
        return None


def run_briefly(pipelines, host_factory, seconds=0.5):
    stop = threading.Event()
    t = threading.Thread(
        target=run_capture, args=(pipelines, stop, host_factory, False), daemon=True
    )
    t.start()
    time.sleep(seconds)
    stop.set()
    t.join(5)
    assert not t.is_alive()


def test_run_capture_keeps_system_running_when_mic_fails(tmp_path):
    spool = Spool(tmp_path / "spool")
    cfg = AudioConfig(silence_rms=0.01, silence_gap_s=0.2)
    system_src = SleepySource(speech_blocks(2, start=now_ms()))
    mic_src = SleepySource([])
    pipes = [
        AudioPipeline("system", cfg, spool, None, lambda: True),
        AudioPipeline("mic", cfg, spool, None, lambda: True),
    ]
    host = FakeHost({"system": system_src, "mic": mic_src}, fail_mic_times=1)
    run_briefly(pipes, lambda: host, seconds=1.6)
    assert host.mic_attempts >= 2  # retried after the first failure
    assert len(spool.pending_keys()) == 1  # system audio kept flowing
    assert host.terminated and system_src.closed and mic_src.closed


def test_run_capture_releases_devices_while_paused(tmp_path):
    spool = Spool(tmp_path / "spool")
    allowed = {"value": True}
    sources = {"system": SleepySource([]), "mic": SleepySource([])}
    opened = []

    class CountingHost(FakeHost):
        def open(self, kind):
            opened.append(kind)
            src = SleepySource([])
            sources[kind] = src
            return src

    pipes = [
        AudioPipeline("system", AudioConfig(), spool, None, lambda: allowed["value"]),
        AudioPipeline("mic", AudioConfig(), spool, None, lambda: allowed["value"]),
    ]
    host = CountingHost(sources)
    stop = threading.Event()
    t = threading.Thread(target=run_capture, args=(pipes, stop, lambda: host, False), daemon=True)
    t.start()
    time.sleep(0.3)
    assert sorted(opened) == ["mic", "system"] and all(p.opened for p in pipes)
    allowed["value"] = False  # pause
    time.sleep(0.8)
    assert not any(p.opened for p in pipes)
    assert all(src.closed for src in sources.values())  # devices really released
    allowed["value"] = True  # resume
    time.sleep(0.8)
    assert all(p.opened for p in pipes) and len(opened) == 4
    stop.set()
    t.join(5)


def test_stale_device_list_is_refreshed_after_change_while_released(tmp_path):
    """The morning bug: the mic was released, the default device changed meanwhile,
    and every open on the old PortAudio host failed forever (-9992)."""
    spool = Spool(tmp_path / "spool")
    device = {"id": "dock"}
    allowed = {"v": False}
    hosts = []

    class Host(FakeHost):
        def __init__(self):
            super().__init__({"mic": SleepySource([])})
            self.created_for = device["id"]

        def open(self, kind):
            if self.created_for != device["id"]:
                raise OSError(-9992, "stale device list")
            return super().open(kind)

    def factory():
        h = Host()
        hosts.append(h)
        return h

    mic = AudioPipeline(
        "mic", AudioConfig(), spool, None, lambda: allowed["v"], device_id=lambda k: device["id"]
    )
    stop = threading.Event()
    t = threading.Thread(target=run_capture, args=([mic], stop, factory, False), daemon=True)
    t.start()
    time.sleep(0.3)
    device["id"] = "room-speakerphone"  # devices change while the mic is released
    allowed["v"] = True  # meeting starts
    time.sleep(0.8)
    assert mic.opened
    assert len(hosts) == 2 and hosts[0].terminated  # refreshed once, then opened
    stop.set()
    t.join(5)


def test_device_switched_while_released_is_not_recorded_from_the_old_one(tmp_path):
    """Docked while locked: the old device still opens fine, so nothing failed and
    the laptop speakers/mic were recorded instead of the dock headset Teams used."""
    spool = Spool(tmp_path / "spool")
    device = {"id": "laptop"}
    allowed = {"v": True}
    hosts = []

    class Host(FakeHost):
        def __init__(self):
            super().__init__({})
            self.default = device["id"]  # PortAudio snapshots the default at init
            self.opened_on = []

        def open(self, kind):
            self.opened_on.append(self.default)
            return SleepySource([])

    def factory():
        h = Host()
        hosts.append(h)
        return h

    system = AudioPipeline(
        "system", AudioConfig(), spool, None, lambda: allowed["v"], device_id=lambda k: device["id"]
    )
    stop = threading.Event()
    t = threading.Thread(target=run_capture, args=([system], stop, factory, False), daemon=True)
    t.start()
    time.sleep(0.3)
    allowed["v"] = False  # locked: released
    time.sleep(0.3)
    device["id"] = "dock"  # docked meanwhile
    allowed["v"] = True  # unlocked
    time.sleep(0.5)
    stop.set()
    t.join(5)
    assert system.opened is False and len(hosts) == 2
    assert hosts[0].opened_on == ["laptop"] and hosts[1].opened_on == ["dock"]


def test_unavailable_device_does_not_churn_the_host(tmp_path):
    spool = Spool(tmp_path / "spool")
    hosts = []

    class Host(FakeHost):
        def open(self, kind):
            if kind == "mic":
                raise OSError(-9996, "mic blocked by privacy settings")
            return super().open(kind)

    def factory():
        h = Host({"system": SleepySource([])})
        hosts.append(h)
        return h

    system = AudioPipeline("system", AudioConfig(), spool, None, lambda: True)
    mic = AudioPipeline("mic", AudioConfig(), spool, None, lambda: True)
    stop = threading.Event()
    t = threading.Thread(
        target=run_capture, args=([system, mic], stop, factory, False), daemon=True
    )
    t.start()
    time.sleep(8)  # mic fails at 0, 1, 3, 7 s (backoff): one refresh, then 60 s cool-down
    assert len(hosts) == 2
    assert system.opened  # system audio keeps flowing
    stop.set()
    t.join(5)


def test_run_capture_recreates_host_on_device_change(tmp_path):
    spool = Spool(tmp_path / "spool")
    ids = iter(["a"] * 3 + ["b"] * 1000)  # host creation, pre-open check and open see "a"
    pipe = AudioPipeline(
        "system", AudioConfig(), spool, None, lambda: True, device_id=lambda kind: next(ids)
    )
    pipe._clock = lambda: int(time.monotonic() * 1000) * 100  # 5 s device check every ~50 ms
    hosts = []

    def factory():
        h = FakeHost({"system": SleepySource([])})
        hosts.append(h)
        return h

    run_briefly([pipe], factory, seconds=0.5)
    assert len(hosts) >= 2 and all(h.terminated for h in hosts)


def test_pipeline_detects_device_change(tmp_path):
    p, _, clock = make_pipeline(tmp_path, [], [])
    ids = iter(["a", "a", "b"])
    p._device_id = lambda kind: next(ids)
    p.open()
    run(p, clock, 50)  # 5 s: first check still "a"
    with pytest.raises(DeviceChanged):
        run(p, clock, 60)


def test_chunker_resyncs_timestamps_after_loopback_gap():
    """WASAPI loopback stops sending packets during silence, leaving leftover
    fractional samples (< 480) in `_pending`. Resuming hours later must not
    stamp new chunks with the old pre-silence timestamp."""
    chunker = Chunker(silence_rms=0.01, max_chunk_s=30, silence_gap_s=1.0)
    # 10 blocks of 100 ms = 16000 samples (16000 % 480 = 160 leftover samples).
    first_audio = tone(440, 1.0, SR)
    chunks = feed_all(chunker, first_audio, start_ts=T0)
    flushed = chunker.flush()
    if flushed:
        chunks.append(flushed)
    assert len(chunks) == 1

    # Also test a short un-flushed burst (leaves leftover fractional samples without flush).
    t_burst = T0 + 60_000
    chunker.feed(tone(440, 0.1, SR, amp=0.001), t_burst + 100)  # 1600 samples -> 160 pending

    # Resume 1 hour later: chunk timestamp must match T0 + 1h, not T0 or t_burst.
    t_later = T0 + 3_600_000
    later_chunks = feed_all(chunker, tone(440, 1.5, SR), start_ts=t_later)
    last = chunker.flush()
    if last:
        later_chunks.append(last)
    assert len(later_chunks) == 1
    assert abs(later_chunks[0].start_ts - t_later) <= 50


def test_chunker_preroll_preserves_quiet_onset():
    """150 ms of quiet audio immediately before voice onset is preserved in the chunk."""
    quiet_onset = tone(440, 0.15, SR, amp=0.005)  # below silence_rms=0.01
    loud = tone(440, 1.0, SR, amp=0.3)
    signal = np.concatenate([np.zeros(SR, dtype=np.float32), quiet_onset, loud])
    chunker = Chunker(silence_rms=0.01, max_chunk_s=30, silence_gap_s=1.0)
    chunks = feed_all(chunker, signal)
    last = chunker.flush()
    if last:
        chunks.append(last)
    assert len(chunks) == 1
    # First 150 ms of the chunk contains the quiet onset rather than starting at full loud.
    head_rms = float(np.sqrt(np.mean(chunks[0].samples[: int(0.12 * SR)] ** 2)))
    assert 0.001 < head_rms < 0.01


def test_highpass_attenuates_rumble_on_mic_without_touching_system():
    from memorylog.audio.resample import HighPassFilter

    hp = HighPassFilter(100.0, SR)
    rumble = tone(30, 1.0, SR, amp=0.2)
    voice = tone(500, 1.0, SR, amp=0.2)
    rumble_out = hp.process(rumble)
    hp.reset()
    voice_out = hp.process(voice)
    # 30 Hz rumble is heavily attenuated; 500 Hz speech passes nearly intact.
    assert np.sqrt(np.mean(rumble_out[SR // 4 :] ** 2)) < 0.06
    assert np.sqrt(np.mean(voice_out[SR // 4 :] ** 2)) > 0.13

    # System chunker (adaptive=False) does NOT enable high-pass; mic (adaptive=True) does.
    sys_c = Chunker(silence_rms=0.01, max_chunk_s=30, silence_gap_s=1.0, adaptive=False)
    mic_c = Chunker(silence_rms=0.01, max_chunk_s=30, silence_gap_s=1.0, adaptive=True)
    assert sys_c._highpass is None and mic_c._highpass is not None


def test_pipeline_drains_queued_packets_in_one_step(tmp_path):
    """When a silent peer blocks capture, a queued source drains all accumulated
    packets in a single step instead of falling behind and dropping mic audio."""
    blocks = speech_blocks(1.0)  # 10 packets of 100 ms

    class QueuedSource(FakeSource):
        def read_nowait(self):
            return self.blocks.pop(0) if self.blocks else None

    src = QueuedSource(blocks)
    spool = Spool(tmp_path / "spool")
    p = AudioPipeline("mic", AudioConfig(silence_rms=0.01), spool, lambda _: src, lambda: True)
    p.open()
    p.step()
    assert src.blocks == []  # all 10 queued packets drained in one step


def test_pipeline_flushes_mic_on_meeting_end_but_drops_on_pause(tmp_path):
    """Meeting end flushes trailing mic speech; pause/lock drops buffered audio."""
    spool = Spool(tmp_path / "spool")
    cfg = AudioConfig(silence_rms=0.01, silence_gap_s=1.0)

    # Case 1: meeting ends (system stays allowed -> flush_on_release=True)
    mic = AudioPipeline(
        "mic",
        cfg,
        spool,
        lambda _: FakeSource(speech_blocks(1.2)),
        lambda: True,
        flush_on_release=lambda: True,
    )
    mic.open()
    for _ in range(12):
        mic.step()
    assert spool.pending_keys() == []  # still buffered (no silence gap yet)
    mic.release(flush=mic.should_flush_on_release())
    assert len(spool.pending_keys()) == 1  # trailing speech preserved

    # Case 2: paused/locked (flush_on_release=False) -> privacy drop
    spool2 = Spool(tmp_path / "spool2")
    mic2 = AudioPipeline(
        "mic",
        cfg,
        spool2,
        lambda _: FakeSource(speech_blocks(1.2)),
        lambda: True,
        flush_on_release=lambda: False,
    )
    mic2.open()
    for _ in range(12):
        mic2.step()
    mic2.release(flush=mic2.should_flush_on_release())
    assert spool2.pending_keys() == []  # dropped on pause/lock


def test_attribute_process_false_still_enforces_exclusions(tmp_path, monkeypatch):
    from memorylog.audio.attribution import PEAK_THRESHOLD
    from memorylog.audio.service import AudioService
    from memorylog.config import Settings

    assert PEAK_THRESHOLD <= 0.003

    # Unit check on AudioPipeline with store_process=False
    matcher = ExclusionMatcher(ExclusionConfig(processes=["spotify.exe"]))
    spool = Spool(tmp_path / "spool")
    clock_state = {"t": T0}

    def run_case(sounding):
        src = FakeSource(speech_blocks(1.5))
        p = AudioPipeline(
            "system",
            AudioConfig(silence_rms=0.01),
            spool,
            lambda _: src,
            lambda: True,
            attribution=Attribution(matcher),
            sampler_factory=lambda: FakeSampler(sounding),
            clock=lambda: clock_state["t"],
            store_process=False,
        )
        p.open()
        run(p, clock_state, 35)
        return p

    p_excl = run_case(["Spotify.exe"])
    assert p_excl.dropped_excluded == 1
    assert spool.pending_keys() == []

    p_ok = run_case(["ms-teams.exe"])
    assert p_ok.written == 1
    key = spool.pending_keys()[0]
    assert spool.read_meta(key).source_process is None  # omitted when attribute_process=False

    # Service wiring check: AudioService creates Attribution even when attribute_process=False
    settings = Settings(
        audio=AudioConfig(
            enabled=True, capture_system=True, capture_mic=False, attribute_process=False
        ),
        exclusions=ExclusionConfig(processes=["spotify.exe"]),
    )
    settings.storage.data_dir = tmp_path / "data"
    settings.paths.ensure()
    monkeypatch.setattr("memorylog.audio.models.is_present", lambda *a: True)
    monkeypatch.setattr("memorylog.audio.service.run_capture", lambda *a, **kw: None)
    svc = AudioService(settings, None, tmp_path / "config.toml", allowed=lambda _: True)
    svc.start()
    try:
        assert len(svc.pipelines) == 1
        assert svc.pipelines[0]._attribution is not None
        assert svc.pipelines[0]._store_process is False
    finally:
        svc.stop()
