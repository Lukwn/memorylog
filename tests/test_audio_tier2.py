"""Tier 2 unit tests: power policy, CPU affinity, watchdog, spool cap, echo pre-filter."""

from __future__ import annotations

import struct
from types import SimpleNamespace

import numpy as np
from conftest import T0

from memorylog.audio.capture import AudioPipeline
from memorylog.audio.echo import SystemAudioBuffer, is_acoustic_echo
from memorylog.audio.models import effective_cpu_threads
from memorylog.audio.power import (
    CpuSetInfo,
    PowerStatus,
    apply_cpu_affinity,
    get_power_status,
    parse_cpu_sets,
    select_cpu_sets,
)
from memorylog.audio.service import AudioService
from memorylog.audio.spool import ChunkMeta, ChunkResult, SegmentResult, Spool, make_key
from memorylog.config import AudioConfig, Settings

SR = 16_000


def _make_settings(tmp_path, **audio_overrides):
    """Build Settings supporting Tier 2 AudioConfig fields before/after config.py updates."""
    known = {k: v for k, v in audio_overrides.items() if k in AudioConfig.model_fields}
    extra = {k: v for k, v in audio_overrides.items() if k not in AudioConfig.model_fields}
    s = Settings(audio=AudioConfig(**known))
    s.storage.data_dir = tmp_path / "data"
    s.paths.ensure()
    if extra:
        # Wrap audio config when testing before config.py adds the new fields.
        base_data = s.audio.model_dump()
        base_data.update(extra)
        object.__setattr__(s, "audio", SimpleNamespace(**base_data))
    return s


class _FakeProc:
    def __init__(self, cpu_threads=None, cpu_affinity=None):
        self.cpu_threads = cpu_threads
        self.cpu_affinity = cpu_affinity
        self.returncode = None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9


def _put_pending(spool: Spool, ts: int, seconds: float = 2.0, source: str = "system") -> str:
    key = make_key(source, ts)
    meta = ChunkMeta(key, ts, ts + int(seconds * 1000), source, "ms-teams.exe")
    spool.write_chunk(meta, np.zeros(int(seconds * SR), dtype=np.float32))
    return key


# -- Power & battery awareness -------------------------------------------------


def test_get_power_status_returns_valid_dataclass():
    st = get_power_status()
    assert isinstance(st, PowerStatus)
    assert isinstance(st.on_ac, bool)
    assert st.battery_pct is None or (0 <= st.battery_pct <= 100)
    assert isinstance(st.battery_saver, bool)


def test_effective_cpu_threads_honors_env(monkeypatch):
    cfg = AudioConfig(cpu_threads=6)
    monkeypatch.delenv("MEMORYLOG_CPU_THREADS", raising=False)
    assert effective_cpu_threads(cfg) == 6
    monkeypatch.setenv("MEMORYLOG_CPU_THREADS", "2")
    assert effective_cpu_threads(cfg) == 2
    monkeypatch.setenv("MEMORYLOG_CPU_THREADS", "invalid")
    assert effective_cpu_threads(cfg) == 6
    monkeypatch.setenv("MEMORYLOG_CPU_THREADS", "0")
    assert effective_cpu_threads(cfg) == 6
    monkeypatch.setenv("MEMORYLOG_CPU_THREADS", "999")
    assert effective_cpu_threads(cfg) == 6


def test_service_power_pause_and_battery_saver(tmp_path):
    power = {"st": PowerStatus(on_ac=False, battery_pct=60, battery_saver=False)}
    spawned: list[_FakeProc] = []

    def fake_spawn(cfg_path, *, cpu_threads=None, cpu_affinity=None):
        p = _FakeProc(cpu_threads, cpu_affinity)
        spawned.append(p)
        return p

    settings = _make_settings(tmp_path, cpu_threads=6, battery_mode="pause", battery_cpu_threads=2)
    svc = AudioService(
        settings,
        None,
        tmp_path / "config.toml",
        allowed=lambda _: True,
        power_status_fn=lambda: power["st"],
        spawn_worker_fn=fake_spawn,
    )
    _put_pending(svc.spool, T0)

    # On battery + battery_mode="pause": worker NOT spawned; clear Spanish status.
    svc._supervise_once()
    assert spawned == []
    assert svc.status == "en pausa (batería) · 1 pendientes"

    # Battery saver also pauses with dedicated Spanish status.
    power["st"] = PowerStatus(on_ac=False, battery_pct=20, battery_saver=True)
    svc._supervise_once()
    assert spawned == []
    assert svc.status == "en pausa (ahorro) · 1 pendientes"

    # Plugging back into AC spawns worker with full 6 threads.
    power["st"] = PowerStatus(on_ac=True, battery_pct=25, battery_saver=False)
    svc._supervise_once()
    assert len(spawned) == 1 and spawned[0].cpu_threads == 6
    assert svc.status == "1 pendientes"


def test_service_battery_saver_defers_in_throttle_but_not_full(tmp_path):
    spawned: list[_FakeProc] = []

    def fake_spawn(cfg_path, *, cpu_threads=None, cpu_affinity=None):
        p = _FakeProc(cpu_threads, cpu_affinity)
        spawned.append(p)
        return p

    saver = PowerStatus(on_ac=False, battery_pct=15, battery_saver=True)

    # throttle mode pauses when Windows Battery Saver is on
    s_thr = _make_settings(
        tmp_path / "thr", cpu_threads=6, battery_mode="throttle", battery_cpu_threads=2
    )
    svc_thr = AudioService(
        s_thr,
        None,
        tmp_path / "c1.toml",
        allowed=lambda _: True,
        power_status_fn=lambda: saver,
        spawn_worker_fn=fake_spawn,
    )
    _put_pending(svc_thr.spool, T0)
    svc_thr._supervise_once()
    assert spawned == [] and svc_thr.status == "en pausa (ahorro) · 1 pendientes"

    # full mode ignores battery saver and runs at full threads
    s_full = _make_settings(tmp_path / "full", cpu_threads=6, battery_mode="full")
    svc_full = AudioService(
        s_full,
        None,
        tmp_path / "c2.toml",
        allowed=lambda _: True,
        power_status_fn=lambda: saver,
        spawn_worker_fn=fake_spawn,
    )
    _put_pending(svc_full.spool, T0)
    svc_full._supervise_once()
    assert len(spawned) == 1 and spawned[0].cpu_threads == 6


def test_service_throttle_restarts_worker_between_chunks_and_when_idle(tmp_path):
    power = {"st": PowerStatus(on_ac=True, battery_pct=100, battery_saver=False)}
    spawned: list[_FakeProc] = []
    now = {"t": 100.0}

    def fake_spawn(cfg_path, *, cpu_threads=None, cpu_affinity=None):
        p = _FakeProc(cpu_threads, cpu_affinity)
        spawned.append(p)
        return p

    settings = _make_settings(
        tmp_path,
        cpu_threads=6,
        battery_mode="throttle",
        battery_cpu_threads=2,
        cpu_affinity="efficiency",
    )
    svc = AudioService(
        settings,
        None,
        tmp_path / "config.toml",
        allowed=lambda _: True,
        power_status_fn=lambda: power["st"],
        spawn_worker_fn=fake_spawn,
        clock=lambda: now["t"],
    )
    k1 = _put_pending(svc.spool, T0)
    k2 = _put_pending(svc.spool, T0 + 10_000)

    # Start on AC -> 6 threads
    svc._supervise_once()
    assert len(spawned) == 1 and spawned[0].cpu_threads == 6
    assert spawned[0].cpu_affinity == "efficiency"

    # Unplug while k1 is still being transcribed -> do NOT kill mid-chunk!
    power["st"] = PowerStatus(on_ac=False, battery_pct=90, battery_saver=False)
    now["t"] += 5.0
    svc._supervise_once()
    assert not spawned[0].terminated and len(spawned) == 1

    # k1 finishes -> chunk boundary reached -> worker restarted with 2 threads for k2!
    svc.spool.remove(k1)
    now["t"] += 5.0
    svc._supervise_once()
    assert spawned[0].terminated
    assert len(spawned) == 2 and spawned[1].cpu_threads == 2

    # Spool drains (worker idle), power returns to AC -> idle worker terminated cleanly
    svc.spool.remove(k2)
    power["st"] = PowerStatus(on_ac=True, battery_pct=95, battery_saver=False)
    now["t"] += 5.0
    svc._supervise_once()
    assert spawned[1].terminated and svc._worker is None

    # Next chunk gets full 6 threads
    _put_pending(svc.spool, T0 + 20_000)
    now["t"] += 5.0
    svc._supervise_once()
    assert len(spawned) == 3 and spawned[2].cpu_threads == 6


# -- Hybrid P/E-core CPU affinity ----------------------------------------------


def _pack_cpu_set(cpu_set_id: int, lp: int, core: int, eff: int, group: int = 0) -> bytes:
    header = struct.pack("<IIIHBBBBB", 32, 0, cpu_set_id, group, lp, core, 0, 0, eff)
    return header + b"\x00" * (32 - len(header))


def test_parse_and_select_hybrid_cpu_sets():
    # Simulate i7-1355U: 4 P-core logical CPUs (eff=1) + 8 E-core logical CPUs (eff=0)
    raw = b"".join(
        [_pack_cpu_set(256 + i, i, (i // 2) * 2, eff=1) for i in range(4)]
        + [_pack_cpu_set(260 + i, 4 + i, 4 + i, eff=0) for i in range(8)]
    )
    sets = parse_cpu_sets(raw)
    assert len(sets) == 12
    e_cores = select_cpu_sets(sets, "efficiency")
    p_cores = select_cpu_sets(sets, "performance")
    assert [c.logical_processor for c in e_cores] == list(range(4, 12))
    assert [c.logical_processor for c in p_cores] == [0, 1, 2, 3]
    assert select_cpu_sets(sets, "auto") == []

    # Homogeneous (non-hybrid) CPU: no-op for all modes
    flat = [CpuSetInfo(256 + i, 0, i, i, 0) for i in range(8)]
    assert select_cpu_sets(flat, "efficiency") == []
    assert select_cpu_sets(flat, "performance") == []


def test_apply_cpu_affinity_calls_backend_safely():
    hybrid = [
        CpuSetInfo(256, 0, 0, 0, 1),
        CpuSetInfo(257, 0, 1, 0, 1),
        CpuSetInfo(258, 0, 2, 2, 0),
        CpuSetInfo(259, 0, 3, 3, 0),
        CpuSetInfo(260, 0, 4, 4, 0),
    ]
    applied = []

    def fake_apply(chosen):
        applied.append([c.logical_processor for c in chosen])
        return True

    assert apply_cpu_affinity("auto", query_fn=lambda: hybrid, apply_fn=fake_apply) == 0
    assert applied == []
    assert apply_cpu_affinity("efficiency", query_fn=lambda: hybrid, apply_fn=fake_apply) == 3
    assert applied[-1] == [2, 3, 4]
    assert apply_cpu_affinity("performance", query_fn=lambda: hybrid, apply_fn=fake_apply) == 2
    assert applied[-1] == [0, 1]


# -- Spool cap, .tmp cleanup & watchdog ---------------------------------------


def test_spool_cleanup_tmp_and_enforce_cap(tmp_path):
    spool = Spool(tmp_path / "spool")
    # Write orphan .tmp files alongside real chunks
    tmp1 = spool.root / "100-system.wav.tmp"
    tmp2 = spool.root / "100-system.result.json.tmp"
    tmp1.write_bytes(b"partial")
    tmp2.write_text("{", encoding="utf-8")
    k1 = _put_pending(spool, T0, seconds=12.0)  # ~384 KB
    k2 = _put_pending(spool, T0 + 20_000, seconds=12.0)  # ~384 KB
    k3 = _put_pending(spool, T0 + 40_000, seconds=12.0)  # ~384 KB
    k4 = _put_pending(spool, T0 + 60_000, seconds=12.0)  # ~384 KB

    # min_age_s=60 skips brand-new tmp files; min_age_s=0 removes them immediately
    assert spool.cleanup_tmp(min_age_s=60) == 0
    assert spool.cleanup_tmp() == 2
    assert not tmp1.exists() and not tmp2.exists()
    assert spool.pending_keys() == [k1, k2, k3, k4]

    # Total is ~1.5 MB (> 1 MB cap): oldest chunks dropped until <= 1 MB
    assert spool.total_bytes() > 1024 * 1024
    dropped = spool.enforce_cap(1)
    assert dropped >= 2
    assert spool.total_bytes() <= 1024 * 1024
    # Newest chunks preserved
    remaining = spool.pending_keys()
    assert k4 in remaining and k1 not in remaining


def test_service_watchdog_restarts_stalled_worker(tmp_path):
    now = {"t": 1000.0}
    spawned: list[_FakeProc] = []

    def fake_spawn(cfg_path, *, cpu_threads=None, cpu_affinity=None):
        p = _FakeProc(cpu_threads, cpu_affinity)
        spawned.append(p)
        return p

    settings = _make_settings(tmp_path, worker_stall_s=300)
    svc = AudioService(
        settings,
        None,
        tmp_path / "config.toml",
        allowed=lambda _: True,
        power_status_fn=lambda: PowerStatus(True, 100, False),
        spawn_worker_fn=fake_spawn,
        clock=lambda: now["t"],
    )
    k1 = _put_pending(svc.spool, T0)
    k2 = _put_pending(svc.spool, T0 + 10_000)

    # Initial tick spawns worker
    svc._supervise_once()
    assert len(spawned) == 1

    # 200 s later (< 300 s): still alive
    now["t"] += 200.0
    svc._supervise_once()
    assert not spawned[0].terminated and len(spawned) == 1

    # Worker finishes k1 -> progress resets watchdog timer!
    svc.spool.write_result(
        ChunkResult(k1, "es", 0.9, 2.0, [SegmentResult(0, 1, "x", -0.2, 0.1, 1)])
    )
    svc.spool.remove(k1)
    now["t"] += 50.0
    svc._supervise_once()
    assert not spawned[0].terminated

    # 250 s after k1 finished (< 300 s): still alive
    now["t"] += 250.0
    svc._supervise_once()
    assert not spawned[0].terminated and len(spawned) == 1

    # 60 s more (310 s total without progress on k2): watchdog restarts wedged worker!
    now["t"] += 60.0
    svc._supervise_once()
    assert spawned[0].terminated
    assert len(spawned) == 2 and not spawned[1].terminated
    assert svc.spool.pending_keys() == [k2]


def test_service_backs_off_and_notifies_on_crashing_worker(tmp_path):
    now = {"t": 1000.0}
    spawned: list[_FakeProc] = []
    notices: list[str] = []

    def fake_spawn(cfg_path, *, cpu_threads=None, cpu_affinity=None):
        p = _FakeProc(cpu_threads, cpu_affinity)
        spawned.append(p)
        return p

    settings = _make_settings(tmp_path)
    svc = AudioService(
        settings,
        None,
        tmp_path / "config.toml",
        allowed=lambda _: True,
        notify=notices.append,
        power_status_fn=lambda: PowerStatus(True, 100, False),
        spawn_worker_fn=fake_spawn,
        clock=lambda: now["t"],
    )
    _put_pending(svc.spool, T0)

    svc._supervise_once()
    assert len(spawned) == 1
    expected_delays = [60.0, 120.0, 240.0]
    for i, delay in enumerate(expected_delays, start=1):
        spawned[-1].returncode = 4  # model failed to load
        svc._supervise_once()
        assert svc.worker_failures == i and svc.last_exit_code == 4
        assert "transcriptor con errores" in svc.status
        now["t"] += delay - 1
        svc._supervise_once()
        assert len(spawned) == i  # still backing off
        now["t"] += 1
        svc._supervise_once()
        assert len(spawned) == i + 1
    assert len(notices) == 1 and "no puede cargar el modelo" in notices[0]

    spawned[-1].returncode = 0  # a clean exit resets the streak
    now["t"] += 10
    svc._supervise_once()
    health = svc.health()
    assert health["worker_failures"] == 0 and health["worker_failures_total"] == 3
    assert health["worker_starts"] == 5  # pending audio: respawned right away


def test_service_counts_and_reports_dropped_chunks(tmp_path):
    notices: list[str] = []
    settings = _make_settings(tmp_path)
    svc = AudioService(
        settings,
        None,
        tmp_path / "config.toml",
        allowed=lambda _: True,
        notify=notices.append,
        power_status_fn=lambda: PowerStatus(True, 100, False),
        spawn_worker_fn=lambda *a, **k: _FakeProc(),
        clock=lambda: 1000.0,
    )
    svc.spool.enforce_cap = lambda max_mb: 2  # cap exceeded: two chunks dropped
    svc._supervise_once()
    svc._supervise_once()  # notified at most once per hour
    assert svc.dropped_chunks == 4
    assert svc.health()["dropped_chunks"] == 4
    assert len(notices) == 1 and "max_spool_mb" in notices[0]


# -- Pure-NumPy acoustic echo pre-filter --------------------------------------


def _speech_signal(seconds: float, seed: int, rate: int = SR) -> np.ndarray:
    """Synthetic speech-like signal: independent random syllable bursts + formants."""
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    t = np.arange(n) / rate
    # Build random word/syllable bursts (100-350 ms on, 60-250 ms off) so different
    # seeds have genuinely independent speech cadences.
    env = np.zeros(n, dtype=np.float64)
    pos = int(rng.uniform(0.02, 0.15) * rate)
    while pos < n:
        dur = int(rng.uniform(0.10, 0.35) * rate)
        end = min(n, pos + dur)
        amp = rng.uniform(0.4, 1.0)
        seg = np.hanning(end - pos) if end - pos > 4 else np.ones(end - pos)
        env[pos:end] = amp * seg
        pos = end + int(rng.uniform(0.06, 0.25) * rate)
    f0 = rng.uniform(130.0, 290.0)
    f1 = rng.uniform(450.0, 1200.0)
    f2 = rng.uniform(1400.0, 2800.0)
    carrier = (
        0.5 * np.sin(2 * np.pi * f0 * t)
        + 0.3 * np.sin(2 * np.pi * f1 * t)
        + 0.15 * np.sin(2 * np.pi * f2 * t)
        + 0.2 * rng.standard_normal(n)
    )
    return (0.28 * env * carrier).astype(np.float32)


def test_system_audio_buffer_slice_aligns_gaps_and_evicts():
    buf = SystemAudioBuffer(max_seconds=2.0, rate=SR)
    b1 = np.full(1600, 0.5, dtype=np.float32)  # 100 ms
    b2 = np.full(1600, -0.25, dtype=np.float32)  # 100 ms
    buf.push(b1, T0 + 100)  # [T0, T0+100]
    buf.push(b2, T0 + 400)  # [T0+300, T0+400], 200 ms silence gap in between

    sl = buf.slice(T0, T0 + 400)
    assert sl.size == 6400
    assert np.allclose(sl[:1600], 0.5)
    assert np.allclose(sl[1600:4800], 0.0)
    assert np.allclose(sl[4800:], -0.25)

    # Pushing 5 s later evicts old blocks beyond max_seconds=2.0
    buf.push(b1, T0 + 5000)
    assert np.allclose(buf.slice(T0, T0 + 400), 0.0)


def test_is_acoustic_echo_detects_delayed_and_reverberant_bleed():
    rng = np.random.default_rng(42)
    sys_sig = _speech_signal(3.0, seed=1)
    delay = int(0.045 * SR)  # 45 ms speaker-to-mic delay

    # Case 1: clean delayed attenuated bleed + mild room noise
    mic_echo = np.zeros_like(sys_sig)
    mic_echo[delay:] = 0.35 * sys_sig[:-delay]
    mic_echo += (0.002 * rng.standard_normal(sys_sig.size)).astype(np.float32)
    assert is_acoustic_echo(mic_echo, sys_sig) is True

    # Case 2: multi-tap reverberant speaker bleed (phase-distorted reflections)
    ir = np.zeros(int(0.08 * SR), dtype=np.float32)
    ir[int(0.03 * SR)] = 0.30
    ir[int(0.045 * SR)] = -0.18
    ir[int(0.062 * SR)] = 0.12
    mic_reverb = np.convolve(sys_sig, ir, mode="full")[: sys_sig.size].astype(np.float32)
    mic_reverb += (0.002 * rng.standard_normal(sys_sig.size)).astype(np.float32)
    assert is_acoustic_echo(mic_reverb, sys_sig) is True


def test_is_acoustic_echo_preserves_near_end_speech_and_double_talk():
    sys_sig = _speech_signal(3.0, seed=1)
    user_sig = _speech_signal(3.0, seed=7)

    # Case 1: independent user speech while system plays different speech
    assert is_acoustic_echo(user_sig, sys_sig) is False

    # Case 2: user speech while system is silent
    assert is_acoustic_echo(user_sig, np.zeros_like(sys_sig)) is False

    # Case 3: double-talk (speaker echo + user speaking over remote speaker)
    delay = int(0.04 * SR)
    echo = np.zeros_like(sys_sig)
    echo[delay:] = 0.25 * sys_sig[:-delay]
    double_talk = (echo + user_sig).astype(np.float32)
    assert is_acoustic_echo(double_talk, sys_sig) is False

    # Case 4: echo for 2 s + user replies for 0.6 s at the end (must NOT be dropped!)
    sys_pause = np.concatenate([_speech_signal(2.0, seed=2), np.zeros(SR, dtype=np.float32)])
    mic_reply = np.zeros_like(sys_pause)
    mic_reply[delay:] = 0.3 * sys_pause[:-delay]
    mic_reply[int(2.1 * SR) : int(2.7 * SR)] += _speech_signal(0.6, seed=9)
    assert is_acoustic_echo(mic_reply, sys_pause) is False


def test_pipeline_echo_prefilter_drops_echo_and_keeps_user_voice(tmp_path):
    spool = Spool(tmp_path / "spool")
    buf = SystemAudioBuffer()
    cfg = AudioConfig(silence_rms=0.01, silence_gap_s=0.5)

    class _Src:
        rate = SR

        def __init__(self, blocks):
            self.blocks = list(blocks)

        def read(self, timeout):
            return self.blocks.pop(0) if self.blocks else None

        def close(self):
            pass

    sys_audio = _speech_signal(2.0, seed=3)
    delay = int(0.04 * SR)
    mic_echo = np.zeros_like(sys_audio)
    mic_echo[delay:] = 0.4 * sys_audio[:-delay]
    user_voice = _speech_signal(2.0, seed=11)

    def to_blocks(sig, start_ts):
        return [
            (sig[i : i + 1600], start_ts + (i // 1600 + 1) * 100) for i in range(0, sig.size, 1600)
        ]

    # Feed system audio into echo buffer, then feed delayed echo into mic pipeline
    sys_pipe = AudioPipeline(
        "system",
        cfg,
        spool,
        lambda _: _Src(to_blocks(sys_audio, T0)),
        lambda: True,
        echo_buffer=buf,
    )
    mic_pipe = AudioPipeline(
        "mic", cfg, spool, lambda _: _Src(to_blocks(mic_echo, T0)), lambda: True, echo_buffer=buf
    )
    # Disable adaptive warm-up delay in test by setting fixed gate on mic chunker
    sys_pipe.open()
    mic_pipe.open()
    mic_pipe.chunker.threshold = 0.01
    mic_pipe.chunker._adaptive = False

    for _ in range(20):
        sys_pipe.step()
        mic_pipe.step()
    mic_pipe.close()

    assert mic_pipe.dropped_echo == 1
    assert [k for k in spool.pending_keys() if k.endswith("-mic")] == []

    # Now feed genuine independent user speech at T0 + 5000 (while system is silent)
    mic_pipe2 = AudioPipeline(
        "mic",
        cfg,
        spool,
        lambda _: _Src(to_blocks(user_voice, T0 + 5000)),
        lambda: True,
        echo_buffer=buf,
    )
    mic_pipe2.open()
    mic_pipe2.chunker.threshold = 0.01
    mic_pipe2.chunker._adaptive = False
    for _ in range(20):
        mic_pipe2.step()
    mic_pipe2.close()

    assert mic_pipe2.dropped_echo == 0
    assert mic_pipe2.written == 1
    assert len([k for k in spool.pending_keys() if k.endswith("-mic")]) == 1
