import logging
import sqlite3

import numpy as np
import pytest
from conftest import T0

from memorylog.audio.hallucinations import keep_segment
from memorylog.audio.ingest import ingest_results
from memorylog.audio.spool import ChunkMeta, ChunkResult, SegmentResult, Spool, make_key
from memorylog.audio.worker import drain, run_worker

SECRET = "el código de verificación es cuatro siete dos"


def seg(start, end, text, logprob=-0.2, no_speech=0.05, ratio=1.2):
    return SegmentResult(start, end, text, logprob, no_speech, ratio)


def put_chunk(spool, start_ts=T0, seconds=4.0, source="system", process="ms-teams.exe"):
    key = make_key(source, start_ts)
    meta = ChunkMeta(key, start_ts, start_ts + int(seconds * 1000), source, process)
    spool.write_chunk(meta, np.zeros(int(seconds * 16000), dtype=np.float32))
    return key


def fake_transcriber(samples):
    return ChunkResult(
        key="",
        language="es",
        language_probability=0.98,
        duration_s=samples.size / 16000,
        segments=[
            seg(0.2, 1.8, "Hola a todos, empezamos la reunión."),
            seg(2.0, 3.9, SECRET),
            seg(3.9, 4.0, "Subtítulos realizados por la comunidad de Amara.org"),
        ],
    )


def test_spool_roundtrip_and_pending(tmp_path):
    spool = Spool(tmp_path)
    key = put_chunk(spool)
    assert spool.pending_keys() == [key]
    assert spool.read_samples(key).size == 64000
    spool.write_result(ChunkResult(key, "es", 0.9, 4.0, [seg(0, 1, "x")]))
    assert spool.pending_keys() == [] and spool.result_keys() == [key]
    assert spool.read_result(key).segments[0].text == "x"


def test_incomplete_chunk_is_not_pending(tmp_path):
    spool = Spool(tmp_path)
    (tmp_path / "123-system.wav").write_bytes(b"partial")
    assert spool.pending_keys() == []


def test_worker_drains_and_survives_errors(tmp_path):
    spool = Spool(tmp_path)
    put_chunk(spool, T0)
    put_chunk(spool, T0 + 10_000)
    calls = []

    def flaky(samples):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return fake_transcriber(samples)

    assert drain(spool, flaky) == 1
    # A transient failure is retried instead of losing the chunk...
    assert len(spool.pending_keys()) == 1
    assert run_worker(spool, lambda: fake_transcriber, idle_exit_s=0, poll_s=0) == 1
    assert spool.pending_keys() == []
    assert not (tmp_path / ".attempts").exists()


def test_worker_gives_up_on_a_chunk_after_max_attempts(tmp_path):
    spool = Spool(tmp_path)
    put_chunk(spool, T0)

    def broken(samples):
        raise RuntimeError("always")

    for _ in range(3):
        assert drain(spool, broken, max_attempts=3) == 0
    assert spool.pending_keys() == []  # the failing chunk got an empty result
    assert spool.read_result(spool.result_keys()[0]).segments == []


def test_chunk_that_crashes_the_worker_is_quarantined(tmp_path):
    """A native crash skips every `except`; the attempt file still counts it."""
    spool = Spool(tmp_path)
    key = put_chunk(spool, T0)
    for _ in range(3):  # three workers died while transcribing this chunk
        spool.begin_attempt(key)
    calls = []

    def transcriber(samples):
        calls.append(1)
        return fake_transcriber(samples)

    assert drain(spool, transcriber, max_attempts=3) == 0
    assert calls == []  # never handed to the model again
    assert spool.pending_keys() == []


def test_model_load_failure_is_reported(tmp_path):
    from memorylog.audio.worker import ModelLoadError

    spool = Spool(tmp_path)
    put_chunk(spool, T0)

    def factory():
        raise OSError("cudnn64_9.dll not found")

    with pytest.raises(ModelLoadError):
        run_worker(spool, factory, idle_exit_s=0, poll_s=0)


def test_ingest_inserts_filters_and_cleans(store, tmp_path):
    spool = Spool(tmp_path / "spool")
    key = put_chunk(spool)
    drain(spool, fake_transcriber)
    assert ingest_results(store, spool, None) == 2
    assert not list(spool.root.iterdir())
    conn = sqlite3.connect(store.db_path)
    rows = conn.execute(
        "SELECT start_ts, end_ts, source, source_process, transcript, language, chunk_key"
        " FROM audio_segments ORDER BY start_ts"
    ).fetchall()
    fts = conn.execute("SELECT count(*) FROM search_fts WHERE kind = 'audio'").fetchone()[0]
    conn.close()
    assert [r[4] for r in rows] == ["Hola a todos, empezamos la reunión.", SECRET]
    assert rows[0][:4] == (T0 + 200, T0 + 1800, "system", "ms-teams.exe")
    assert rows[0][5] == "es" and rows[0][6] == key
    assert fts == 2


def test_ingest_is_idempotent(store, tmp_path):
    spool = Spool(tmp_path / "spool")
    key = put_chunk(spool)
    result = fake_transcriber(np.zeros(64000, dtype=np.float32))
    result.key = key
    spool.write_result(result)
    assert ingest_results(store, spool, None) == 2
    put_chunk(spool)  # same chunk re-queued (e.g. crash before cleanup)
    spool.write_result(result)
    assert ingest_results(store, spool, None) == 0


def test_ingest_archives_wav_when_configured(store, tmp_path):
    spool = Spool(tmp_path / "spool")
    key = put_chunk(spool)
    drain(spool, fake_transcriber)
    ingest_results(store, spool, tmp_path / "audio")
    assert len(list((tmp_path / "audio").rglob(f"{key}.wav"))) == 1
    assert not list(spool.root.iterdir())


def test_transcripts_never_reach_logs(store, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    spool = Spool(tmp_path / "spool")
    put_chunk(spool)
    drain(spool, fake_transcriber)
    ingest_results(store, spool, None)
    assert "verificación" not in caplog.text and "Hola" not in caplog.text


def test_pick_language_keeps_allowed_and_corrects_others():
    from memorylog.audio.worker import pick_language

    probs = [("de", 0.5), ("es", 0.3), ("en", 0.2)]
    assert pick_language("de", probs, ["es", "en"]) == "es"
    assert pick_language("de", probs, []) == "de"
    clear_en = [("en", 0.93), ("es", 0.05)]
    noisy_en = [("en", 0.55), ("es", 0.35)]  # far-away Spanish misdetected
    assert pick_language("en", clear_en, ["es", "en"], 0.8) == "en"
    assert pick_language("en", noisy_en, ["es", "en"], 0.8) == "es"
    assert pick_language("es", [("es", 0.4)], ["es", "en"], 0.8) == "es"  # preferred: no bar


def test_transcriber_retries_with_allowed_language():
    from types import SimpleNamespace

    from memorylog.audio.worker import whisper_transcriber
    from memorylog.config import AudioConfig

    calls = []

    class FakeModel:
        def transcribe(self, samples, language=None, **kw):
            calls.append(
                (language, kw.get("hotwords"), kw.get("temperature"), kw.get("vad_filter"))
            )
            info = SimpleNamespace(
                language=language or "de",
                language_probability=0.6,
                duration=1.0,
                all_language_probs=[("de", 0.6), ("en", 0.25), ("es", 0.15)],
            )
            return iter([]), info

    cfg = AudioConfig(vocabulary=["AcmeSync", "Redwood"])
    pass_vad = lambda s, _: [{"start": 0, "end": s.size}]  # noqa: E731
    result = whisper_transcriber(FakeModel(), cfg, vad=pass_vad)(np.zeros(16000, dtype=np.float32))
    # detected German; English is the best allowed but only 0.25 sure -> preferred Spanish
    assert calls == [
        (None, "AcmeSync, Redwood", [0.0, 0.2], False),
        ("es", "AcmeSync, Redwood", [0.0, 0.2], False),
    ]
    assert result.language == "es"


def test_transcriber_upfront_vad_skips_silence():
    from memorylog.audio.worker import whisper_transcriber
    from memorylog.config import AudioConfig

    called = []

    class GuardModel:
        def detect_language(self, **kw):
            called.append("detect")
            raise AssertionError("encoder must not run on silent audio")

        def transcribe(self, *a, **kw):
            called.append("transcribe")
            raise AssertionError("transcribe must not run on silent audio")

    cfg = AudioConfig()
    # Real bundled ONNX Silero VAD on silence skips Whisper completely.
    res = whisper_transcriber(GuardModel(), cfg)(np.zeros(16000, dtype=np.float32))
    assert res.segments == [] and res.language is None and called == []


def test_transcriber_restores_timestamps_and_caches_language():
    from types import SimpleNamespace

    from memorylog.audio.worker import whisper_transcriber
    from memorylog.config import AudioConfig

    detects = []
    transcribes = []

    class FakeModel:
        def __init__(self):
            self.avg_logprob = -0.2

        def detect_language(self, audio=None):
            detects.append(audio.size)
            return "es", 0.96, [("es", 0.96), ("en", 0.03)]

        def transcribe(self, samples, language=None, **kw):
            transcribes.append((language, samples.size))
            s = SimpleNamespace(
                start=0.2,
                end=1.5,
                text="Hola mundo",
                avg_logprob=self.avg_logprob,
                no_speech_prob=0.05,
                compression_ratio=1.1,
            )
            info = SimpleNamespace(
                language=language,
                language_probability=1.0,
                duration=samples.size / 16000,
                all_language_probs=None,
            )
            return iter([s]), info

    model = FakeModel()
    # Simulate VAD trimming 1 s of leading silence (speech at 1.0s..3.0s).
    trim_vad = lambda s, _: [{"start": 16000, "end": 48000}]  # noqa: E731
    tr = whisper_transcriber(model, AudioConfig(), vad=trim_vad)
    audio = np.ones(48000, dtype=np.float32)

    # Chunk 1: detects language once, transcribes once, restores timestamps (+1.0s).
    r1 = tr(audio, source="system", chunk_ts_s=100.0)
    assert len(detects) == 1
    assert transcribes == [("es", 32000)]
    assert (r1.segments[0].start_s, r1.segments[0].end_s) == (1.2, 2.5)
    assert r1.language == "es" and r1.language_probability == 0.96

    # Chunk 2 (30 s later, same source): uses cached language, skipping detect_language!
    tr(audio, source="system", chunk_ts_s=130.0)
    assert len(detects) == 1
    assert len(transcribes) == 2 and transcribes[-1][0] == "es"

    # Different source ("mic") detects independently.
    tr(audio, source="mic", chunk_ts_s=135.0)
    assert len(detects) == 2

    # Low-confidence cached run invalidates cache for next chunk.
    model.avg_logprob = -1.2
    tr(audio, source="system", chunk_ts_s=160.0)
    assert len(detects) == 2  # still used cache on this chunk
    model.avg_logprob = -0.2
    tr(audio, source="system", chunk_ts_s=170.0)
    assert len(detects) == 3  # cache was invalidated, so re-detected

    # Expired cache (>120 s) re-detects.
    tr(audio, source="system", chunk_ts_s=350.0)
    assert len(detects) == 4


def test_spool_orders_system_before_mic_for_close_timestamps(store, tmp_path):
    spool = Spool(tmp_path / "spool")
    heard = "Revisamos el despliegue del servicio de pagos para mañana"

    def write(source, ts):
        key = make_key(source, ts)
        meta = ChunkMeta(key, ts, ts + 4000, source, "ms-teams.exe" if source == "system" else None)
        spool.write_chunk(meta, np.zeros(4 * 16000, dtype=np.float32))
        spool.write_result(ChunkResult(key, "es", 0.95, 4.0, [seg(0.2, 3.8, heard)]))
        return key

    mic_key = write("mic", T0)
    sys_key = write("system", T0 + 1000)
    assert spool.result_keys() == [sys_key, mic_key]

    # Because system ingests first, the mic echo is skipped before insert (only 1 insert).
    assert ingest_results(store, spool, None) == 1
    conn = sqlite3.connect(store.db_path)
    rows = conn.execute("SELECT source FROM audio_segments").fetchall()
    conn.close()
    assert rows == [("system",)]


def test_worker_lock_prevents_duplicate_worker(tmp_path):
    from memorylog.audio.worker import _WorkerLock

    spool = Spool(tmp_path / "spool")
    put_chunk(spool)
    lock = _WorkerLock(spool.root)
    assert lock.acquire()
    try:
        called = []

        def factory():
            called.append(1)
            return fake_transcriber

        assert run_worker(spool, factory, idle_exit_s=0, poll_s=0) == 0
        assert called == []
        assert len(spool.pending_keys()) == 1  # untouched by duplicate worker
    finally:
        lock.release()


def test_echo_between_mic_and_system_keeps_system(store, tmp_path):
    spool = Spool(tmp_path / "spool")
    heard = "Laura comenta que el despliegue de AcmeSync queda para el jueves"

    def chunk(source, start, text, process=None):
        key = make_key(source, start)
        meta = ChunkMeta(key, start, start + 6000, source, process)
        spool.write_chunk(meta, np.zeros(6 * 16000, dtype=np.float32))
        spool.write_result(ChunkResult(key, "es", 0.9, 6.0, [seg(0.5, 5.5, text)]))

    chunk("mic", T0, heard + ".")  # the room mic picks up the remote speaker...
    chunk("mic", T0 + 20_000, "Vale, yo me encargo de revisar el plan de pruebas")  # own voice
    ingest_results(store, spool, None)
    chunk("system", T0 + 1000, heard, "ms-teams.exe")  # ...who also comes through Teams
    ingest_results(store, spool, None)

    conn = sqlite3.connect(store.db_path)
    rows = conn.execute(
        "SELECT source, transcript FROM audio_segments ORDER BY start_ts"
    ).fetchall()
    fts = conn.execute("SELECT count(*) FROM search_fts WHERE kind = 'audio'").fetchone()[0]
    conn.close()
    assert [r[0] for r in rows] == ["system", "mic"]
    assert rows[1][1].startswith("Vale, yo me encargo") and fts == 2

    chunk("mic", T0 + 2000, heard)  # a late mic copy of already-stored system speech
    assert ingest_results(store, spool, None) == 0


def test_hallucination_filter():
    assert keep_segment(seg(0, 1, "Vamos a revisar el presupuesto."))
    assert not keep_segment(seg(0, 1, "  "))
    assert not keep_segment(seg(0, 1, "¡Gracias por ver el vídeo!"))
    assert not keep_segment(seg(0, 1, "¡Gracias!", logprob=-0.2))
    assert not keep_segment(seg(0, 1, "Hasta luego.", logprob=-0.2))
    assert not keep_segment(seg(0, 1, "[Música]", logprob=-0.1))
    assert not keep_segment(seg(0, 1, "(risas)", logprob=-0.1))
    assert not keep_segment(seg(0, 1, "♪ música ♪", logprob=-0.1))
    assert not keep_segment(seg(0, 1, "Thank you."))
    assert not keep_segment(seg(0, 1, "algo", logprob=-1.5, no_speech=0.9))
    # Standalone no_speech_prob ceiling catches high-logprob silence hallucinations
    assert not keep_segment(seg(0, 1, "Seguimos con la demo.", logprob=-0.2, no_speech=0.9))
    assert not keep_segment(seg(0, 1, "la la la la la la", ratio=3.1))
    assert not keep_segment(seg(0, 1, "Und dann bis zum nächsten Mal."))
    assert not keep_segment(seg(0, 1, "Vale.", logprob=-0.9))  # short and unsure
    assert keep_segment(seg(0, 1, "Vale.", logprob=-0.2))  # short but clear
    # Intra-segment phrase repetitions (e.g. "A B A B")
    assert not keep_segment(seg(0, 1, "uno dos uno dos", logprob=-0.2))
    assert not keep_segment(seg(0, 1, "¿Qué es? ¿Qué es? ¿Qué es?", logprob=-0.2))
    # far-field meeting hallucinations seen in real use
    outro = "That's the end of this video. Thank you for watching and see you in the next video."
    assert not keep_segment(seg(0, 1, outro, logprob=-0.9))
    assert not keep_segment(seg(0, 1, "and the rest of the team.", logprob=-1.7), 0.35)
    assert keep_segment(seg(0, 1, "Deberían tener fijado un identificador.", logprob=-0.35), 0.35)
    from memorylog.audio.hallucinations import filter_segments

    kept = filter_segments([seg(0, 1, "Vale."), seg(1, 2, "vale"), seg(2, 3, "Seguimos.")])
    assert [s.text for s in kept] == ["Vale.", "Seguimos."]

    # Inter-segment 2-period phrase repetition ("A", "B", "A", "B")
    alternating = filter_segments(
        [
            seg(0, 1, "Vale."),
            seg(1, 2, "Bueno."),
            seg(2, 3, "Vale."),
            seg(3, 4, "Bueno."),
            seg(4, 5, "Seguimos con el sprint."),
        ]
    )
    assert [s.text for s in alternating] == ["Vale.", "Bueno.", "Vale.", "Seguimos con el sprint."]
