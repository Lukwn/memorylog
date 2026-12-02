import logging
import sqlite3

import numpy as np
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
    assert spool.pending_keys() == []  # the failing chunk got an empty result
    assert run_worker(spool, lambda: fake_transcriber, idle_exit_s=0, poll_s=0) == 0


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
            calls.append((language, kw.get("hotwords")))
            info = SimpleNamespace(
                language=language or "de",
                language_probability=0.6,
                duration=1.0,
                all_language_probs=[("de", 0.6), ("en", 0.25), ("es", 0.15)],
            )
            return iter([]), info

    cfg = AudioConfig(vocabulary=["AcmeSync", "Redwood"])
    result = whisper_transcriber(FakeModel(), cfg)(np.zeros(16000, dtype=np.float32))
    # detected German; English is the best allowed but only 0.25 sure -> preferred Spanish
    assert calls == [(None, "AcmeSync, Redwood"), ("es", "AcmeSync, Redwood")]
    assert result.language == "es"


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
    assert not keep_segment(seg(0, 1, "Thank you."))
    assert not keep_segment(seg(0, 1, "algo", logprob=-1.5, no_speech=0.9))
    assert not keep_segment(seg(0, 1, "la la la la la la", ratio=3.1))
    assert not keep_segment(seg(0, 1, "Und dann bis zum nächsten Mal."))
    assert not keep_segment(seg(0, 1, "Gracias.", logprob=-0.9))  # short and unsure
    assert keep_segment(seg(0, 1, "Gracias.", logprob=-0.2))  # short but clear
    # far-field meeting hallucinations seen in real use
    outro = "That's the end of this video. Thank you for watching and see you in the next video."
    assert not keep_segment(seg(0, 1, outro, logprob=-0.9))
    assert not keep_segment(seg(0, 1, "and the rest of the team.", logprob=-1.7), 0.35)
    assert keep_segment(seg(0, 1, "Deberían tener fijado un identificador.", logprob=-0.35), 0.35)
    from memorylog.audio.hallucinations import filter_segments

    kept = filter_segments([seg(0, 1, "Gracias."), seg(1, 2, "gracias"), seg(2, 3, "Seguimos.")])
    assert [s.text for s in kept] == ["Gracias.", "Seguimos."]
