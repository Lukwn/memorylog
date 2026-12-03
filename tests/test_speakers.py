from __future__ import annotations

import logging
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import MIN, T0
from fastapi.testclient import TestClient

from memorylog.audio.ingest import ingest_results
from memorylog.audio.meeting import MeetingDetector, meeting_label
from memorylog.audio.speakers import (
    SpeakerProfile,
    cluster_unknown_embeddings,
    compute_centroid,
    compute_fbank,
    cosine_similarity,
    match_speaker,
    pack_embedding,
    unpack_embedding,
)
from memorylog.audio.spool import ChunkMeta, Spool, make_key
from memorylog.audio.worker import drain, whisper_transcriber
from memorylog.cli import main
from memorylog.config import (
    DEFAULT_CONFIG_TOML,
    AudioConfig,
    SpeakersConfig,
    TimelineConfig,
    load_settings,
)
from memorylog.db import speakers as spk_db
from memorylog.db.queries import Reader
from memorylog.db.store import Store
from memorylog.mcp_server import Tools
from memorylog.timeline import annotate_meeting_speakers, merge_audio
from memorylog.ui import server as ui_server


def _unit_vec(seed: int, dim: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _perturbed_vec(base: np.ndarray, noise_seed: int, scale: float = 0.015) -> np.ndarray:
    rng = np.random.default_rng(noise_seed)
    v = base + scale * rng.normal(size=base.shape).astype(np.float32)
    return v / np.linalg.norm(v)


def test_compute_fbank_and_vector_math():
    assert compute_fbank(np.zeros(200, dtype=np.float32)) is None

    t = np.linspace(0, 1.0, 16_000, endpoint=False, dtype=np.float32)
    wav = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 440 * t)
    feats = compute_fbank(wav)
    assert feats is not None
    assert feats.ndim == 2 and feats.shape[1] == 80 and feats.shape[0] > 90
    assert np.all(np.isfinite(feats))
    # Utterance-level CMN keeps per-bin mean near zero.
    assert np.max(np.abs(feats.mean(axis=0))) < 1e-4

    v1 = _unit_vec(1)
    v2 = _unit_vec(2)
    blob = pack_embedding(v1 * 3.0)
    unpacked = unpack_embedding(blob)
    assert np.allclose(unpacked, v1, atol=1e-5)
    assert cosine_similarity(v1, v1) == pytest.approx(1.0, abs=1e-5)
    assert abs(cosine_similarity(v1, v2)) < 0.35

    cent = compute_centroid([v1, _perturbed_vec(v1, 10, 0.008)], weights=[1.0, 2.0])
    assert cosine_similarity(cent, v1) > 0.98

    profiles = [SpeakerProfile(1, "Carlos", v1), SpeakerProfile(2, "Ibai", v2)]
    matched, score = match_speaker(_perturbed_vec(v1, 11, 0.01), profiles, threshold=0.55)
    assert matched == 1 and score > 0.85

    # Too far from all profiles -> None
    matched_none, _ = match_speaker(_unit_vec(99), profiles, threshold=0.55)
    assert matched_none is None

    # Ambiguous tie between two equidistant profiles below high-confidence override -> None
    mid = compute_centroid([v1, v2])
    amb_id, _ = match_speaker(mid, profiles, threshold=0.65, margin=0.05)
    assert amb_id is None


def test_cluster_unknown_embeddings_separates_voices_in_order():
    a = _unit_vec(10)
    b = _unit_vec(20)
    c = _unit_vec(30)
    items = [
        (1, _perturbed_vec(a, 101)),
        (2, _perturbed_vec(b, 102)),
        (3, _perturbed_vec(a, 103)),
        (4, _perturbed_vec(c, 104)),
        (5, _perturbed_vec(b, 105)),
    ]
    labels = cluster_unknown_embeddings(items, threshold=0.58)
    assert labels == {1: "Voz 1", 2: "Voz 2", 3: "Voz 1", 4: "Voz 3", 5: "Voz 2"}


def test_global_worker_and_ingest_extract_embeddings_across_all_apps(store, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    carlos_vec = _unit_vec(7)
    gamer_vec = _unit_vec(8)

    # Enroll Carlos beforehand; leave gamer_vec unknown (e.g. YouTube/game voice chat).
    spk_db.enroll_embedding(store.db_path, "Carlos", carlos_vec, duration_ms=2000)

    class FakeModel:
        def __init__(self, label_text: str):
            self.label_text = label_text

        def detect_language(self, audio=None):
            return "es", 0.99, [("es", 0.99)]

        def transcribe(self, samples, language=None, **kw):
            s = SimpleNamespace(
                start=0.0,
                end=1.6,
                text=self.label_text,
                avg_logprob=-0.15,
                no_speech_prob=0.02,
                compression_ratio=1.1,
            )
            info = SimpleNamespace(language="es", language_probability=0.99, duration=1.6)
            return iter([s]), info

    class FakeEmbedder:
        def __init__(self):
            self.calls = 0

        def embed(self, samples):
            self.calls += 1
            # Distinguish audio by first sample tag.
            return carlos_vec if samples[0] > 0.25 else gamer_vec

    embedder = FakeEmbedder()
    spool = Spool(tmp_path / "spool")
    pass_vad = lambda s, _: [{"start": 0, "end": s.size}]  # noqa: E731

    # 1. Chrome (e.g. YouTube video) -> system audio MUST still extract embedding & identify Carlos!
    tr_yt = whisper_transcriber(
        FakeModel("Bienvenidos al análisis del parche."),
        AudioConfig(),
        vad=pass_vad,
        embedder=embedder,
        min_speaker_segment_s=0.8,
    )
    k_yt = make_key("system", T0)
    spool.write_chunk(
        ChunkMeta(k_yt, T0, T0 + 2000, "system", "chrome.exe"),
        np.full(32_000, 0.5, dtype=np.float32),
    )
    assert drain(spool, tr_yt) == 1

    # 2. League of Legends voice chat -> system audio extracts embedding even without profile.
    tr_lol = whisper_transcriber(
        FakeModel("Gankeo bot en diez segundos."),
        AudioConfig(),
        vad=pass_vad,
        embedder=embedder,
        min_speaker_segment_s=0.8,
    )
    k_lol = make_key("system", T0 + 10_000)
    spool.write_chunk(
        ChunkMeta(k_lol, T0 + 10_000, T0 + 12_000, "system", "League of Legends.exe"),
        np.full(32_000, 0.1, dtype=np.float32),
    )
    assert drain(spool, tr_lol) == 1

    # 3. Mic chunk -> skips speaker embedder (user's own voice).
    calls_before_mic = embedder.calls
    k_mic = make_key("mic", T0 + 20_000)
    spool.write_chunk(
        ChunkMeta(k_mic, T0 + 20_000, T0 + 22_000, "mic", None),
        np.full(32_000, 0.5, dtype=np.float32),
    )
    assert drain(spool, tr_lol) == 1
    assert embedder.calls == calls_before_mic

    assert ingest_results(store, spool, None, speakers_enabled=True, speaker_threshold=0.55) == 3

    r = Reader(store.db_path)
    segs = r.audio_between(T0 - 1000, T0 + 30_000)
    recent_unid = r.recent_unidentified_audio(10)
    r.close()
    assert len(segs) == 3
    assert segs[0].source_process == "chrome.exe" and segs[0].speaker_name == "Carlos"
    assert segs[0].has_embedding is True
    assert segs[1].source_process == "League of Legends.exe" and segs[1].speaker_name is None
    assert segs[1].has_embedding is True
    assert segs[2].source == "mic" and segs[2].has_embedding is False
    assert [s.id for s in recent_unid] == [segs[1].id]

    # Privacy check: speaker name and transcript never hit logs.
    assert "Carlos" not in caplog.text
    assert "parche" not in caplog.text
    assert "Gankeo" not in caplog.text


def test_speaker_db_crud_assign_reidentify_and_purge(store):
    v_a = _unit_vec(31)
    v_b = _unit_vec(32)
    store.add_audio_segments(
        "c1",
        "system",
        "Discord.exe",
        "es",
        [
            (
                T0,
                T0 + 2000,
                "Vamos dragón",
                0.9,
                None,
                None,
                pack_embedding(_perturbed_vec(v_a, 1)),
            ),
            (
                T0 + 3000,
                T0 + 5000,
                "No tengo flash",
                0.9,
                None,
                None,
                pack_embedding(_perturbed_vec(v_b, 2)),
            ),
            (
                T0 + 6000,
                T0 + 8000,
                "Push medio ahora",
                0.9,
                None,
                None,
                pack_embedding(_perturbed_vec(v_a, 3)),
            ),
        ],
    )
    r = Reader(store.db_path)
    segs = r.audio_between(T0 - 100, T0 + 10_000)
    r.close()

    # Assign segment 1 to "Ibai", enroll its embedding, and re-identify the rest.
    res = spk_db.assign_segments(
        store.db_path,
        [segs[0].id],
        speaker_name="Ibai",
        enroll=True,
        reidentify_all=True,
        threshold=0.55,
    )
    assert res["speaker_name"] == "Ibai"
    assert res["assigned"] == 1
    assert res["enrolled"] == 1
    assert res["reidentified"] == 1  # segs[2] matched automatically, segs[1] did not

    # Manual label is preserved even if reidentify(only_unassigned=False) runs with another voice.
    spk_db.enroll_embedding(store.db_path, "Marcos", v_b, duration_ms=2000)
    updated = spk_db.reidentify_segments(store.db_path, only_unassigned=False, threshold=0.55)
    assert updated == 1  # segs[1] -> Marcos; segs[0] stays manual Ibai

    # Create/rename/merge/unassign/delete
    tmp = spk_db.create_speaker(store.db_path, "Ibai_alt")
    assert spk_db.rename_speaker(store.db_path, tmp.id, "Ibai 2") is True
    moved = spk_db.merge_speakers(store.db_path, res["speaker_id"], tmp.id)
    assert moved == 2

    # Unassign segs[0] clears manual label and its sample
    assert spk_db.unassign_segments(store.db_path, [segs[0].id]) == 1

    # Purge removes segs[2] and updates speaker_samples/centroid cleanly
    summary = store.purge(start_ms=T0 + 5500, end_ms=T0 + 9000, dry_run=False)
    assert summary.audio_segments == 1

    # Delete remaining speaker
    assert spk_db.delete_speaker(store.db_path, tmp.id) is True
    r2 = Reader(store.db_path)
    assert [s.name for s in r2.speakers_list()] == ["Marcos"]
    r2.close()


def test_timeline_mcp_and_discord_meeting_detection(store):
    d = MeetingDetector(
        AudioConfig(),
        mic_users=lambda: ["discord.exe"],
        window_titles=lambda _: [],
    )
    assert d.detect() == "discord.exe"
    assert meeting_label("Discord.exe") == "Discord"

    mid = store.open_meeting(T0, "Discord")
    store.touch_meeting(mid, T0 + 10 * MIN, closed=True)

    v1 = _unit_vec(41)
    v2 = _unit_vec(42)
    spk_db.enroll_embedding(store.db_path, "Lucas", v1, duration_ms=2000)
    sp_lucas = spk_db.get_speaker_by_name(store.db_path, "Lucas")
    assert sp_lucas is not None

    store.add_audio_segments(
        "m1",
        "system",
        "Discord.exe",
        "es",
        [
            (T0 + 1000, T0 + 3000, "Hola gente.", 0.9, sp_lucas.id, 0.92, pack_embedding(v1)),
            # Adjacent in time but different (unknown) speaker -> MUST NOT merge with Lucas!
            (T0 + 3100, T0 + 5000, "Buenas tardes.", 0.9, None, None, pack_embedding(v2)),
        ],
    )
    store.add_audio_segments("m2", "mic", None, "es", [(T0 + 6000, T0 + 8000, "¿Listos?", 0.9)])

    r = Reader(store.db_path)
    audio = r.audio_between(T0, T0 + 10 * MIN)
    embs = r.audio_embeddings_between(T0, T0 + 10 * MIN)
    r.close()
    annotated, clusters = annotate_meeting_speakers(audio, embs, self_name="Tú")
    spans = merge_audio(annotated, 2000)
    assert [sp.who for sp in spans] == ["Lucas", "Voz 1", "Tú"]
    assert list(clusters.values()) == ["Voz 1"]

    t = Tools(db_path=store.db_path, cfg=TimelineConfig(), speakers_cfg=SpeakersConfig())
    tr = t.get_meeting_transcript(mid)
    assert "Lucas (es): Hola gente." in tr
    assert "Voz 1 (es): Buenas tardes." in tr
    assert "Tú (es): ¿Listos?" in tr

    assert "Lucas" in t.get_speakers()
    assert "Hola gente." in t.get_audio_transcript("2026-09-30", speaker="Lucas")
    assert "Buenas tardes." not in t.get_audio_transcript("2026-09-30", speaker="Lucas")
    assert "[Hola] gente." in t.search("Hola", speaker="Lucas")
    assert t.search("Buenas", speaker="Lucas") == "Sin resultados."


def test_cli_speakers_commands(tmp_path, capsys):
    data_dir = tmp_path / "data"
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        f'[storage]\ndata_dir = "{data_dir.as_posix()}"\n'
        "[audio]\nenabled = false\n[ocr]\nenabled = false\n",
        encoding="utf-8",
    )
    store = Store(data_dir / "memorylog.db")
    v = _unit_vec(55)
    store.add_audio_segments(
        "k1",
        "system",
        "chrome.exe",
        "es",
        [(T0, T0 + 2000, "Prueba", 0.9, None, None, pack_embedding(v))],
    )
    spk_db.enroll_embedding(data_dir / "memorylog.db", "Ana", v, duration_ms=2000)
    store.close()

    assert main(["--config", str(cfg_path), "speakers", "status"]) == 0
    assert "Perfiles registrados: 1" in capsys.readouterr().out

    assert main(["--config", str(cfg_path), "speakers", "list"]) == 0
    assert "Ana" in capsys.readouterr().out

    assert main(["--config", str(cfg_path), "speakers", "reidentify"]) == 0
    assert "1 segmento(s) actualizado(s)" in capsys.readouterr().out

    assert main(["--config", str(cfg_path), "speakers", "rename", "Ana", "Ana Maria"]) == 0
    assert "Ana Maria" in capsys.readouterr().out

    assert main(["--config", str(cfg_path), "speakers", "delete", "Ana Maria", "--yes"]) == 0
    assert "eliminado" in capsys.readouterr().out


def test_ui_speakers_endpoints_and_day_meeting_labeling(tmp_path):
    TOKEN, CSRF = "tok", "csrf-tok"
    data_dir = tmp_path / "data"
    config = tmp_path / "config.toml"
    config.write_text(
        DEFAULT_CONFIG_TOML.replace(
            '# data_dir = "D:/memorylog"', f'data_dir = "{data_dir.as_posix()}"'
        ),
        encoding="utf-8",
    )
    settings = load_settings(config, create=False)
    settings.paths.ensure()
    store = Store(settings.paths.db)
    mid = store.open_meeting(T0, "Discord")
    store.touch_meeting(mid, T0 + 10 * MIN, closed=True)
    v1 = _unit_vec(61)
    v2 = _unit_vec(62)
    store.add_audio_segments(
        "u1",
        "system",
        "Discord.exe",
        "es",
        [
            (T0 + 1000, T0 + 3000, "Rushing mid", 0.9, None, None, pack_embedding(v1)),
            (T0 + 4000, T0 + 6000, "Ward río", 0.9, None, None, pack_embedding(v2)),
            (
                T0 + 7000,
                T0 + 9000,
                "Voy para allá",
                0.9,
                None,
                None,
                pack_embedding(_perturbed_vec(v1, 7)),
            ),
        ],
    )
    store.close()

    app = ui_server.create_app(settings, config, TOKEN, CSRF, {"testserver"})
    client = TestClient(app)
    assert client.get(f"/day?t={TOKEN}", follow_redirects=False).status_code == 303

    assert client.get("/speakers").status_code == 200

    # Meeting detail includes clustered unknown voices and participants
    md = client.get(f"/api/meetings/{mid}").json()
    assert [p["label"] for p in md["participants"]] == ["Voz 1", "Voz 2"]
    first_seg_ids = md["transcript"][0]["segment_ids"]
    assert md["transcript"][0]["cluster_id"] == "Voz 1"
    assert len(md["transcript"][0]["cluster_segment_ids"]) == 2

    # CSRF enforced
    assert (
        client.post(
            "/api/speakers/assign", json={"segment_ids": first_seg_ids, "speaker_name": "Pedro"}
        ).status_code
        == 403
    )

    # Assign & enroll & reidentify via UI endpoint
    r = client.post(
        "/api/speakers/assign",
        json={
            "segment_ids": first_seg_ids,
            "speaker_name": "Pedro",
            "enroll": True,
            "reidentify_start": T0,
            "reidentify_end": T0 + 10 * MIN,
        },
        headers={"x-csrf-token": CSRF},
    )
    assert r.status_code == 200 and r.json()["ok"] is True
    assert r.json()["reidentified"] == 1

    # Day API exposes segment_ids & speaker_name for labeling from any app
    day_audio = client.get("/api/day?date=2026-09-30").json()["audio"]
    assert day_audio[0]["speaker_name"] == "Pedro"
    assert day_audio[0]["has_embedding"] is True

    # Speakers API lists Pedro and remaining unidentified segment
    spk_api = client.get("/api/speakers").json()
    assert [s["name"] for s in spk_api["speakers"]] == ["Pedro"]
    assert len(spk_api["recent_unidentified"]) == 1
    assert spk_api["recent_unidentified"][0]["text"] == "Ward río"

    sp_id = spk_api["speakers"][0]["id"]
    assert (
        client.post(
            f"/api/speakers/{sp_id}/rename",
            json={"name": "Pedro G"},
            headers={"x-csrf-token": CSRF},
        ).status_code
        == 200
    )

    # Enroll via raw WAV upload (monkeypatching ONNX embedder + model check)
    import io
    import wave

    from memorylog.audio import speakers as spk_audio

    class FakeWavEmbedder:
        def __init__(self, *a, **kw):
            pass

        def embed(self, _samples):
            return v2

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(spk_audio, "is_speaker_model_present", lambda *_a: True)
    monkeypatch.setattr(spk_audio, "OnnxSpeakerEmbedder", FakeWavEmbedder)
    try:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16_000)
            wf.writeframes(np.zeros(16_000, dtype=np.int16).tobytes())
        r_wav = client.post(
            "/api/speakers/enroll-wav?name=Sergio",
            content=buf.getvalue(),
            headers={"x-csrf-token": CSRF, "content-type": "audio/wav"},
        )
        assert r_wav.status_code == 200 and r_wav.json()["speaker"]["name"] == "Sergio"
        sergio_id = r_wav.json()["speaker"]["id"]
    finally:
        monkeypatch.undo()

    # Merge Pedro G into Sergio
    r_merge = client.post(
        f"/api/speakers/{sp_id}/merge",
        json={"target_id": sergio_id},
        headers={"x-csrf-token": CSRF},
    )
    assert r_merge.status_code == 200 and r_merge.json()["moved"] == 2

    assert (
        client.post(
            f"/api/speakers/{sergio_id}/delete",
            json={},
            headers={"x-csrf-token": CSRF},
        ).status_code
        == 200
    )
    assert client.get("/api/speakers").json()["speakers"] == []

    # Verify DB schema version stayed intact
    conn = sqlite3.connect(settings.paths.db)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 9
    conn.close()


def test_mcp_label_speaker_rename_unidentified_and_update_meeting(store):
    mid = store.open_meeting(T0, "Discord")
    store.touch_meeting(mid, T0 + 10 * MIN, closed=True)

    v1 = _unit_vec(71)
    v2 = _unit_vec(72)
    store.add_audio_segments(
        "c1",
        "system",
        "Discord.exe",
        "es",
        [
            (T0 + 1000, T0 + 3000, "Vamos barón", 0.9, None, None, pack_embedding(v1)),
            (T0 + 4000, T0 + 6000, "No tengo ulti", 0.9, None, None, pack_embedding(v2)),
            (
                T0 + 7000,
                T0 + 9000,
                "Yo tankeo primero",
                0.9,
                None,
                None,
                pack_embedding(_perturbed_vec(v1, 8)),
            ),
        ],
    )
    # Non-meeting YouTube audio from the same day with v2 voice
    store.add_audio_segments(
        "c2",
        "system",
        "chrome.exe",
        "es",
        [
            (
                T0 + 20 * MIN,
                T0 + 21 * MIN,
                "Análisis del parche",
                0.9,
                None,
                None,
                pack_embedding(v2),
            )
        ],
    )

    t = Tools(db_path=store.db_path, cfg=TimelineConfig(), speakers_cfg=SpeakersConfig())

    # 1. Transcript shows Voz 1 / Voz 2 + hint + optional segment IDs
    tr = t.get_meeting_transcript(mid, include_ids=True)
    assert "Voces sin identificar: Voz 1 (2 seg.), Voz 2 (1 seg.)" in tr
    assert "[#" in tr

    # 2. Label Voz 1 in meeting via MCP -> enrolls & updates meeting transcript
    res = t.label_speaker(name="Carlos", meeting_id=mid, voice_label="Voz 1")
    assert "Carlos" in res
    tr_after = t.get_meeting_transcript(mid)
    assert "Carlos (es): Vamos barón" in tr_after
    assert "Carlos (es): Yo tankeo primero" in tr_after
    assert "Voz 1" in tr_after  # remaining unknown voice re-clusters to Voz 1

    # 3. Discover unidentified segments across any app (now only Voz 1 / v2 segments remain)
    unid = t.get_unidentified_voices("2026-09-30")
    assert "chrome.exe" in unid and "Análisis del parche" in unid
    assert "Vamos barón" not in unid

    # Extract Chrome segment ID using include_ids=True and label it globally
    yt_tr = t.get_audio_transcript("2026-09-30", include_ids=True)
    yt_line = next(line for line in yt_tr.splitlines() if "Análisis del parche" in line)
    yt_id = int(yt_line.split("[#", 1)[1].split("]", 1)[0].split(",")[0])
    res_yt = t.label_speaker(name="Ibai", segment_ids=[yt_id])
    assert "Ibai" in res_yt and "1 re-identificado" in res_yt

    # Both Discord and Chrome segments for v2 are now Ibai
    assert t.get_unidentified_voices("2026-09-30").startswith("No hay segmentos")
    assert "Perfil de voz 'Carlos' renombrado a 'Carlitos'." == t.rename_speaker(
        "Carlos", "Carlitos"
    )

    # 4. Update meeting title & summary/notes partially and verify preservation
    assert "Indica al menos" in t.update_meeting(mid)
    assert "No existe la reunión #999" in t.update_meeting(999, title="x")
    u1 = t.update_meeting(mid, title="Partida Clash vs Team B")
    assert "título: «Partida Clash vs Team B»" in u1
    u2 = t.update_meeting(mid, notes="- Ganamos barón minuto 24\n- Buen combo bot")
    assert "título: «Partida Clash vs Team B»" in u2 and "notas:" in u2

    tr_final = t.get_meeting_transcript(mid)
    assert "Partida Clash vs Team B" in tr_final
    assert "Notas: - Ganamos barón minuto 24" in tr_final
    assert "Carlitos (es): Vamos barón" in tr_final
    assert "Ibai (es): No tengo ulti" in tr_final

    # Clear notes only, preserving title
    u3 = t.update_meeting(mid, notes="")
    assert "notas borradas" in u3 and "Partida Clash vs Team B" in u3
