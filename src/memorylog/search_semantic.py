"""Local ONNX text embeddings and vector search over transcripts and meeting notes."""

from __future__ import annotations

import logging
import os
import shutil
import sqlite3
from pathlib import Path
from typing import Protocol

import numpy as np

from memorylog.db.queries import AudioSegmentRow, MeetingRow, Reader, SearchHit
from memorylog.db.schema import connect
from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

DEFAULT_SEMANTIC_MODEL = "multilingual-e5-small"

SEMANTIC_MODELS: dict[str, dict[str, object]] = {
    "multilingual-e5-small": {
        "repo": "Xenova/multilingual-e5-small",
        "onnx": "onnx/model_quantized.onnx",
        "tokenizer": "tokenizer.json",
        "dim": 384,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "score_floor": 0.768,
        "score_ceil": 0.90,
        "size_mb": 135,
        "description": "E5 multilingüe pequeño (384-D, int8, ideal ES/EN)",
    },
    "multilingual-minilm": {
        "repo": "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
        "onnx": "onnx/model_quantized.onnx",
        "tokenizer": "tokenizer.json",
        "dim": 384,
        "query_prefix": "",
        "passage_prefix": "",
        "score_floor": 0.0,
        "score_ceil": 1.0,
        "size_mb": 113,
        "description": "MiniLM L12 multilingüe (384-D, int8, más ligero)",
    },
}

_MIN_AUDIO_CHARS = 25
_MIN_AUDIO_WORDS = 4
_MAX_SEQ_LEN = 256


def _is_indexable_audio(text: str | None) -> bool:
    clean = (text or "").strip()
    return len(clean) >= _MIN_AUDIO_CHARS and len(clean.split()) >= _MIN_AUDIO_WORDS


def calibrate_score(raw_cosine: float, model_name: str) -> float:
    """Rescale model-specific raw cosine similarity into an intuitive [0, 1] range."""
    spec = SEMANTIC_MODELS.get(model_name, {})
    floor = float(spec.get("score_floor", 0.0))
    ceil = float(spec.get("score_ceil", 1.0))
    if ceil <= floor:
        return max(0.0, min(1.0, raw_cosine))
    scaled = (raw_cosine - floor) / (ceil - floor)
    return max(0.0, min(1.0, scaled))


class TextEmbedder(Protocol):
    model_name: str
    dim: int

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def semantic_model_dir(models_root: Path, model_name: str = DEFAULT_SEMANTIC_MODEL) -> Path:
    return models_root / "semantic" / model_name


def is_semantic_model_present(models_root: Path, model_name: str = DEFAULT_SEMANTIC_MODEL) -> bool:
    d = semantic_model_dir(models_root, model_name)
    return (d / "model_quantized.onnx").is_file() and (d / "tokenizer.json").is_file()


def download_semantic_model(models_root: Path, model_name: str = DEFAULT_SEMANTIC_MODEL) -> Path:
    """Download quantized ONNX semantic model + tokenizer to `models/semantic/<name>/`."""
    spec = SEMANTIC_MODELS.get(model_name)
    if spec is None:
        supported = ", ".join(SEMANTIC_MODELS)
        raise ValueError(f"Modelo semántico desconocido '{model_name}'. Disponibles: {supported}.")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import hf_hub_download

    dest_dir = semantic_model_dir(models_root, model_name)
    dest_dir.mkdir(parents=True, exist_ok=True)
    repo = str(spec["repo"])
    # Download into data_dir (not the global HF cache) so purging data_dir removes it.
    staging = dest_dir / ".download"
    try:
        onnx_src = Path(
            hf_hub_download(repo_id=repo, filename=str(spec["onnx"]), local_dir=str(staging))
        )
        tok_src = Path(
            hf_hub_download(repo_id=repo, filename=str(spec["tokenizer"]), local_dir=str(staging))
        )
        shutil.copy2(onnx_src, dest_dir / "model_quantized.onnx")
        shutil.copy2(tok_src, dest_dir / "tokenizer.json")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return dest_dir


def pack_vector(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr.astype("<f4", copy=False).tobytes()


def unpack_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=False)


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (mat / norms).astype(np.float32)


class OnnxTextEmbedder:
    """Local offline text embedder backed by tokenizers + ONNX Runtime."""

    def __init__(
        self,
        model_dir: Path,
        model_name: str = DEFAULT_SEMANTIC_MODEL,
        *,
        cpu_threads: int = 2,
    ) -> None:
        onnx_path = model_dir / "model_quantized.onnx"
        tok_path = model_dir / "tokenizer.json"
        if not onnx_path.is_file() or not tok_path.is_file():
            raise FileNotFoundError(f"Semantic model files missing in {model_dir}")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_name = model_name
        spec = SEMANTIC_MODELS.get(model_name, {})
        self.dim = int(spec.get("dim", 384))
        self._query_prefix = str(spec.get("query_prefix", ""))
        self._passage_prefix = str(spec.get("passage_prefix", ""))

        tok = Tokenizer.from_file(str(tok_path))
        pad_id = tok.token_to_id("<pad>")
        pad_tok = "<pad>"
        if pad_id is None:
            pad_id = tok.token_to_id("[PAD]")
            pad_tok = "[PAD]"
        if pad_id is None:
            pad_id = 0
        tok.enable_truncation(max_length=_MAX_SEQ_LEN)
        tok.enable_padding(pad_id=pad_id, pad_token=pad_tok)
        self._tok = tok

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(cpu_threads))
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_names = {i.name for i in self._session.get_inputs()}

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        encs = self._tok.encode_batch(texts)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {}
        if "input_ids" in self._input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
        outputs = self._session.run(None, feeds)
        hidden = np.asarray(outputs[0], dtype=np.float32)
        mask = attention_mask.astype(np.float32)[:, :, None]
        summed = np.sum(hidden * mask, axis=1)
        counts = np.maximum(np.sum(mask, axis=1), 1e-9)
        pooled = summed / counts
        return _l2_normalize_rows(pooled)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        prefixed = [f"{self._passage_prefix}{t}" for t in texts]
        return self._encode_batch(prefixed)

    def embed_query(self, text: str) -> np.ndarray:
        mat = self._encode_batch([f"{self._query_prefix}{text}"])
        return mat[0]


def _meeting_text(
    title: str | None, notes: str | None, app: str | None, service: str | None
) -> str:
    parts = [p.strip() for p in (title, notes) if p and p.strip()]
    if not parts:
        return ""
    label = (service or app or "").strip()
    if label:
        parts.insert(0, label)
    return " — ".join(parts)


def semantic_stats(db_path: Path, model_name: str = DEFAULT_SEMANTIC_MODEL) -> dict[str, int | str]:
    if not db_path.exists():
        return {
            "schema_ready": 0,
            "model": model_name,
            "indexed_audio": 0,
            "total_audio": 0,
            "indexed_meetings": 0,
            "total_meetings": 0,
        }
    conn = connect(db_path, readonly=True)
    try:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version >= 2:
            raw_audio = conn.execute(
                "SELECT transcript FROM audio_segments WHERE LENGTH(TRIM(transcript)) >= ?",
                (_MIN_AUDIO_CHARS,),
            ).fetchall()
            total_audio = sum(1 for r in raw_audio if _is_indexable_audio(r["transcript"]))
        else:
            total_audio = 0
        total_meetings = (
            int(
                conn.execute(
                    "SELECT count(*) FROM meetings"
                    " WHERE LENGTH(TRIM(COALESCE(title, ''))) > 0"
                    " OR LENGTH(TRIM(COALESCE(notes, ''))) > 0"
                ).fetchone()[0]
            )
            if version >= 6
            else 0
        )
        if version < 8:
            return {
                "schema_ready": 0,
                "model": model_name,
                "indexed_audio": 0,
                "total_audio": total_audio,
                "indexed_meetings": 0,
                "total_meetings": total_meetings,
            }
        idx_audio = int(
            conn.execute(
                "SELECT count(*) FROM semantic_embeddings WHERE kind = 'audio' AND model = ?",
                (model_name,),
            ).fetchone()[0]
        )
        idx_meetings = int(
            conn.execute(
                "SELECT count(*) FROM semantic_embeddings WHERE kind = 'meeting' AND model = ?",
                (model_name,),
            ).fetchone()[0]
        )
        return {
            "schema_ready": 1,
            "model": model_name,
            "indexed_audio": idx_audio,
            "total_audio": total_audio,
            "indexed_meetings": idx_meetings,
            "total_meetings": total_meetings,
        }
    finally:
        conn.close()


def index_semantic_db(
    db_path: Path,
    embedder: TextEmbedder,
    *,
    batch_size: int = 32,
    max_items: int | None = None,
) -> dict[str, int]:
    """Compute and store missing semantic embeddings for audio segments & annotated meetings."""
    conn = connect(db_path)
    try:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version < 8:
            raise RuntimeError("La base de datos aún no tiene esquema v8 (reinicia el colector).")
        stale_ids = [
            int(r["ref_id"])
            for r in conn.execute(
                "SELECT se.ref_id, a.transcript FROM semantic_embeddings se"
                " LEFT JOIN audio_segments a ON a.id = se.ref_id"
                " WHERE se.kind = 'audio'"
            ).fetchall()
            if not _is_indexable_audio(r["transcript"])
        ]
        if stale_ids:
            with conn:
                for i in range(0, len(stale_ids), 500):
                    batch_ids = stale_ids[i : i + 500]
                    ph = ",".join("?" * len(batch_ids))
                    conn.execute(
                        "DELETE FROM semantic_embeddings"
                        f" WHERE kind = 'audio' AND ref_id IN ({ph})",
                        batch_ids,
                    )

        raw_audio_rows = conn.execute(
            "SELECT a.id, a.start_ts, a.transcript"
            " FROM audio_segments a"
            " LEFT JOIN semantic_embeddings se"
            " ON se.kind = 'audio' AND se.ref_id = a.id AND se.model = ?"
            " WHERE se.ref_id IS NULL AND LENGTH(TRIM(a.transcript)) >= ?"
            " ORDER BY a.start_ts DESC",
            (embedder.model_name, _MIN_AUDIO_CHARS),
        ).fetchall()
        audio_rows = [r for r in raw_audio_rows if _is_indexable_audio(r["transcript"])]

        # Meetings first: they are few and user-written (titles/notes edited from the
        # UI or by an LLM), so a bounded run never starves them behind an audio backlog.
        limit = int(max_items) if max_items is not None and max_items > 0 else None
        m_lim = f" LIMIT {limit}" if limit is not None else ""
        meet_rows: list[sqlite3.Row] = conn.execute(
            "SELECT m.id, m.start_ts, m.app, m.service, m.title, m.notes"
            " FROM meetings m"
            " LEFT JOIN semantic_embeddings se"
            " ON se.kind = 'meeting' AND se.ref_id = m.id AND se.model = ?"
            " WHERE se.ref_id IS NULL"
            " AND (LENGTH(TRIM(COALESCE(m.title, ''))) > 0"
            " OR LENGTH(TRIM(COALESCE(m.notes, ''))) > 0)"
            " ORDER BY m.start_ts DESC" + m_lim,
            (embedder.model_name,),
        ).fetchall()
        if limit is not None:
            audio_rows = audio_rows[: max(0, limit - len(meet_rows))]

        n_audio = 0
        for i in range(0, len(audio_rows), batch_size):
            batch = audio_rows[i : i + batch_size]
            vecs = embedder.embed_passages([str(r["transcript"]).strip() for r in batch])
            with conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO semantic_embeddings"
                    " (kind, ref_id, ts, model, embedding) VALUES ('audio', ?, ?, ?, ?)",
                    [
                        (
                            int(r["id"]),
                            int(r["start_ts"]),
                            embedder.model_name,
                            pack_vector(vecs[j]),
                        )
                        for j, r in enumerate(batch)
                    ],
                )
            n_audio += len(batch)

        n_meeting = 0
        filtered_meets = [
            (r, _meeting_text(r["title"], r["notes"], r["app"], r["service"])) for r in meet_rows
        ]
        filtered_meets = [(r, txt) for r, txt in filtered_meets if txt]
        for i in range(0, len(filtered_meets), batch_size):
            batch = filtered_meets[i : i + batch_size]
            vecs = embedder.embed_passages([txt for _, txt in batch])
            with conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO semantic_embeddings"
                    " (kind, ref_id, ts, model, embedding) VALUES ('meeting', ?, ?, ?, ?)",
                    [
                        (
                            int(r["id"]),
                            int(r["start_ts"]),
                            embedder.model_name,
                            pack_vector(vecs[j]),
                        )
                        for j, (r, _) in enumerate(batch)
                    ],
                )
            n_meeting += len(batch)

        return {"audio": n_audio, "meeting": n_meeting, "total": n_audio + n_meeting}
    finally:
        conn.close()


def semantic_search(
    db_path: Path,
    query: str,
    embedder: TextEmbedder,
    *,
    start_ts: int | None = None,
    end_ts: int | None = None,
    kinds: tuple[str, ...] | None = None,
    app: str | None = None,
    speaker: str | None = None,
    limit: int = 50,
    min_score: float = 0.35,
) -> list[tuple[SearchHit, float]]:
    """Run cosine-similarity search over stored semantic embeddings."""
    clean_q = query.strip()
    if not clean_q or not db_path.exists():
        return []
    if kinds is not None and not any(k in ("audio", "meeting") for k in kinds):
        return []

    target_kinds: tuple[str, ...]
    if speaker and speaker.strip():
        target_kinds = ("audio",)
    elif kinds is None:
        target_kinds = ("audio", "meeting")
    else:
        target_kinds = tuple(k for k in kinds if k in ("audio", "meeting"))
        if not target_kinds:
            return []

    q_vec = embedder.embed_query(clean_q)
    norm_q = float(np.linalg.norm(q_vec))
    if norm_q <= 0:
        return []
    q_vec = (q_vec / norm_q).astype(np.float32)

    conn = connect(db_path, readonly=True)
    try:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version < 8:
            return []

        clauses = ["se.model = ?", f"se.kind IN ({','.join('?' * len(target_kinds))})"]
        params: list[object] = [embedder.model_name, *target_kinds]
        if start_ts is not None:
            clauses.append("se.ts >= ?")
            params.append(start_ts)
        if end_ts is not None:
            clauses.append("se.ts < ?")
            params.append(end_ts)

        if speaker and speaker.strip():
            spk_low = speaker.strip().lower()
            if spk_low in ("mic", "micrófono", "microfono", "tú", "tu", "yo"):
                clauses.append(
                    "EXISTS (SELECT 1 FROM audio_segments a"
                    " WHERE a.id = se.ref_id AND a.source = 'mic')"
                )
            else:
                clauses.append(
                    "EXISTS (SELECT 1 FROM audio_segments a"
                    " JOIN speakers sp ON sp.id = a.speaker_id"
                    " WHERE a.id = se.ref_id AND LOWER(sp.name) = ?)"
                )
                params.append(spk_low)

        if app and app.strip():
            app_low = app.strip().lower()
            clauses.append(
                "((se.kind = 'audio' AND EXISTS (SELECT 1 FROM audio_segments a"
                " WHERE a.id = se.ref_id AND LOWER(COALESCE(a.source_process, '')) LIKE ?))"
                " OR (se.kind = 'meeting' AND EXISTS (SELECT 1 FROM meetings m"
                " WHERE m.id = se.ref_id AND (LOWER(COALESCE(m.app, '')) LIKE ?"
                " OR LOWER(COALESCE(m.service, '')) LIKE ?))))"
            )
            like_pat = f"%{app_low}%"
            params.extend([like_pat, like_pat, like_pat])

        rows = conn.execute(
            "SELECT se.kind, se.ref_id, se.ts, se.embedding FROM semantic_embeddings se"
            f" WHERE {' AND '.join(clauses)}",
            params,
        ).fetchall()
        if not rows:
            return []

        vecs: list[np.ndarray] = []
        valid_rows: list[sqlite3.Row] = []
        for r in rows:
            v = unpack_vector(bytes(r["embedding"]))
            if v.shape == q_vec.shape:
                vecs.append(v)
                valid_rows.append(r)
        if not vecs:
            return []

        mat = np.vstack(vecs)
        raw_scores = mat @ q_vec
        matched = []
        for idx in range(len(valid_rows)):
            sc = calibrate_score(float(raw_scores[idx]), embedder.model_name)
            if sc >= min_score:
                matched.append((idx, sc))
        if not matched:
            return []
        matched.sort(key=lambda item: item[1], reverse=True)
        matched = matched[: max(1, limit)]

        audio_ids = [
            int(valid_rows[idx]["ref_id"])
            for idx, _ in matched
            if valid_rows[idx]["kind"] == "audio"
        ]
        meet_ids = [
            int(valid_rows[idx]["ref_id"])
            for idx, _ in matched
            if valid_rows[idx]["kind"] == "meeting"
        ]

        audio_by_id: dict[int, AudioSegmentRow] = {}
        if audio_ids:
            reader = Reader(db_path)
            try:
                ph = ",".join("?" * len(audio_ids))
                for r in conn.execute(
                    f"SELECT {reader._audio_cols} FROM {reader._audio_from} WHERE a.id IN ({ph})",
                    audio_ids,
                ).fetchall():
                    audio_by_id[int(r["id"])] = AudioSegmentRow(
                        id=r["id"],
                        start_ts=r["start_ts"],
                        end_ts=r["end_ts"],
                        source=r["source"],
                        source_process=r["source_process"],
                        transcript=r["transcript"],
                        language=r["language"],
                        confidence=r["confidence"],
                        speaker_id=r["speaker_id"],
                        speaker_confidence=r["speaker_confidence"],
                        speaker_manual=bool(r["speaker_manual"]),
                        speaker_name=r["speaker_name"],
                        has_embedding=bool(r["has_embedding"]),
                    )
            finally:
                reader.close()

        meetings_by_id: dict[int, MeetingRow] = {}
        if meet_ids:
            ph = ",".join("?" * len(meet_ids))
            for r in conn.execute(
                f"SELECT id, start_ts, end_ts, app, closed, service, title, notes"
                f" FROM meetings WHERE id IN ({ph})",
                meet_ids,
            ).fetchall():
                meetings_by_id[int(r["id"])] = MeetingRow(
                    id=r["id"],
                    start_ts=r["start_ts"],
                    end_ts=r["end_ts"],
                    app=r["app"],
                    closed=bool(r["closed"]),
                    service=r["service"],
                    title=r["title"],
                    notes=r["notes"],
                )

        out: list[tuple[SearchHit, float]] = []
        for idx, score in matched:
            row = valid_rows[idx]
            kind = str(row["kind"])
            ref_id = int(row["ref_id"])
            ts = int(row["ts"])
            if kind == "audio":
                seg = audio_by_id.get(ref_id)
                if seg is None:
                    continue
                out.append(
                    (
                        SearchHit(
                            kind="audio",
                            ts=ts,
                            session=None,
                            audio=seg,
                            snippet=seg.transcript,
                        ),
                        round(score, 4),
                    )
                )
            elif kind == "meeting":
                m = meetings_by_id.get(ref_id)
                if m is None:
                    continue
                snip = " — ".join(p for p in (m.title, m.notes) if p)
                out.append(
                    (
                        SearchHit(
                            kind="meeting",
                            ts=ts,
                            session=None,
                            audio=None,
                            snippet=snip[:300],
                            meeting=m,
                        ),
                        round(score, 4),
                    )
                )
        return out
    except sqlite3.Error as exc:
        log.warning("semantic search failed: %s", describe_error(exc))
        return []
    finally:
        conn.close()


def _hit_key(hit: SearchHit) -> tuple[str, int]:
    if hit.audio is not None:
        return ("audio", hit.audio.id)
    if hit.meeting is not None:
        return ("meeting", hit.meeting.id)
    if hit.shot is not None:
        return ("ocr", hit.shot.id)
    if hit.session is not None:
        return ("title", hit.session.id)
    return (hit.kind, hit.ts)


def hybrid_merge(
    fts_hits: list[SearchHit],
    sem_hits: list[tuple[SearchHit, float]],
    *,
    limit: int = 100,
    rrf_k: int = 60,
) -> list[SearchHit]:
    """Merge keyword FTS hits and semantic hits using Reciprocal Rank Fusion."""
    scores: dict[tuple[str, int], float] = {}
    items: dict[tuple[str, int], SearchHit] = {}
    for rank, hit in enumerate(fts_hits, start=1):
        key = _hit_key(hit)
        items.setdefault(key, hit)
        scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
    for rank, (hit, _sim) in enumerate(sem_hits, start=1):
        key = _hit_key(hit)
        items.setdefault(key, hit)
        scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
    ordered = sorted(scores.items(), key=lambda kv: (kv[1], items[kv[0]].ts), reverse=True)
    return [items[key] for key, _ in ordered[:limit]]
