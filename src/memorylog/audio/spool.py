"""On-disk queue between capture (daemon) and transcription (worker).

For each chunk `<key>`:
  <key>.wav          16 kHz mono PCM16, written first
  <key>.json         metadata, written last (atomically): the chunk is complete
  <key>.result.json  transcription, written atomically by the worker
"""

from __future__ import annotations

import json
import os
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from memorylog.audio.resample import TARGET_RATE


@dataclass
class ChunkMeta:
    key: str
    start_ts: int
    end_ts: int
    source: str
    source_process: str | None


@dataclass
class SegmentResult:
    start_s: float
    end_s: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float


@dataclass
class ChunkResult:
    key: str
    language: str | None
    language_probability: float | None
    duration_s: float
    segments: list[SegmentResult]


def _write_atomic(path: Path, data: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


class Spool:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def wav_path(self, key: str) -> Path:
        return self.root / f"{key}.wav"

    def write_chunk(self, meta: ChunkMeta, samples: np.ndarray) -> None:
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
        wav = self.wav_path(meta.key)
        tmp = wav.with_name(wav.name + ".tmp")
        with wave.open(str(tmp), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(TARGET_RATE)
            w.writeframes(pcm.tobytes())
        os.replace(tmp, wav)
        _write_atomic(self.root / f"{meta.key}.json", json.dumps(asdict(meta)))

    def pending_keys(self) -> list[str]:
        """Complete chunks without a result yet, oldest first."""
        keys = []
        for meta in self.root.glob("*.json"):
            if meta.name.endswith(".result.json"):
                continue
            key = meta.name[: -len(".json")]
            if not (self.root / f"{key}.result.json").exists():
                keys.append(key)
        return sorted(keys, key=_key_order)

    def result_keys(self) -> list[str]:
        return sorted(
            (p.name[: -len(".result.json")] for p in self.root.glob("*.result.json")),
            key=_key_order,
        )

    def read_meta(self, key: str) -> ChunkMeta:
        return ChunkMeta(**json.loads((self.root / f"{key}.json").read_text(encoding="utf-8")))

    def read_samples(self, key: str) -> np.ndarray:
        with wave.open(str(self.wav_path(key)), "rb") as w:
            data = w.readframes(w.getnframes())
        return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0

    def write_result(self, result: ChunkResult) -> None:
        _write_atomic(self.root / f"{result.key}.result.json", json.dumps(asdict(result)))

    def read_result(self, key: str) -> ChunkResult:
        data = json.loads((self.root / f"{key}.result.json").read_text(encoding="utf-8"))
        data["segments"] = [SegmentResult(**s) for s in data["segments"]]
        return ChunkResult(**data)

    def remove(self, key: str, keep_wav: bool = False) -> None:
        names = [f"{key}.json", f"{key}.result.json"]
        if not keep_wav:
            names.append(f"{key}.wav")
        for name in names:
            (self.root / name).unlink(missing_ok=True)

    def pending_count(self) -> int:
        return len(self.pending_keys())

    def stats(self) -> dict:
        """Queue summary for the status page (no audio content)."""
        pending = self.pending_keys()
        seconds = 0.0
        oldest = None
        for key in pending:
            try:
                meta = self.read_meta(key)
            except (OSError, ValueError, TypeError):
                continue
            seconds += max(0, meta.end_ts - meta.start_ts) / 1000
            oldest = meta.start_ts if oldest is None else min(oldest, meta.start_ts)
        return {
            "pending_chunks": len(pending),
            "pending_seconds": round(seconds, 1),
            "oldest_pending_ts": oldest,
            "awaiting_ingest": len(self.result_keys()),
        }


_ECHO_BUCKET_MS = 3000


def make_key(source: str, start_ts: int) -> str:
    return f"{start_ts}-{source}"


def _key_order(key: str) -> tuple[int, int, int, str]:
    head, _, tail = key.partition("-")
    ts = int(head) if head.isdigit() else 0
    # Order "system" before "mic" within the same echo window so echo-duplicate
    # mic segments are dropped before insert instead of inserted then deleted.
    source_rank = 0 if tail == "system" else 1
    return (ts // _ECHO_BUCKET_MS, source_rank, ts, tail)
