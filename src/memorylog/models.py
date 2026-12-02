"""Plain data types shared by the collector, the MCP server and the exporter."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Activity:
    """What the user is doing at one sample. Non-active states carry no details."""

    state: str
    process_name: str | None = None
    exe_path: str | None = None
    title: str | None = None

    @classmethod
    def blank(cls, state: str) -> Activity:
        return cls(state=state)


@dataclass(frozen=True)
class SessionRow:
    id: int
    start_ts: int
    end_ts: int
    state: str
    process_name: str | None
    exe_path: str | None
    window_title: str | None
    closed: bool

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ts - self.start_ts)


@dataclass(frozen=True)
class AudioSegmentRow:
    id: int
    start_ts: int
    end_ts: int
    source: str
    source_process: str | None
    transcript: str
    language: str | None
    confidence: float | None

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ts - self.start_ts)


@dataclass(frozen=True)
class MeetingRow:
    id: int
    start_ts: int
    end_ts: int
    app: str
    closed: bool
    service: str | None = None
    title: str | None = None
    notes: str | None = None

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ts - self.start_ts)


Meeting = MeetingRow
