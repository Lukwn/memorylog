"""Compact timeline: merges sessions into blocks and renders token-cheap text.

Shared by the MCP server and the Markdown exporter.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import timedelta

from memorylog.audio.speakers import cluster_unknown_embeddings, unpack_embedding
from memorylog.config import TimelineConfig
from memorylog.models import AudioSegmentRow, SessionRow
from memorylog.timeutil import fmt_duration, hm, to_local

# Gaps longer than this (collector not running) break merging and are shown.
GAP_MS = 60_000

STATE_LABELS = {
    "idle": "[inactivo]",
    "locked": "[bloqueado]",
    "paused": "[en pausa]",
    "excluded": "[actividad excluida]",
    "gap": "[sin datos]",
}
TOTAL_LABELS = {
    "active": "activo",
    "idle": "inactivo",
    "locked": "bloqueado",
    "paused": "en pausa",
    "excluded": "excluido",
}


@dataclass
class Block:
    kind: str  # "app", "state", "brief"
    start: int
    end: int
    state: str
    process: str | None = None
    titles: Counter[str] = field(default_factory=Counter)
    apps: list[str] = field(default_factory=list)
    open: bool = False

    @property
    def duration_ms(self) -> int:
        return max(0, self.end - self.start)


def clip(sessions: list[SessionRow], start: int, end: int) -> list[SessionRow]:
    out = []
    for s in sessions:
        s2 = replace(s, start_ts=max(s.start_ts, start), end_ts=min(s.end_ts, end))
        if s2.end_ts > s2.start_ts or not s.closed:
            out.append(s2)
    return out


def _key(s: SessionRow) -> tuple[str, str | None]:
    if s.state == "active":
        return ("active", (s.process_name or "?").lower())
    return (s.state, None)


def build_blocks(
    sessions: list[SessionRow],
    min_block_ms: int,
    *,
    fold_micro_switches: bool = True,
) -> list[Block]:
    merged: list[Block] = []
    for s in sessions:
        prev = merged[-1] if merged else None
        if prev is not None and s.start_ts - prev.end > GAP_MS:
            merged.append(Block("state", prev.end, s.start_ts, "gap"))
            prev = merged[-1]
        if prev is not None and prev.state != "gap" and _block_key(prev) == _key(s):
            prev.end = max(prev.end, s.end_ts)
            prev.open = prev.open or not s.closed
            if s.window_title:
                prev.titles[s.window_title] += s.duration_ms
            continue
        block = Block(
            kind="app" if s.state == "active" else "state",
            start=s.start_ts,
            end=s.end_ts,
            state=s.state,
            process=s.process_name if s.state == "active" else None,
            open=not s.closed,
        )
        if s.window_title:
            block.titles[s.window_title] += s.duration_ms
        merged.append(block)
    if fold_micro_switches and min_block_ms > 0:
        merged = _fold_micro_switches(merged, min_block_ms)
    return _group_brief(merged, min_block_ms)


def _fold_micro_switches(blocks: list[Block], min_block_ms: int) -> list[Block]:
    """Fold brief single-app glances `A -> B (< min_block_ms) -> A` into `A`.

    Never folds non-active states (excluded, idle, locked, paused, gap).
    """
    out: list[Block] = []
    i = 0
    n = len(blocks)
    while i < n:
        b = blocks[i]
        if (
            out
            and out[-1].kind == "app"
            and b.kind == "app"
            and b.duration_ms < min_block_ms
            and not b.open
            and i + 1 < n
            and blocks[i + 1].kind == "app"
            and _block_key(out[-1]) == _block_key(blocks[i + 1])
        ):
            nxt = blocks[i + 1]
            out[-1].end = max(out[-1].end, nxt.end)
            out[-1].open = out[-1].open or nxt.open
            out[-1].titles.update(nxt.titles)
            i += 2
            continue
        out.append(b)
        i += 1
    return out


def _block_key(b: Block) -> tuple[str, str | None]:
    if b.state == "active":
        return ("active", (b.process or "?").lower())
    return (b.state, None)


def _group_brief(blocks: list[Block], min_block_ms: int) -> list[Block]:
    out: list[Block] = []
    for b in blocks:
        is_brief = b.duration_ms < min_block_ms and not b.open and b.state != "gap"
        if not is_brief:
            out.append(b)
            continue
        label = b.process if b.state == "active" else STATE_LABELS.get(b.state, b.state)
        prev = out[-1] if out else None
        if prev is not None and prev.kind == "brief":
            prev.end = b.end
            if label and label not in prev.apps:
                prev.apps.append(label)
        else:
            out.append(Block("brief", b.start, b.end, "brief", apps=[label] if label else []))
    return out


def totals(sessions: list[SessionRow]) -> tuple[dict[str, int], dict[str, int]]:
    """Return (per-app active ms, per-state ms), aggregating app names case-insensitively."""
    apps_by_key: Counter[str] = Counter()
    casing_votes: dict[str, Counter[str]] = {}
    states: Counter[str] = Counter()
    for s in sessions:
        states[s.state] += s.duration_ms
        if s.state == "active":
            name = s.process_name or "?"
            key = name.lower()
            apps_by_key[key] += s.duration_ms
            casing_votes.setdefault(key, Counter())[name] += s.duration_ms or 1
    apps = {casing_votes[key].most_common(1)[0][0]: ms for key, ms in apps_by_key.items()}
    return apps, dict(states)


def _truncate(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def block_titles(b: Block, cfg: TimelineConfig) -> list[str]:
    if cfg.max_titles <= 0:
        return []
    return [_truncate(t, cfg.title_max_len) for t, _ in b.titles.most_common(cfg.max_titles)]


def block_label(b: Block, cfg: TimelineConfig) -> str:
    if b.kind == "brief":
        return "cambios breves: " + ", ".join(b.apps)
    if b.kind == "state":
        return STATE_LABELS.get(b.state, b.state)
    titles = block_titles(b, cfg)
    return f"{b.process or '?'} — {' | '.join(titles)}" if titles else (b.process or "?")


def render_block(b: Block, cfg: TimelineConfig) -> str:
    line = f"{hm(b.start)}–{hm(b.end)} {fmt_duration(b.duration_ms)} {block_label(b, cfg)}"
    return line + " (en curso)" if b.open else line


def meeting_app_label(m) -> str:
    service = getattr(m, "service", None)
    if service and service.lower() != m.app.lower():
        return f"{service} · {m.app}"
    return m.app


def render_meeting_line(
    m,
    audio_spans: list[AudioSpan] | None = None,
    excerpt_chars: int = 80,
) -> str:
    label = meeting_app_label(m)
    title = getattr(m, "title", None)
    title_part = f" — {_truncate(title, 80)}" if title else ""
    line = (
        f"{hm(m.start_ts)}–{hm(m.end_ts)} {fmt_duration(m.duration_ms)}"
        f" 📞 reunión ({label}){title_part}"
    )
    if audio_spans:
        speech_ms = sum(s.speech_ms for s in audio_spans)
        excerpt = _truncate(" ".join(s.text for s in audio_spans), excerpt_chars)
        line += f" · ♪ {fmt_duration(speech_ms)} voz: «{excerpt}» · get_meeting_transcript({m.id})"
    return line + " (en curso)" if not getattr(m, "closed", True) else line


def render_items(
    blocks: list[Block],
    cfg: TimelineConfig,
    audio_spans: list[AudioSpan] | None = None,
    excerpt_chars: int = 80,
    meetings: list | None = None,
    meeting_audio: dict[int, list[AudioSpan]] | None = None,
) -> list[tuple[int, str]]:
    """(start_ts, line) for meetings, window blocks and audio spans, by start time."""
    ma = meeting_audio or {}
    items = [
        (m.start_ts, -1, render_meeting_line(m, ma.get(m.id), excerpt_chars=excerpt_chars))
        for m in meetings or []
    ]
    items += [(b.start, 0, render_block(b, cfg)) for b in blocks]
    items += [(s.start, 1, render_audio_line(s, excerpt_chars)) for s in audio_spans or []]
    items.sort(key=lambda it: (it[0], it[1]))
    return [(ts, line) for ts, _, line in items]


def render_lines(
    blocks: list[Block],
    cfg: TimelineConfig,
    audio_spans: list[AudioSpan] | None = None,
    excerpt_chars: int = 80,
    meetings: list | None = None,
) -> list[str]:
    """Meetings, window blocks and audio spans by start time, with day separators."""
    items = render_items(blocks, cfg, audio_spans, excerpt_chars, meetings)
    lines, _ = paginate(items, None)
    return lines


def paginate(
    items: list[tuple[int, str]], budget: int | None, after_ts: int | None = None
) -> tuple[list[str], int | None]:
    """Lines of the items starting at `after_ts` that fit in `budget` characters.

    Adds a "— date —" separator when the day changes (and at the top of a
    continuation page). Returns (lines, next_ts): next_ts is the `after` value
    for the next page, or None when everything fitted. A page never ends in the
    middle of several items that share a timestamp.
    """
    chosen: list[tuple[int, list[str]]] = []
    used = 0
    day = None
    next_ts = None
    for ts, line in items:
        if after_ts is not None and ts < after_ts:
            continue
        d = to_local(ts).date()
        lines = []
        if (day is None and after_ts is not None) or (day is not None and d != day):
            lines.append(f"— {d.isoformat()} —")
        lines.append(line)
        cost = sum(len(x) + 1 for x in lines)
        if budget is not None and chosen and used + cost > budget:
            next_ts = ts
            break
        chosen.append((ts, lines))
        used += cost
        day = d
    if next_ts is not None:
        while len(chosen) > 1 and chosen[-1][0] == next_ts:
            chosen.pop()
        if chosen[-1][0] == next_ts:  # every item on the page shares one timestamp
            next_ts += 1
    return [x for _, lines in chosen for x in lines], next_ts


# -- audio ------------------------------------------------------------------

AUDIO_MERGE_GAP_MS = 60_000
TRANSCRIPT_MERGE_GAP_MS = 2_000


@dataclass
class AudioSpan:
    start: int
    end: int
    source: str
    process: str | None
    language: str | None
    texts: list[str] = field(default_factory=list)
    speech_ms: int = 0
    speaker_id: int | None = None
    speaker_name: str | None = None
    segment_ids: list[int] = field(default_factory=list)
    has_embedding: bool = False
    speaker_manual: bool = False

    @property
    def text(self) -> str:
        return " ".join(self.texts)

    @property
    def who(self) -> str:
        if self.speaker_name:
            return self.speaker_name
        if self.source == "mic":
            return "micrófono"
        return self.process or "audio del sistema"


def merge_audio(segments: list[AudioSegmentRow], gap_ms: int) -> list[AudioSpan]:
    spans: list[AudioSpan] = []
    for seg in sorted(segments, key=lambda s: (s.start_ts, s.id)):
        prev = spans[-1] if spans else None
        if (
            prev is not None
            and prev.source == seg.source
            and prev.process == seg.source_process
            and prev.speaker_id == seg.speaker_id
            and prev.speaker_name == seg.speaker_name
            and seg.start_ts - prev.end <= gap_ms
        ):
            prev.end = max(prev.end, seg.end_ts)
            prev.texts.append(seg.transcript)
            prev.speech_ms += seg.duration_ms
            prev.segment_ids.append(seg.id)
            prev.has_embedding = prev.has_embedding or seg.has_embedding
            prev.speaker_manual = prev.speaker_manual or seg.speaker_manual
            if prev.language is None:
                prev.language = seg.language
            continue
        spans.append(
            AudioSpan(
                start=seg.start_ts,
                end=seg.end_ts,
                source=seg.source,
                process=seg.source_process,
                language=seg.language,
                texts=[seg.transcript],
                speech_ms=seg.duration_ms,
                speaker_id=seg.speaker_id,
                speaker_name=seg.speaker_name,
                segment_ids=[seg.id],
                has_embedding=seg.has_embedding,
                speaker_manual=seg.speaker_manual,
            )
        )
    return spans


def annotate_meeting_speakers(
    segments: list[AudioSegmentRow],
    embeddings_by_id: dict[int, bytes],
    *,
    self_name: str = "Tú",
    cluster_unknown: bool = True,
    cluster_threshold: float = 0.58,
) -> tuple[list[AudioSegmentRow], dict[int, str]]:
    """Annotate mic segments as `self_name` and cluster unidentified voices into 'Voz N'."""
    clusters: dict[int, str] = {}
    if cluster_unknown and embeddings_by_id:
        items = [
            (seg.id, unpack_embedding(embeddings_by_id[seg.id]))
            for seg in sorted(segments, key=lambda s: (s.start_ts, s.id))
            if (
                seg.source == "system"
                and seg.speaker_id is None
                and seg.speaker_name is None
                and seg.id in embeddings_by_id
            )
        ]
        if items:
            clusters = cluster_unknown_embeddings(items, threshold=cluster_threshold)

    annotated: list[AudioSegmentRow] = []
    for seg in segments:
        if seg.source == "mic" and not seg.speaker_name and self_name:
            annotated.append(replace(seg, speaker_name=self_name))
        elif seg.id in clusters:
            annotated.append(replace(seg, speaker_name=clusters[seg.id]))
        else:
            annotated.append(seg)
    return annotated, clusters


def render_audio_line(span: AudioSpan, excerpt_chars: int) -> str:
    lang = f" ({span.language})" if span.language else ""
    excerpt = _truncate(span.text, excerpt_chars)
    dur = fmt_duration(span.end - span.start)
    return f"{hm(span.start)}–{hm(span.end)} {dur} ♪ {span.who}{lang}: «{excerpt}»"


def render_audio_total(segments: list[AudioSegmentRow]) -> str | None:
    speech = sum(s.duration_ms for s in segments)
    return f"Audio: {fmt_duration(speech)} de voz transcrita" if speech else None


def render_header(start: int, end: int, state_totals: dict[str, int]) -> str:
    s, e = to_local(start), to_local(end)
    ends_at_midnight = (
        e.hour == 0 and e.minute == 0 and e.second == 0 and e.date() == s.date() + timedelta(days=1)
    )
    if s.date() == e.date():
        rng = f"{s:%Y-%m-%d} {s:%H:%M}–{e:%H:%M}"
    elif ends_at_midnight:
        rng = f"{s:%Y-%m-%d} {s:%H:%M}–24:00"
    else:
        rng = f"{s:%Y-%m-%d %H:%M} – {e:%Y-%m-%d %H:%M}"
    parts = [rng]
    for state, label in TOTAL_LABELS.items():
        if state_totals.get(state):
            parts.append(f"{label} {fmt_duration(state_totals[state])}")
    return " · ".join(parts)


def render_totals(app_totals: dict[str, int], top: int = 15) -> str:
    if not app_totals:
        return "Totales: sin actividad"
    ranked = sorted(app_totals.items(), key=lambda kv: kv[1], reverse=True)
    parts = [f"{app} {fmt_duration(ms)}" for app, ms in ranked[:top]]
    rest = sum(ms for _, ms in ranked[top:])
    if rest:
        parts.append(f"otros {fmt_duration(rest)}")
    return "Totales: " + " · ".join(parts)


MoreHint = Callable[[int], str]


def paged_output(
    head: list[str],
    items: list[tuple[int, str]],
    tail: list[str],
    max_chars: int,
    after_ts: int | None,
    more_hint: MoreHint,
) -> str:
    """Head + one page of items + tail, with a hint to fetch the next page."""
    reserve = 200  # room for the "more" hint
    budget = max(200, max_chars - len("\n".join(head + tail)) - reserve)
    lines, next_ts = paginate(items, budget, after_ts)
    if next_ts is not None:
        tail = [*tail, more_hint(next_ts)]
    return "\n".join(head + lines + tail)


def render_timeline(
    sessions: list[SessionRow],
    start: int,
    end: int,
    cfg: TimelineConfig,
    audio: list[AudioSegmentRow] | None = None,
    after_ts: int | None = None,
    more_hint: MoreHint | None = None,
    meetings: list | None = None,
    excerpt_chars: int = 80,
) -> str:
    clipped = clip(sessions, start, end)
    audio = [a for a in audio or [] if a.end_ts > start and a.start_ts < end]
    meetings = [m for m in meetings or [] if m.end_ts > start and m.start_ts < end]
    if not clipped and not audio and not meetings:
        return render_header(start, end, {}) + "\nSin actividad registrada en este rango."
    app_totals, state_totals = totals(clipped)
    blocks = build_blocks(
        clipped, cfg.min_block_s * 1000, fold_micro_switches=cfg.fold_micro_switches
    )
    head = render_header(start, end, state_totals)
    if after_ts is not None:
        head += f" · continuación desde {hm(after_ts)}"
    tail = [render_totals(app_totals)]
    audio_total = render_audio_total(audio)
    if audio_total:
        tail.append(audio_total)
    if meetings:
        total = sum(m.duration_ms for m in meetings)
        tail.append(f"Reuniones: {len(meetings)} · {fmt_duration(total)}")
    # Collapse audio segments falling inside a detected meeting under its 📞 line.
    meeting_audio: dict[int, list[AudioSpan]] = {}
    standalone_audio: list[AudioSegmentRow] = []
    if meetings and audio:
        per_meeting: dict[int, list[AudioSegmentRow]] = {m.id: [] for m in meetings}
        for seg in audio:
            matched = next(
                (m for m in meetings if seg.start_ts < m.end_ts and seg.end_ts > m.start_ts),
                None,
            )
            if matched is not None:
                per_meeting[matched.id].append(seg)
            else:
                standalone_audio.append(seg)
        for mid, segs in per_meeting.items():
            if segs:
                meeting_audio[mid] = merge_audio(segs, AUDIO_MERGE_GAP_MS)
    else:
        standalone_audio = audio
    items = render_items(
        blocks,
        cfg,
        merge_audio(standalone_audio, AUDIO_MERGE_GAP_MS),
        excerpt_chars=excerpt_chars,
        meetings=meetings,
        meeting_audio=meeting_audio,
    )
    hint = more_hint or (lambda ts: f"Hay más desde {hm(ts)}: pide un rango más corto.")
    return paged_output([head], items, tail, cfg.max_output_chars, after_ts, hint)


def fit_output(head: list[str], lines: list[str], tail: list[str], max_chars: int) -> str:
    """Join lines, dropping the newest body lines if the output would exceed max_chars."""
    text = "\n".join(head + lines + tail)
    if len(text) <= max_chars:
        return text
    note = "… (salida truncada: pide un rango más corto)"
    budget = max_chars - len("\n".join(head + tail)) - len(note) - 2
    kept: list[str] = []
    used = 0
    for line in lines:
        if used + len(line) + 1 > budget:
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(head + kept + [note] + tail)
