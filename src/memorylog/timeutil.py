"""Time helpers. Storage is epoch milliseconds; users see local time."""

from __future__ import annotations

import time
from datetime import UTC, date, datetime, timedelta


def now_ms() -> int:
    return int(time.time() * 1000)


def to_local(ts: int) -> datetime:
    secs, ms = divmod(ts, 1000)
    return (datetime.fromtimestamp(secs, tz=UTC) + timedelta(milliseconds=ms)).astimezone()


def day_bounds(d: date) -> tuple[int, int]:
    start = datetime(d.year, d.month, d.day).astimezone()
    end = (datetime(d.year, d.month, d.day) + timedelta(days=1)).astimezone()
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


class InvalidTimeError(ValueError):
    """A user/LLM-supplied time that is not ISO 8601; the message is Spanish and safe to show."""


def parse_time(value: str, *, is_end: bool = False) -> int:
    """Parse ISO 8601 or YYYY-MM-DD (local time when no offset is given).

    A bare date means the start of that day, or the start of the next day
    when `is_end` is true, so `("2026-09-30", "2026-09-30")` covers the whole day.
    Raises InvalidTimeError (a ValueError) with a Spanish message.
    """
    raw = value
    value = value.strip()
    try:
        if len(value) == 10:
            d = date.fromisoformat(value)
            return day_bounds(d)[1 if is_end else 0]
        dt = datetime.fromisoformat(value)
    except (ValueError, TypeError) as exc:
        shown = raw if len(raw) <= 40 else raw[:39] + "…"
        raise InvalidTimeError(
            f"Fecha u hora no válida: {shown!r}. Usa ISO 8601 ('2026-09-30T09:00')"
            " o una fecha ('2026-09-30')."
        ) from exc
    if dt.tzinfo is None:
        dt = dt.astimezone()
    return round(dt.timestamp() * 1000)


def iso(ts: int) -> str:
    return to_local(ts).isoformat(timespec="milliseconds")


def hm(ts: int) -> str:
    return to_local(ts).strftime("%H:%M")


def fmt_duration(ms: int) -> str:
    s = max(0, round(ms / 1000))
    if s < 60:
        return f"{s}s"
    m = round(s / 60)
    if m < 60:
        return f"{m}m"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"
