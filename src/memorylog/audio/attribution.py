"""Which application was producing sound during a chunk (pycaw peak meters)."""

from __future__ import annotations

import logging
from collections import Counter, deque
from typing import Protocol

from memorylog.collector.exclusions import ExclusionMatcher
from memorylog.logging_setup import describe_error

log = logging.getLogger(__name__)

# Aligned below AudioConfig.silence_rms (0.003) so quiet excluded/attributed
# apps are still detected accurately.
PEAK_THRESHOLD = 0.002
_HISTORY = 900  # ~15 minutes at one sample per second


class PeakSampler(Protocol):
    def sounding_processes(self) -> list[str]:
        """Process names whose audio session peak is above the threshold right now."""
        ...


class PycawSampler:
    """Reads per-session peak meters on the default render device.

    Must be created and used in a single thread (COM apartment).
    """

    def __init__(self) -> None:
        import comtypes
        from pycaw.pycaw import AudioUtilities, IAudioMeterInformation

        comtypes.CoInitialize()
        self._utils = AudioUtilities
        self._meter_iface = IAudioMeterInformation

    def sounding_processes(self) -> list[str]:
        names = []
        for session in self._utils.GetAllSessions():
            try:
                if session.Process is None:
                    continue
                meter = session._ctl.QueryInterface(self._meter_iface)
                if meter.GetPeakValue() > PEAK_THRESHOLD:
                    names.append(session.Process.name())
            except Exception as exc:  # sessions can vanish while iterating
                log.debug("audio session skipped: %s", describe_error(exc))
        return names


class Attribution:
    """Keeps a short history of which processes sounded, to label and filter chunks."""

    def __init__(self, matcher: ExclusionMatcher) -> None:
        self._matcher = matcher
        self._samples: deque[tuple[int, tuple[str, ...]]] = deque(maxlen=_HISTORY)

    def observe(self, ts: int, processes: list[str]) -> None:
        self._samples.append((ts, tuple(processes)))

    def resolve(self, start_ts: int, end_ts: int) -> tuple[str | None, bool]:
        """Return (main process, excluded) for a time window.

        `excluded` is true if any excluded process sounded in the window
        (with one second of margin on each side).
        """
        counts: Counter[str] = Counter()
        for ts, names in self._samples:
            if start_ts - 1000 <= ts <= end_ts + 1000:
                for name in names:
                    counts[name] += 1
        excluded = any(self._matcher.is_excluded(name, None) for name in counts)
        main = counts.most_common(1)[0][0] if counts else None
        return main, excluded
