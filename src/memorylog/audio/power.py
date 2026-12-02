"""Windows power/battery status and hybrid P/E-core CPU affinity helpers."""

from __future__ import annotations

import ctypes
import logging
import struct
import sys
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass

log = logging.getLogger(__name__)

_CPU_SET_TYPE_INFO = 0
_CPU_SET_FMT = "<IIIHBBBBB"
_CPU_SET_MIN_BYTES = struct.calcsize(_CPU_SET_FMT)


@dataclass(frozen=True)
class PowerStatus:
    on_ac: bool
    battery_pct: int | None
    battery_saver: bool


@dataclass(frozen=True)
class CpuSetInfo:
    cpu_set_id: int
    group: int
    logical_processor: int
    core_index: int
    efficiency_class: int


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", wintypes.DWORD),
        ("BatteryFullLifeTime", wintypes.DWORD),
    ]


def get_power_status() -> PowerStatus:
    """Query Win32 GetSystemPowerStatus; safely falls back to AC on non-Windows/errors."""
    if sys.platform != "win32":
        return PowerStatus(on_ac=True, battery_pct=None, battery_saver=False)
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetSystemPowerStatus.argtypes = [ctypes.POINTER(_SystemPowerStatus)]
        k32.GetSystemPowerStatus.restype = wintypes.BOOL
        st = _SystemPowerStatus()
        if not k32.GetSystemPowerStatus(ctypes.byref(st)):
            return PowerStatus(on_ac=True, battery_pct=None, battery_saver=False)
        # ACLineStatus: 0 = battery/offline, 1 = AC online, 255 = unknown (treat as AC).
        on_ac = st.ACLineStatus != 0
        pct = int(st.BatteryLifePercent) if st.BatteryLifePercent <= 100 else None
        saver = bool(st.SystemStatusFlag & 1)
        return PowerStatus(on_ac=on_ac, battery_pct=pct, battery_saver=saver)
    except Exception:
        return PowerStatus(on_ac=True, battery_pct=None, battery_saver=False)


def parse_cpu_sets(raw: bytes) -> list[CpuSetInfo]:
    """Parse a raw SYSTEM_CPU_SET_INFORMATION buffer into CpuSetInfo entries."""
    out: list[CpuSetInfo] = []
    offset = 0
    total = len(raw)
    while offset + _CPU_SET_MIN_BYTES <= total:
        size, info_type, cpu_set_id, group, lp, core, _llc, _numa, eff = struct.unpack_from(
            _CPU_SET_FMT, raw, offset
        )
        if size < _CPU_SET_MIN_BYTES or offset + size > total:
            break
        if info_type == _CPU_SET_TYPE_INFO:
            out.append(
                CpuSetInfo(
                    cpu_set_id=cpu_set_id,
                    group=group,
                    logical_processor=lp,
                    core_index=core,
                    efficiency_class=eff,
                )
            )
        offset += size
    return out


def query_system_cpu_sets() -> list[CpuSetInfo]:
    """Query Win32 GetSystemCpuSetInformation; returns empty list on non-Windows/failure."""
    if sys.platform != "win32":
        return []
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetSystemCpuSetInformation.argtypes = [
            wintypes.LPVOID,
            wintypes.ULONG,
            ctypes.POINTER(wintypes.ULONG),
            wintypes.HANDLE,
            wintypes.ULONG,
        ]
        k32.GetSystemCpuSetInformation.restype = wintypes.BOOL
        needed = wintypes.ULONG(0)
        k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(needed), None, 0)
        if needed.value == 0:
            return []
        buf = (ctypes.c_ubyte * needed.value)()
        if not k32.GetSystemCpuSetInformation(buf, needed.value, ctypes.byref(needed), None, 0):
            return []
        return parse_cpu_sets(bytes(buf[: needed.value]))
    except Exception:
        return []


def select_cpu_sets(sets: list[CpuSetInfo], mode: str) -> list[CpuSetInfo]:
    """Select E-cores ('efficiency') or P-cores ('performance') on hybrid CPUs.

    Returns an empty list for 'auto', unknown modes, or non-hybrid CPUs (only one
    EfficiencyClass present), signalling that process affinity should be left alone.
    """
    if mode not in ("efficiency", "performance") or not sets:
        return []
    classes = {s.efficiency_class for s in sets}
    if len(classes) < 2:
        return []
    target = min(classes) if mode == "efficiency" else max(classes)
    return [s for s in sets if s.efficiency_class == target]


def _apply_win32_affinity(chosen: list[CpuSetInfo]) -> bool:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    proc = k32.GetCurrentProcess()

    # Prefer hard SetProcessAffinityMask when all target cores fit in processor group 0
    # (<= 64 logical CPUs) so OpenMP threads never span heterogeneous P/E barriers.
    if all(s.group == 0 and s.logical_processor < 64 for s in chosen):
        mask = 0
        for s in chosen:
            mask |= 1 << s.logical_processor
        k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = wintypes.BOOL
        if k32.SetProcessAffinityMask(proc, mask):
            return True

    # Fallback: SetProcessDefaultCpuSets (supports multi-group / >64 logical CPUs).
    k32.SetProcessDefaultCpuSets.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.ULONG),
        wintypes.ULONG,
    ]
    k32.SetProcessDefaultCpuSets.restype = wintypes.BOOL
    ids = (wintypes.ULONG * len(chosen))(*(s.cpu_set_id for s in chosen))
    return bool(k32.SetProcessDefaultCpuSets(proc, ids, len(chosen)))


def apply_cpu_affinity(
    mode: str,
    *,
    query_fn: Callable[[], list[CpuSetInfo]] = query_system_cpu_sets,
    apply_fn: Callable[[list[CpuSetInfo]], bool] | None = None,
) -> int:
    """Apply hybrid P/E-core affinity to the current process.

    Returns the number of logical cores pinned to, or 0 if no-op / unsupported.
    """
    if mode not in ("efficiency", "performance"):
        return 0
    chosen = select_cpu_sets(query_fn(), mode)
    if not chosen:
        return 0
    if apply_fn is None:
        if sys.platform != "win32":
            return 0
        apply_fn = _apply_win32_affinity
    try:
        if apply_fn(chosen):
            log.info("audio worker cpu affinity set to %s (%d logical cores)", mode, len(chosen))
            return len(chosen)
    except Exception:
        pass
    return 0
