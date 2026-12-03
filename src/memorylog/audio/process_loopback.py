"""Windows 11 per-process WASAPI loopback capture and exclusion."""

from __future__ import annotations

import ctypes
import logging
import queue
import sys
import threading
import time
from collections.abc import Callable
from ctypes import POINTER, Structure, Union, byref, c_byte, c_uint16, c_uint32, wintypes

import numpy as np

from memorylog.logging_setup import describe_error
from memorylog.timeutil import now_ms

log = logging.getLogger(__name__)

VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK = r"VAD\Process_Loopback"
AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK = 1
PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE = 0
PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE = 1

_VT_BLOB = 0x0041
_AUDCLNT_SHAREMODE_SHARED = 0
_AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
_AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
_AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
_AUDCLNT_BUFFERFLAGS_SILENT = 0x2
_WAVE_FORMAT_IEEE_FLOAT = 3
_COINIT_MULTITHREADED = 0
_ACTIVATE_TIMEOUT_S = 5.0
_DEFAULT_RATE = 48000
_WIN10_PROCESS_LOOPBACK_BUILD = 20348


def supports_process_loopback() -> bool:
    """True on Windows 10 build 20348+ / Windows 11 where process loopback is supported."""
    if sys.platform != "win32":
        return False
    try:
        return int(sys.getwindowsversion().build) >= _WIN10_PROCESS_LOOPBACK_BUILD
    except Exception:
        return False


def normalize_process_name(name: str) -> str:
    clean = name.strip().lower()
    if clean.endswith(".exe"):
        clean = clean[:-4]
    return clean


def resolve_target_pids(
    process_names: list[str],
    proc_iter: Callable[[], object] | None = None,
) -> list[int]:
    """Resolve root PIDs matching any name in `process_names`.

    Collapses parent/child pairs within matching families so WASAPI's
    `*_TARGET_PROCESS_TREE` flag captures/excludes the whole tree from the root PID.
    """
    wanted = {normalize_process_name(n) for n in process_names if n and n.strip()}
    if not wanted:
        return []
    if proc_iter is None:
        import psutil

        entries = psutil.process_iter(["pid", "ppid", "name"])
    else:
        entries = proc_iter()

    matched: list[tuple[int, int]] = []
    matched_pids: set[int] = set()
    for proc in entries:
        info = proc.info if hasattr(proc, "info") else proc
        name = info.get("name") if isinstance(info, dict) else None
        pid = info.get("pid") if isinstance(info, dict) else None
        ppid = info.get("ppid") if isinstance(info, dict) else None
        if not name or not isinstance(pid, int) or pid <= 0:
            continue
        if normalize_process_name(str(name)) in wanted:
            parent_id = int(ppid) if isinstance(ppid, int) else 0
            matched.append((pid, parent_id))
            matched_pids.add(pid)

    if not matched:
        return []
    roots = [pid for pid, ppid in matched if ppid not in matched_pids]
    return sorted(roots or matched_pids)


class IdleSilenceSource:
    """AudioSource placeholder when process-include mode waits for a target app to start."""

    rate = 16000

    def read(self, timeout: float) -> tuple[np.ndarray, int] | None:
        time.sleep(max(0.01, min(timeout, 0.25)))
        return None

    def read_nowait(self) -> tuple[np.ndarray, int] | None:
        return None

    def close(self) -> None:
        pass


class _ProcessLoopbackParams(Structure):
    _fields_ = [
        ("TargetProcessId", wintypes.DWORD),
        ("ProcessLoopbackMode", wintypes.DWORD),
    ]


class _ActivationUnion(Union):
    _fields_ = [("ProcessLoopbackParams", _ProcessLoopbackParams)]


class _AudioClientActivationParams(Structure):
    _fields_ = [
        ("ActivationType", wintypes.DWORD),
        ("u", _ActivationUnion),
    ]


class _Blob(Structure):
    _fields_ = [
        ("cbSize", wintypes.ULONG),
        ("pBlobData", POINTER(c_byte)),
    ]


class _PropVariant(Structure):
    _fields_ = [
        ("vt", c_uint16),
        ("wReserved1", c_uint16),
        ("wReserved2", c_uint16),
        ("wReserved3", c_uint16),
        ("blob", _Blob),
    ]


class ProcessLoopbackSource:
    """WASAPI per-process loopback source running activation & capture in an MTA thread."""

    def __init__(self, pid: int, *, exclude: bool = False, rate: int = _DEFAULT_RATE) -> None:
        if pid <= 0:
            raise ValueError("pid must be positive")
        self.pid = pid
        self.exclude = exclude
        self.rate = rate
        self._queue: queue.Queue[tuple[np.ndarray, int]] = queue.Queue(maxsize=600)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name=f"wasapi-pid-{pid}", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=_ACTIVATE_TIMEOUT_S + 1.0):
            self._stop.set()
            raise TimeoutError("Timed out initializing WASAPI process loopback")
        if self._error is not None:
            self._stop.set()
            raise self._error

    def read(self, timeout: float) -> tuple[np.ndarray, int] | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def read_nowait(self) -> tuple[np.ndarray, int] | None:
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:  # pragma: no cover - requires live Win11 COM runtime
        import comtypes
        from comtypes import COMMETHOD, GUID, HRESULT, COMObject, IUnknown
        from pycaw.pycaw import WAVEFORMATEX, IAudioClient

        class IAgileObject(IUnknown):
            _iid_ = GUID("{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}")

        class IActivateAudioInterfaceAsyncOperation(IUnknown):
            _iid_ = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
            _methods_ = (
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetActivateResult",
                    (["out"], POINTER(HRESULT), "activateResult"),
                    (["out"], POINTER(POINTER(IUnknown)), "activatedInterface"),
                ),
            )

        class IActivateAudioInterfaceCompletionHandler(IUnknown):
            _iid_ = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
            _methods_ = (
                COMMETHOD(
                    [],
                    HRESULT,
                    "ActivateCompleted",
                    (["in"], POINTER(IActivateAudioInterfaceAsyncOperation), "activateOperation"),
                ),
            )

        class IAudioCaptureClient(IUnknown):
            _iid_ = GUID("{C8ADBD64-E71E-48a0-A4DE-185C395CD317}")
            _methods_ = (
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetBuffer",
                    (["out"], POINTER(POINTER(c_byte)), "ppData"),
                    (["out"], POINTER(c_uint32), "pNumFramesToRead"),
                    (["out"], POINTER(wintypes.DWORD), "pdwFlags"),
                    (["out"], POINTER(ctypes.c_uint64), "pu64DevicePosition"),
                    (["out"], POINTER(ctypes.c_uint64), "pu64QPCPosition"),
                ),
                COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], c_uint32, "NumFramesRead")),
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetNextPacketSize",
                    (["out"], POINTER(c_uint32), "pNumFramesInNextPacket"),
                ),
            )

        done_ev = threading.Event()
        holder: dict[str, object] = {}

        class CompletionHandler(COMObject):
            _com_interfaces_ = [IActivateAudioInterfaceCompletionHandler, IAgileObject]

            def ActivateCompleted(self, op):  # noqa: N802
                try:
                    act_hr, unk = op.GetActivateResult()
                    holder["hr"] = act_hr
                    holder["unk"] = unk
                except Exception as exc:
                    holder["exc"] = exc
                finally:
                    done_ev.set()
                return 0

        ole32 = ctypes.windll.ole32
        ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        audio_client = None
        started = False
        try:
            mmdevapi = ctypes.WinDLL("mmdevapi")
            mmdevapi.ActivateAudioInterfaceAsync.argtypes = [
                wintypes.LPCWSTR,
                POINTER(GUID),
                POINTER(_PropVariant),
                POINTER(IActivateAudioInterfaceCompletionHandler),
                POINTER(POINTER(IActivateAudioInterfaceAsyncOperation)),
            ]
            mmdevapi.ActivateAudioInterfaceAsync.restype = HRESULT

            params = _AudioClientActivationParams()
            params.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK
            params.u.ProcessLoopbackParams.TargetProcessId = self.pid
            params.u.ProcessLoopbackParams.ProcessLoopbackMode = (
                PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE
                if self.exclude
                else PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE
            )

            prop = _PropVariant()
            prop.vt = _VT_BLOB
            prop.blob.cbSize = ctypes.sizeof(params)
            prop.blob.pBlobData = ctypes.cast(byref(params), POINTER(c_byte))

            handler = CompletionHandler()
            handler_ptr = handler.QueryInterface(IActivateAudioInterfaceCompletionHandler)
            async_op = POINTER(IActivateAudioInterfaceAsyncOperation)()
            hr = mmdevapi.ActivateAudioInterfaceAsync(
                VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
                byref(IAudioClient._iid_),
                byref(prop),
                handler_ptr,
                byref(async_op),
            )
            if hr < 0:
                raise OSError(f"ActivateAudioInterfaceAsync failed: hr={hr:#x}")
            if not done_ev.wait(timeout=_ACTIVATE_TIMEOUT_S):
                raise TimeoutError("ActivateAudioInterfaceAsync completion timed out")
            if "exc" in holder:
                raise holder["exc"]  # type: ignore[misc]
            act_hr = int(holder.get("hr", -1))
            if act_hr < 0:
                raise OSError(f"Process loopback activation failed: hr={act_hr:#x}")

            audio_client = holder["unk"].QueryInterface(IAudioClient)  # type: ignore[union-attr]
            fmt = WAVEFORMATEX()
            fmt.wFormatTag = _WAVE_FORMAT_IEEE_FLOAT
            fmt.nChannels = 1
            fmt.nSamplesPerSec = self.rate
            fmt.wBitsPerSample = 32
            fmt.nBlockAlign = 4
            fmt.nAvgBytesPerSec = self.rate * 4
            fmt.cbSize = 0

            flags = (
                _AUDCLNT_STREAMFLAGS_LOOPBACK
                | _AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                | _AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY
            )
            audio_client.Initialize(
                _AUDCLNT_SHAREMODE_SHARED,
                flags,
                2_000_000,  # 200 ms buffer in 100ns units
                0,
                byref(fmt),
                None,
            )
            capture_unk = audio_client.GetService(byref(IAudioCaptureClient._iid_))
            capture = capture_unk.QueryInterface(IAudioCaptureClient)
            audio_client.Start()
            started = True
            self._ready.set()

            while not self._stop.is_set():
                pkt = capture.GetNextPacketSize()
                if pkt == 0:
                    self._stop.wait(0.02)
                    continue
                while pkt > 0 and not self._stop.is_set():
                    data_ptr, frames, buf_flags, _dev_pos, _qpc = capture.GetBuffer()
                    try:
                        if frames > 0:
                            ts = now_ms()
                            if buf_flags & _AUDCLNT_BUFFERFLAGS_SILENT:
                                arr = np.zeros(frames, dtype=np.float32)
                            else:
                                raw = ctypes.string_at(data_ptr, frames * 4)
                                arr = np.frombuffer(raw, dtype=np.float32).copy()
                            try:
                                self._queue.put_nowait((arr, ts))
                            except queue.Full:
                                pass
                    finally:
                        capture.ReleaseBuffer(frames)
                    pkt = capture.GetNextPacketSize()
        except Exception as exc:
            self._error = exc
            self._ready.set()
        finally:
            if started and audio_client is not None:
                try:
                    audio_client.Stop()
                except Exception:
                    pass
            try:
                comtypes.CoUninitialize()
            except Exception:
                pass


class SystemLoopbackController:
    """Chooses whole-system vs per-process WASAPI loopback and tracks target PID changes."""

    def __init__(
        self,
        mode: str,
        processes: list[str],
        *,
        resolver: Callable[[list[str]], list[int]] = resolve_target_pids,
        process_source_factory: Callable[..., object] = ProcessLoopbackSource,
        supported_fn: Callable[[], bool] = supports_process_loopback,
    ) -> None:
        self.mode = mode
        self.processes = [p.strip() for p in processes if p and p.strip()]
        self._resolver = resolver
        self._process_source_factory = process_source_factory
        self._supported_fn = supported_fn

    def target_key(self) -> tuple:
        if self.mode == "all" or not self.processes or not self._supported_fn():
            return ("all",)
        pids = self._resolver(self.processes)
        return (self.mode, pids[0] if pids else None)

    def open_source(self, fallback_open: Callable[[str], object]):
        if self.mode == "all" or not self.processes or not self._supported_fn():
            return fallback_open("system")
        pids = self._resolver(self.processes)
        if self.mode == "exclude":
            if not pids:
                return fallback_open("system")
            try:
                src = self._process_source_factory(pids[0], exclude=True)
                log.info("system audio excluding PID %d", pids[0])
                return src
            except Exception as exc:
                log.warning(
                    "process-exclude loopback unavailable (%s); falling back to system loopback",
                    describe_error(exc),
                )
                return fallback_open("system")
        if self.mode == "include":
            if not pids:
                return IdleSilenceSource()
            try:
                src = self._process_source_factory(pids[0], exclude=False)
                log.info("system audio targeting PID %d", pids[0])
                return src
            except Exception as exc:
                log.warning("process-include loopback failed (%s); waiting", describe_error(exc))
                return IdleSilenceSource()
        return fallback_open("system")
