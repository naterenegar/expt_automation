"""Andor Mosaic 3 DMD via the SDK3 C API (atcore.dll), wrapped with ctypes.

Follows the Mosaic III SDK3 user guide:
  * AT_InitialiseLibrary / AT_Open(index) / AT_Close / AT_FinaliseLibrary
  * PixelEncoding Mono1: one byte per mirror, row-major, 1 = mirror on
  * Frame memory (up to ~139 masks): QueueBuffer + Command "UploadFrame"
  * OperationMode FrameMemory + FrameIndex + Expose shows one stored mask
  * Sequence memory: FrameIndex/FrameCount/FrameCycleCount/SequenceExposureTime/
    SequenceGapTime + "UploadSequenceEvent", run with OperationMode FrameSequence
  * "Abort" switches all mirrors off; "IsExposing" tells when an exposure ended
"""
from __future__ import annotations

import ctypes
import os
import threading
import time
from dataclasses import dataclass, replace

import numpy as np

from .serial_port import DeviceError

AT_HANDLE_SYSTEM = 1
FRAME_MEMORY_LIMIT = 139

AT_ERRORS = {
    1: "AT_ERR_NONINITIALISED", 2: "AT_ERR_NOTIMPLEMENTED", 3: "AT_ERR_READONLY",
    4: "AT_ERR_NOTREADABLE", 5: "AT_ERR_NOTWRITABLE", 6: "AT_ERR_OUTOFRANGE",
    7: "AT_ERR_INDEXNOTAVAILABLE", 8: "AT_ERR_INDEXNOTIMPLEMENTED",
    9: "AT_ERR_EXCEEDEDMAXSTRINGLENGTH", 10: "AT_ERR_CONNECTION", 11: "AT_ERR_NODATA",
    12: "AT_ERR_INVALIDHANDLE", 13: "AT_ERR_TIMEDOUT", 14: "AT_ERR_BUFFERFULL",
    15: "AT_ERR_INVALIDSIZE", 16: "AT_ERR_INVALIDALIGNMENT", 17: "AT_ERR_COMM",
    18: "AT_ERR_STRINGNOTAVAILABLE", 19: "AT_ERR_STRINGNOTIMPLEMENTED",
    20: "AT_ERR_NULL_FEATURE", 21: "AT_ERR_NULL_HANDLE", 38: "AT_ERR_DEVICEINUSE",
}


@dataclass
class SequenceEvent:
    frame_index: int
    frame_count: int = 1
    cycle_count: int = 1
    exposure_s: float = 0.01
    gap_s: float = 0.0


def fit_events(events, overlap: bool, exp_range=None, gap_range=None):
    """Sequence events adjusted to the device's SequenceExposureTime / SequenceGapTime
    limits ((min, max) in seconds, None = unknown). Raises DeviceError if impossible.

    * Overlap mode: the gap is ignored by the device but must still be a legal value,
      so it is set to the smallest one (0 is often below the minimum).
    * Otherwise a gap shorter than the minimum (e.g. 0 between two different frames)
      takes the missing time from the frame's exposure, so the timing stays the same.
    * A gapless exposure longer than the maximum (a long dark inter-trial interval) is
      split into equal repeats with FrameCycleCount.
    """
    emin, emax = exp_range or (0.0, float("inf"))
    gmin, gmax = gap_range or (0.0, float("inf"))
    out = []
    for i, ev in enumerate(events):
        exp, gap, cycles = ev.exposure_s, ev.gap_s, ev.cycle_count
        if exp > emax and ev.frame_count == 1 and (overlap or gap == 0):
            k = int(np.ceil(exp / (emax * 0.999)))
            exp, cycles = exp / k, cycles * k
        if overlap:
            gap = gmin
        elif gap < gmin:
            exp -= gmin - gap
            gap = gmin
        if gap > gmax:
            raise DeviceError(f"Sequence event {i + 1}: gap {gap * 1000:g} ms is longer than "
                              f"the DMD maximum {gmax * 1000:g} ms")
        if exp < emin - 1e-12:
            raise DeviceError(
                f"Sequence event {i + 1}: exposure {ev.exposure_s * 1000:g} ms is too short "
                f"for the DMD (minimum {emin * 1000:g} ms"
                + (f" + {gmin * 1000:g} ms mirrors-off gap; turn overlap mode on" if
                   not overlap and gmin > 0 else "") + ")")
        if exp > emax:
            raise DeviceError(f"Sequence event {i + 1}: exposure {exp * 1000:g} ms is longer "
                              f"than the DMD maximum {emax * 1000:g} ms")
        out.append(SequenceEvent(ev.frame_index, ev.frame_count, cycles,
                                 max(exp, emin), gap))
    return out


def _played(events, overlap):
    """The events as the device plays them (for durations and the preview): in overlap
    mode the gaps are ignored."""
    return [replace(e, gap_s=0.0) for e in events] if overlap else list(events)


def _sequence_frame(frames, events, t0, loops, now):
    """The frame a running sequence shows at `now` (for the preview), or None when dark
    or finished. Events are SequenceEvent; frame_count frames per cycle, each for
    exposure_s then gap_s (gap ignored in overlap mode, already 0 then)."""
    if not events:
        return None, True
    period = sum(e.cycle_count * e.frame_count * (e.exposure_s + e.gap_s) for e in events)
    t = now - t0
    if period <= 0 or t < 0 or t >= period * loops:
        return None, t >= period * loops
    t %= period
    for e in events:
        for _ in range(e.cycle_count):
            for k in range(e.frame_count):
                if t < e.exposure_s:
                    i = e.frame_index + k
                    return (frames[i] if 0 <= i < len(frames) else None), False
                t -= e.exposure_s
                if t < e.gap_s:
                    return None, False
                t -= e.gap_s
    return None, False


# Folders where an SDK3 atcore.dll (with its device libraries next to it) is usually found.
ATCORE_SEARCH_DIRS = [
    r"C:\Program Files\Andor Mosaic 3 SDK\sdk",
    r"C:\Program Files\Andor SDK3",
    r"C:\Program Files\Andor SOLIS",
    r"C:\Program Files\Andor iQ3",
    r"C:\Program Files\Andor Driver Pack 3",
]


def _add_to_dll_search(folder: str) -> None:
    """Make every Windows DLL search see *folder*.

    atcore.dll loads its device libraries itself, with a plain LoadLibrary, when
    AT_InitialiseLibrary runs. Python's os.add_dll_directory does not reach that call
    (it only affects loads that ask for the 'user directories'), and the default
    search looks next to python.exe, not next to atcore.dll. A C++ program works
    because its exe usually sits in, or runs from, the SDK folder. So we add the folder
    every way Windows offers: SetDllDirectory, AddDllDirectory and PATH. The caller
    also changes into the folder while the library initialises.
    """
    if os.name != "nt":
        return
    try:
        ctypes.windll.kernel32.SetDllDirectoryW(folder)
    except Exception:
        pass
    try:
        os.add_dll_directory(folder)
    except Exception:
        pass
    path = os.environ.get("PATH", "")
    if folder.lower() not in [p.lower().rstrip("\\") for p in path.split(os.pathsep)]:
        os.environ["PATH"] = folder + os.pathsep + path


def loaded_modules() -> list[str]:
    """Full paths of the DLLs loaded in this process (Windows only), for diagnostics."""
    if os.name != "nt":
        return []
    try:
        from ctypes import wintypes
        psapi, k32 = ctypes.WinDLL("psapi"), ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        proc = k32.GetCurrentProcess()
        mods = (wintypes.HMODULE * 2048)()
        need = wintypes.DWORD()
        psapi.EnumProcessModules.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                             ctypes.POINTER(wintypes.DWORD)]
        if not psapi.EnumProcessModules(proc, mods, ctypes.sizeof(mods), ctypes.byref(need)):
            return []
        psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE,
                                               wintypes.LPWSTR, wintypes.DWORD]
        out = []
        for m in mods[:need.value // ctypes.sizeof(wintypes.HMODULE)]:
            buf = ctypes.create_unicode_buffer(1024)
            if psapi.GetModuleFileNameExW(proc, m, buf, 1024):
                out.append(buf.value)
        return out
    except Exception:
        return []


def load_atcore(dll_path: str = "atcore.dll"):
    """Load atcore.dll, with its folder added to every DLL search (see
    _add_to_dll_search). Returns (lib, full path)."""
    candidates = []
    if os.path.dirname(dll_path):
        candidates.append(dll_path)
    else:
        candidates += [os.path.join(d, dll_path) for d in ATCORE_SEARCH_DIRS]
        candidates.append(dll_path)          # finally: plain PATH lookup
    errors = []
    for path in candidates:
        if os.path.dirname(path) and not os.path.exists(path):
            continue
        try:
            if os.name == "nt":
                if os.path.dirname(path):
                    _add_to_dll_search(os.path.dirname(os.path.abspath(path)))
                # LOAD_WITH_ALTERED_SEARCH_PATH: dependencies resolve from the DLL's folder
                lib = ctypes.WinDLL(path, winmode=0x00000008)
                path = _module_path(lib) or path
                _add_to_dll_search(os.path.dirname(os.path.abspath(path)))
            else:
                lib = ctypes.CDLL(path)
            return lib, path
        except OSError as exc:
            errors.append(f"{path}: {exc}")
    raise DeviceError("Could not load atcore.dll. Set its full path in the Hardware tab. "
                      + "; ".join(errors))


def _module_path(lib) -> str | None:
    """Where Windows actually loaded *lib* from (it may not be the folder we expect)."""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        k32 = ctypes.windll.kernel32
        k32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
        if k32.GetModuleFileNameW(ctypes.c_void_p(lib._handle), buf, 1024):
            return buf.value
    except Exception:
        pass
    return None


class MosaicDMD:
    def __init__(self, dll_path: str = "atcore.dll", device_index: int = -1):
        """device_index -1 = find the Mosaic among the devices SDK3 reports."""
        self.lock = threading.RLock()   # SDK calls come from the GUI worker and the runner
        self.lib, self.dll_path = load_atcore(dll_path)
        self._setup_prototypes()
        folder = os.path.dirname(os.path.abspath(self.dll_path))
        # Device libraries are found by plain LoadLibrary during initialisation, which
        # also searches the current directory: run it from the SDK folder.
        cwd = os.getcwd()
        try:
            os.chdir(folder)
        except OSError:
            pass
        try:
            self._call("AT_InitialiseLibrary")
            self.handle = ctypes.c_int()
            try:
                self._open(device_index)
            except Exception:
                self.lib.AT_FinaliseLibrary()
                raise
        finally:
            os.chdir(cwd)
        self.width = self.get_int("SensorWidth")
        self.height = self.get_int("SensorHeight")
        self.set_enum("PixelEncoding", "Mono1")
        self._buf = None  # keep a reference: SDK reads from it asynchronously
        self.frames_loaded = 0
        # What is on the mirrors, tracked in software for the GUI preview (no SDK call).
        self.frames: list[np.ndarray] = []
        self.events: list[SequenceEvent] = []
        self.current: np.ndarray | None = None
        self._until = 0.0
        self.abort()

    def _device_count(self) -> int:
        v = ctypes.c_longlong()
        self._call("AT_GetInt", AT_HANDLE_SYSTEM, "DeviceCount", ctypes.byref(v))
        return v.value

    def _get_string_h(self, handle, feat) -> str:
        buf = ctypes.create_unicode_buffer(256)
        rc = self.lib.AT_GetString(handle, feat, buf, 256)
        return buf.value if rc == 0 else "?"

    def _open(self, device_index: int):
        n = self._device_count()
        folder = os.path.dirname(os.path.abspath(self.dll_path))
        if n == 0:
            raise DeviceError(
                "Andor SDK3 found no devices (DeviceCount = 0). atcore.dll: "
                f"{self.dll_path}. " + self._dll_report(folder) + " Also check the Mosaic "
                "is powered and on USB, and that Andor iQ (or anything else using it) is "
                "closed.")
        found = []
        indices = [device_index] if device_index >= 0 else list(range(n))
        if device_index >= n:
            raise DeviceError(f"Device index {device_index} requested but SDK3 reports only "
                              f"{n} device(s). Use 'auto' in the Hardware tab.")
        for i in indices:
            h = ctypes.c_int()
            rc = self.lib.AT_Open(i, ctypes.byref(h))
            if rc != 0:
                found.append(f"#{i}: cannot open ({AT_ERRORS.get(rc, rc)})")
                continue
            dtype = self._get_string_h(h, "DeviceType")
            if device_index >= 0 or "mosaic" in dtype.lower():
                self.handle = h
                self.description = (f"{dtype} SN {self._get_string_h(h, 'SerialNumber')} "
                                    f"(device #{i})")
                return
            found.append(f"#{i}: {dtype}")
            self.lib.AT_Close(h)
        raise DeviceError(f"No Mosaic among the {n} SDK3 device(s): " + "; ".join(found))

    @staticmethod
    def _dll_report(folder: str) -> str:
        """Which DLLs of the SDK folder did atcore actually load? If only atcore itself
        is loaded, the device libraries were not found (a search-path problem); if
        they are loaded, the SDK ran but saw no hardware."""
        try:
            present = sorted(f for f in os.listdir(folder) if f.lower().endswith(".dll"))
        except OSError:
            present = []
        mods = loaded_modules()
        if not mods:
            return f"DLLs in that folder: {', '.join(present) or 'none'}."
        f = os.path.normcase(os.path.abspath(folder))
        here = sorted(os.path.basename(m) for m in mods
                      if os.path.normcase(os.path.dirname(m)) == f)
        at_elsewhere = sorted(m for m in mods if os.path.basename(m).lower().startswith("at")
                              and os.path.normcase(os.path.dirname(m)) != f
                              and os.path.basename(m).lower().endswith(".dll"))
        msg = (f"Loaded from that folder: {', '.join(here) or 'none'} "
               f"(of {len(present)} DLLs there: {', '.join(present)}).")
        if at_elsewhere:
            msg += f" Andor-looking DLLs loaded from elsewhere: {', '.join(at_elsewhere)}."
        return msg

    def _setup_prototypes(self):
        L = self.lib
        H, W, I64 = ctypes.c_int, ctypes.c_wchar_p, ctypes.c_longlong
        L.AT_Open.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        L.AT_Close.argtypes = [H]
        L.AT_SetInt.argtypes = [H, W, I64]
        L.AT_GetInt.argtypes = [H, W, ctypes.POINTER(I64)]
        L.AT_SetFloat.argtypes = [H, W, ctypes.c_double]
        L.AT_GetFloat.argtypes = [H, W, ctypes.POINTER(ctypes.c_double)]
        L.AT_SetBool.argtypes = [H, W, ctypes.c_int]
        L.AT_GetBool.argtypes = [H, W, ctypes.POINTER(ctypes.c_int)]
        L.AT_Command.argtypes = [H, W]
        L.AT_SetEnumString.argtypes = [H, W, W]
        L.AT_GetString.argtypes = [H, W, ctypes.c_wchar_p, ctypes.c_int]
        L.AT_QueueBuffer.argtypes = [H, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int]
        L.AT_Flush.argtypes = [H]
        for fn in ("AT_GetFloatMin", "AT_GetFloatMax"):
            if hasattr(L, fn):
                getattr(L, fn).argtypes = [H, W, ctypes.POINTER(ctypes.c_double)]

    def _call(self, fn: str, *args) -> None:
        with self.lock:
            rc = getattr(self.lib, fn)(*args)
        if rc != 0:
            what = " ".join(str(a) for a in args if isinstance(a, str))   # feature names
            raise DeviceError(f"{fn}({what}) failed: {AT_ERRORS.get(rc, rc)}")

    # --- feature helpers ---
    def get_int(self, feat):
        v = ctypes.c_longlong()
        self._call("AT_GetInt", self.handle, feat, ctypes.byref(v))
        return v.value

    def set_int(self, feat, val):
        self._call("AT_SetInt", self.handle, feat, int(val))

    def set_float(self, feat, val):
        try:
            self._call("AT_SetFloat", self.handle, feat, float(val))
        except DeviceError as exc:
            if "OUTOFRANGE" in str(exc):
                rng = self.float_range(feat)
                lim = f" (allowed {rng[0]:g} … {rng[1]:g})" if rng else ""
                raise DeviceError(f"{exc}: {feat} = {float(val):g}{lim}") from None
            raise

    def float_range(self, feat) -> tuple[float, float] | None:
        """(min, max) of a float feature as the device reports it now, or None."""
        try:
            lo, hi = ctypes.c_double(), ctypes.c_double()
            self._call("AT_GetFloatMin", self.handle, feat, ctypes.byref(lo))
            self._call("AT_GetFloatMax", self.handle, feat, ctypes.byref(hi))
            return lo.value, hi.value
        except (DeviceError, AttributeError):
            return None

    def min_sequence_exposure_ms(self) -> float | None:
        """Shortest SequenceExposureTime the device accepts (ms), or None if unknown."""
        if hasattr(self, "_min_seq_ms"):          # asked once, then cached
            return self._min_seq_ms
        try:
            v = ctypes.c_double()
            self._call("AT_GetFloatMin", self.handle, "SequenceExposureTime", ctypes.byref(v))
            self._min_seq_ms = v.value * 1000 if v.value > 0 else None
        except (DeviceError, AttributeError):
            self._min_seq_ms = None
        return self._min_seq_ms

    def set_bool(self, feat, val: bool):
        self._call("AT_SetBool", self.handle, feat, int(bool(val)))

    def get_bool(self, feat):
        v = ctypes.c_int()
        self._call("AT_GetBool", self.handle, feat, ctypes.byref(v))
        return bool(v.value)

    def set_enum(self, feat, val):
        self._call("AT_SetEnumString", self.handle, feat, val)

    def command(self, feat):
        self._call("AT_Command", self.handle, feat)

    # --- high level ---
    def _queue_mask(self, mask: np.ndarray) -> None:
        if mask.shape != (self.height, self.width):
            raise ValueError(f"Mask shape {mask.shape} != DMD {(self.height, self.width)}")
        size = self.get_int("ImageSizeBytes")
        data = np.ascontiguousarray(mask, dtype=np.uint8).ravel()
        if data.size != size:
            raise DeviceError(f"ImageSizeBytes={size} but mask has {data.size} bytes")
        self._buf = (ctypes.c_ubyte * size).from_buffer_copy(data.tobytes())
        self._call("AT_QueueBuffer", self.handle, self._buf, size)

    def close(self):
        try:
            self.abort()
            self._call("AT_Close", self.handle)
        finally:
            self.lib.AT_FinaliseLibrary()

    def displayed(self) -> np.ndarray | None:
        """The mask on the mirrors now, from software bookkeeping (no SDK call)."""
        play = getattr(self, "_play", None)
        if play is not None:
            mask, done = _sequence_frame(self.frames, *play, time.monotonic())
            if done:
                self._play = None
            return mask
        return self.current if time.monotonic() < self._until else None

    def _showing(self, mask, seconds):
        self.current, self._until = mask, time.monotonic() + seconds

    def abort(self):
        self.current, self._until, self._play = None, 0.0, None
        try:
            self.command("Abort")
        except DeviceError:
            pass

    def is_exposing(self) -> bool:
        return self.get_bool("IsExposing")

    def wait_done(self, timeout: float = 60.0, expected_s: float = 0.0):
        # Sleep through most of the known exposure instead of hammering USB with polls.
        if expected_s > 0.003:
            time.sleep(expected_s - 0.002)
        t0 = time.monotonic()
        while self.is_exposing():
            if time.monotonic() - t0 > timeout:
                raise DeviceError("DMD exposure timed out")
            time.sleep(0.001)

    def clear_memory(self):
        self.abort()
        self.command("ClearSequenceMemory")  # must precede ClearFrameMemory
        self.command("ClearFrameMemory")
        self.frames_loaded = 0

    def upload_frames(self, masks: list[np.ndarray]) -> None:
        if len(masks) > FRAME_MEMORY_LIMIT:
            raise DeviceError(f"{len(masks)} masks exceed DMD frame memory ({FRAME_MEMORY_LIMIT})")
        self.clear_memory()
        self.frames = []
        for m in masks:
            self._queue_mask(m)
            self.command("UploadFrame")
            self.frames_loaded += 1
            self.frames.append(m)

    def prepare_frames(self, exposure_s: float):
        """Configure FrameMemory/InternalExpose once; then call fire_frame per trial."""
        self.abort()
        self.set_enum("OperationMode", "FrameMemory")
        self.set_enum("TriggerMode", "InternalExpose")
        self.set_float("ExposureTime", exposure_s)
        self._exposure = exposure_s

    def fire_frame(self, index: int, wait: bool = True):
        """Expose a stored mask with the settings from prepare_frames (2 SDK calls)."""
        self.set_int("FrameIndex", index)
        self.command("Expose")
        if 0 <= index < len(self.frames):
            self._showing(self.frames[index], self._exposure)
        if wait:
            self.wait_done(timeout=self._exposure + 5, expected_s=self._exposure)

    def expose_frame(self, index: int, exposure_s: float, wait: bool = True):
        self.prepare_frames(exposure_s)
        self.fire_frame(index, wait)

    def expose_live(self, mask: np.ndarray, exposure_s: float, wait: bool = True):
        self.abort()
        self.set_enum("OperationMode", "Live")
        self.set_enum("TriggerMode", "InternalExpose")
        self.set_float("ExposureTime", exposure_s)
        self._queue_mask(mask)
        self.command("Expose")
        self._showing(mask, exposure_s)
        if wait:
            self.wait_done(timeout=exposure_s + 5, expected_s=exposure_s)

    def show_mask(self, mask: np.ndarray) -> None:
        """Display a mask until Abort (TriggerMode InternalSoftware: unlimited time)."""
        self.abort()
        self.set_enum("OperationMode", "Live")
        self.set_enum("TriggerMode", "InternalSoftware")
        self._queue_mask(mask)
        self.command("Expose")
        self._showing(mask, float("inf"))

    def upload_sequence(self, events: list[SequenceEvent], overlap: bool | None = None) -> None:
        """Times are in seconds (the SDK unit). OverlapMode is set first, because it
        decides whether the gaps matter; the events are then fitted to the limits the
        device reports (see fit_events)."""
        self.abort()
        if overlap is not None:
            self.set_overlap(overlap)
        self.command("ClearSequenceMemory")
        events = fit_events(events, getattr(self, "overlap", False),
                            self.float_range("SequenceExposureTime"),
                            self.float_range("SequenceGapTime"))
        for ev in events:
            self.set_int("FrameIndex", ev.frame_index)
            self.set_int("FrameCount", ev.frame_count)
            self.set_int("FrameCycleCount", ev.cycle_count)
            self.set_float("SequenceExposureTime", ev.exposure_s)
            self.set_float("SequenceGapTime", ev.gap_s)
            self.command("UploadSequenceEvent")
        self.events = _played(events, getattr(self, "overlap", False))

    def set_overlap(self, on: bool) -> None:
        """OverlapMode: no mirrors-off time between sequence frames (gaps ignored)."""
        self.set_bool("OverlapMode", on)
        self.overlap = bool(on)

    def run_sequence(self, start: int, length: int, loops: int = 1,
                     continuous: bool = False, wait: bool = False,
                     overlap: bool | None = None):
        self.abort()
        self.set_enum("OperationMode", "ContinuousFrameSequence" if continuous else "FrameSequence")
        self.set_enum("TriggerMode", "InternalExpose")
        if overlap is not None:
            self.set_overlap(overlap)
        self.set_int("SequenceStartIndex", start)
        self.set_int("SequenceLoopLength", length)
        self.set_int("SequenceLoopCount", loops)
        self.command("Expose")
        evs = self.events[start:start + length]
        dur = sum(e.cycle_count * e.frame_count * (e.exposure_s + e.gap_s) for e in evs)
        self._play = (evs, time.monotonic(), float("inf") if continuous else loops)
        if wait and not continuous:
            self.wait_done(timeout=dur * loops + 10, expected_s=dur * loops)
            self._play = None


class SimMosaicDMD:
    """Simulated DMD. Keeps the last displayed mask so the GUI can preview it."""

    def __init__(self, *_, **__):
        self.width, self.height = 1280, 800
        self.frames: list[np.ndarray] = []
        self.events: list[SequenceEvent] = []
        self.frames_loaded = 0
        self.current: np.ndarray | None = None
        self._until = 0.0
        self._play = None
        self.overlap = False

    def close(self):
        pass

    def abort(self):
        self._until = 0.0
        self.current = None
        self._play = None

    def is_exposing(self):
        return time.monotonic() < self._until

    def displayed(self):
        if self._play is not None:
            mask, done = _sequence_frame(self.frames, *self._play, time.monotonic())
            if not done:
                return mask
        return self.current if self.is_exposing() else None

    def set_overlap(self, on):
        self.overlap = bool(on)

    def min_sequence_exposure_ms(self):
        return None

    def wait_done(self, timeout=60.0, expected_s=0.0):
        while self.is_exposing():
            time.sleep(0.001)
        self.current = None

    def clear_memory(self):
        self.abort()
        self.frames, self.events, self.frames_loaded = [], [], 0

    def upload_frames(self, masks):
        if len(masks) > FRAME_MEMORY_LIMIT:
            raise DeviceError(f"{len(masks)} masks exceed DMD frame memory ({FRAME_MEMORY_LIMIT})")
        self.clear_memory()
        for m in masks:
            if m.shape != (self.height, self.width):
                raise ValueError(f"Mask shape {m.shape} != DMD {(self.height, self.width)}")
        self.frames = [m.copy() for m in masks]
        self.frames_loaded = len(masks)

    def prepare_frames(self, exposure_s):
        self.abort()
        self._exposure = exposure_s

    def fire_frame(self, index, wait=True):
        self.expose_frame(index, self._exposure, wait)

    def expose_frame(self, index, exposure_s, wait=True):
        if not 0 <= index < len(self.frames):
            raise DeviceError(f"FrameIndex {index} not loaded (AT_ERR_NOTWRITABLE)")
        self.current = self.frames[index]
        self._until = time.monotonic() + exposure_s
        if wait:
            self.wait_done()

    def expose_live(self, mask, exposure_s, wait=True):
        self.current = mask
        self._until = time.monotonic() + exposure_s
        if wait:
            self.wait_done()

    def show_mask(self, mask):
        self.current = mask
        self._until = float("inf")

    # limits like a real device's (seconds); the gap minimum is not 0
    exp_range = (1e-4, 100.0)
    gap_range = (1e-5, 100.0)

    def upload_sequence(self, events, overlap=None):
        if overlap is not None:
            self.set_overlap(overlap)
        self.events = _played(fit_events(events, self.overlap, self.exp_range,
                                         self.gap_range), self.overlap)

    def run_sequence(self, start, length, loops=1, continuous=False, wait=False,
                     overlap=None):
        if overlap is not None:
            self.set_overlap(overlap)
        evs = self.events[start:start + length]
        for e in evs:
            if not 0 <= e.frame_index < len(self.frames):
                raise DeviceError(f"FrameIndex {e.frame_index} not loaded")
        dur = sum(e.cycle_count * e.frame_count * (e.exposure_s + e.gap_s) for e in evs) * loops
        self.current = None
        self._play = (evs, time.monotonic(), float("inf") if continuous else loops)
        self._until = time.monotonic() + (1e9 if continuous else dur)
        if wait and not continuous:
            self.wait_done()
            self._play = None
