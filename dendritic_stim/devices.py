"""Per-device background workers so the GUI thread never touches hardware.

Each device gets a DeviceWorker: a thread with a job queue that runs commands in
order and polls the device (position, LED status) whenever it is idle. Results come
back to the GUI thread through a Qt signal. Devices connect, disconnect and
simulate independently.
"""
from __future__ import annotations

import queue
import threading
import time
import traceback

from PyQt5.QtCore import QObject, pyqtSignal

from .config import Settings

DEVICE_NAMES = ("stage", "led", "dmd", "cam", "ephys")
LABELS = {"stage": "Prior stage", "led": "pE-800 LED", "dmd": "Mosaic DMD",
          "cam": "Camera trigger (NI)", "ephys": "Ephys rig (SSH)"}


def make_device(name: str, s: Settings, simulate: bool):
    if name == "stage":
        from .hardware.prior import PriorStage, SimPriorStage
        return SimPriorStage() if simulate else PriorStage(s.stage_port, s.stage_baud)
    if name == "led":
        from .hardware.coolled import CoolLED, SimCoolLED
        return SimCoolLED() if simulate else CoolLED(s.led_port, s.led_baud)
    if name == "dmd":
        from .hardware.mosaic import MosaicDMD, SimMosaicDMD
        return SimMosaicDMD() if simulate else MosaicDMD(s.atcore_dll, s.dmd_index)
    if name == "cam":
        from .hardware.daq import NICameraTrigger, SimCameraTrigger
        return SimCameraTrigger() if simulate else NICameraTrigger(s.camera_trigger_line)
    if name == "ephys":
        from .hardware.ephys import EphysRig, SimEphysRig
        return SimEphysRig(s) if simulate else EphysRig(s)
    raise KeyError(name)


class _Bridge(QObject):
    """Lives in the GUI thread; runs callbacks there."""
    call = pyqtSignal(object, object)

    def __init__(self):
        super().__init__()
        self.call.connect(lambda cb, args: cb(*args))


_STOP = object()
_WAKE = object()


class DeviceWorker:
    def __init__(self, name: str, bridge: _Bridge):
        self.name, self.bridge = name, bridge
        self.dev = None
        self.simulated = False
        self._q: queue.Queue = queue.Queue()
        self._poll_fn = self._poll_cb = None
        self._poll_interval = 1.0
        self._poll_paused = False
        self._next_poll = 0.0
        self._poll_err_cb = None
        self._thread = threading.Thread(target=self._loop, name=f"dev-{name}", daemon=True)
        self._thread.start()

    # ---- API (call from GUI thread) ----
    def submit(self, fn, on_ok=None, on_err=None):
        """Queue fn(dev). on_ok(result) / on_err(msg) run in the GUI thread."""
        self._q.put((fn, on_ok, on_err))

    def pending(self) -> int:
        return self._q.qsize()

    def set_poll(self, fn, on_result, interval: float, on_error=None):
        self._poll_fn, self._poll_cb, self._poll_err_cb = fn, on_result, on_error
        self._poll_interval = interval
        self.poll_now()

    def pause_polling(self, paused: bool):
        self._poll_paused = paused
        if not paused:
            self.poll_now()

    def poll_now(self):
        self._next_poll = 0.0
        self._q.put(_WAKE)

    def stop(self):
        self._q.put(_STOP)

    # ---- thread ----
    def _emit(self, cb, *args):
        if cb is not None:
            self.bridge.call.emit(cb, args)

    def _loop(self):
        while True:
            polling = self._poll_fn is not None and self.dev is not None and not self._poll_paused
            timeout = max(0.0, self._next_poll - time.monotonic()) if polling else None
            try:
                job = self._q.get(timeout=timeout)
            except queue.Empty:
                job = None
            if job is _STOP:
                return
            if job is _WAKE:
                continue
            if job is not None:
                fn, on_ok, on_err = job
                try:
                    res = fn(self.dev)
                except Exception as exc:
                    traceback.print_exc()
                    self._emit(on_err, f"{type(exc).__name__}: {exc}")
                else:
                    self._emit(on_ok, res)
                continue
            if polling and time.monotonic() >= self._next_poll:
                self._next_poll = time.monotonic() + self._poll_interval
                try:
                    res = self._poll_fn(self.dev)
                except Exception as exc:
                    self._emit(self._poll_err_cb, f"{type(exc).__name__}: {exc}")
                else:
                    self._emit(self._poll_cb, res)


class DeviceManager(QObject):
    state_changed = pyqtSignal(str)          # device name
    message = pyqtSignal(str)                # for the status bar

    def __init__(self, settings: Settings):
        super().__init__()
        self.s = settings
        self.bridge = _Bridge()
        self.workers = {n: DeviceWorker(n, self.bridge) for n in DEVICE_NAMES}
        self.state = {n: ("disconnected", "") for n in DEVICE_NAMES}
        self.busy = False                    # experiment running: no (dis)connects

    # ---- queries ----
    def dev(self, name):
        return self.workers[name].dev if self.state[name][0] == "connected" else None

    def is_connected(self, name) -> bool:
        return self.state[name][0] == "connected"

    def worker(self, name) -> DeviceWorker:
        return self.workers[name]

    def submit(self, name, fn, on_ok=None, on_err=None):
        """Queue a command for a connected device. Errors go to the status bar unless
        on_err is given."""
        if not self.is_connected(name):
            self.message.emit(f"{LABELS[name]} is not connected")
            return False
        self.workers[name].submit(fn, on_ok, on_err or (
            lambda msg: self.message.emit(f"{LABELS[name]}: {msg}")))
        return True

    def _set(self, name, state, msg=""):
        self.state[name] = (state, msg)
        self.state_changed.emit(name)

    # ---- connect / disconnect ----
    def connect_device(self, name):
        if self.busy or self.state[name][0] == "connecting":
            return
        sim = bool(self.s.sim.get(name, True))
        w = self.workers[name]
        self._set(name, "connecting", "simulated" if sim else "")

        def job(_dev):
            if w.dev is not None:
                try:
                    w.dev.close()
                except Exception:
                    pass
                w.dev = None
            w.dev = make_device(name, self.s, sim)
            w.simulated = sim
            return "simulated" if sim else getattr(w.dev, "description", "hardware")

        def ok(desc):
            self.s.autoconnect[name] = True
            self.s.save()
            self._set(name, "connected", desc)
            self.workers[name].poll_now()

        w.submit(job, ok, lambda msg: self._set(name, "error", msg))

    def disconnect_device(self, name):
        if self.busy:
            return
        w = self.workers[name]

        def job(_dev):
            dev, w.dev = w.dev, None
            if dev is not None:
                dev.close()

        def done(*_):
            self.s.autoconnect[name] = False
            self.s.save()
            self._set(name, "disconnected")

        self._set(name, "disconnected")
        w.submit(job, done, lambda msg: self._set(name, "disconnected", msg))

    def close_all(self, timeout: float = 3.0):
        """Called on quit: close every device from its own thread and wait briefly."""
        events = []
        for w in self.workers.values():
            ev = threading.Event()

            def job(_d, w=w, ev=ev):
                try:
                    if w.dev is not None:
                        w.dev.close()
                finally:
                    w.dev = None
                    ev.set()
            w.submit(job)
            w.stop()
            events.append(ev)
        end = time.monotonic() + timeout
        for ev in events:
            ev.wait(max(0.0, end - time.monotonic()))

    def emergency_stop(self):
        """Bypass the job queues: run stop actions on short-lived threads right away."""
        actions = (("dmd", "abort"), ("led", "all_off"), ("stage", "stop"))
        for name, fn in actions:
            dev = self.workers[name].dev
            if dev is not None:
                threading.Thread(target=lambda d=dev, f=fn: _safe(getattr(d, f)),
                                 daemon=True).start()


def _safe(fn):
    try:
        fn()
    except Exception:
        traceback.print_exc()
