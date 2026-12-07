"""NI PCIe-6321 / BNC-2090: camera trigger TTL for Z-stacks.

The task is created once at connect time and reused, because creating an NI-DAQmx
task costs tens of milliseconds.
"""
from __future__ import annotations

import threading
import time


def list_do_lines() -> list[str]:
    try:
        import nidaqmx.system
        lines = []
        for dev in nidaqmx.system.System.local().devices:
            lines.extend(l.name for l in dev.do_lines)
        return lines
    except Exception:
        return []


class NICameraTrigger:
    def __init__(self, line: str):
        import nidaqmx

        self.line = line
        self.lock = threading.Lock()
        self._task = nidaqmx.Task()
        try:
            self._task.do_channels.add_do_chan(line)
            self._task.start()
            self._task.write(False)
        except Exception:
            self._task.close()
            raise

    def close(self):
        with self.lock:
            try:
                self._task.write(False)
            finally:
                self._task.close()

    def trigger(self, pulse_ms: float) -> None:
        with self.lock:
            self._task.write(True)
            time.sleep(pulse_ms / 1000.0)
            self._task.write(False)


class SimCameraTrigger:
    def __init__(self, *_, **__):
        self.pulses = 0

    def close(self):
        pass

    def trigger(self, pulse_ms: float) -> None:
        self.pulses += 1
        time.sleep(pulse_ms / 1000.0)
