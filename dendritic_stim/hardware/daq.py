"""NI PCIe-6321 / BNC-2090A: camera trigger TTL for Z-stacks.

On the BNC-2090A the USER1 / USER2 BNCs are not hardwired to a DAQ signal: each one
goes to the USER1 / USER2 spring terminal, which is jumpered by hand to the signal
terminal to bring out (for the camera TTL: a P0.x digital line, with D GND as return).
Settings.bnc_user_wiring records that jumpering so the lines can be labelled.

The task is created once at connect time and reused, because creating an NI-DAQmx
task costs tens of milliseconds.
"""
from __future__ import annotations

import re
import threading
import time


def terminal_name(line: str) -> str:
    """BNC-2090A front-panel name of a DO line: 'Dev1/port0/line3' -> 'P0.3'."""
    m = re.search(r"port(\d+)/line(\d+)$", line)
    return f"P{m.group(1)}.{m.group(2)}" if m else ""


def line_label(line: str, wiring: dict) -> str:
    """'Dev1/port0/line0  (P0.0 → USER1 BNC)' for a line wired to a USER BNC."""
    users = [u for u, l in (wiring or {}).items() if l.strip().lower() == line.lower()]
    term = terminal_name(line)
    if users:
        return f"{line}  ({term + ' → ' if term else ''}{' + '.join(users)} BNC)"
    return f"{line}  ({term})" if term else line


def line_of(text: str) -> str:
    """The DO line in a (possibly labelled) combo entry."""
    return text.strip().split()[0] if text.strip() else ""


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
