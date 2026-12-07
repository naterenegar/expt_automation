"""Thread-safe line-oriented serial helper shared by the stage and LED drivers.

Reads never block on a long pyserial timeout: the port is opened with a short read
timeout and every call returns as soon as the expected reply has arrived.
"""
from __future__ import annotations

import re
import threading
import time

_EOL = re.compile(rb"[\r\n]")


class DeviceError(RuntimeError):
    pass


class LinePort:
    """Wraps a pyserial port. All access goes through a lock so the poll thread and
    the experiment thread can share a device safely."""

    def __init__(self, port: str, baud: int, eol: bytes = b"\r", timeout: float = 0.5):
        import serial  # imported lazily so simulation works without pyserial

        self.eol = eol
        self.timeout = timeout
        self.lock = threading.RLock()
        self._buf = bytearray()
        # Short low-level timeout: _read_line loops on it, so it only bounds latency.
        self.ser = serial.Serial(port, baudrate=baud, bytesize=8, parity="N",
                                 stopbits=1, timeout=0.01, write_timeout=1.0)
        self.ser.reset_input_buffer()

    def close(self) -> None:
        with self.lock:
            self.ser.close()

    def _read_line(self, timeout: float) -> str | None:
        """Next non-empty line, or None if none arrives within `timeout` seconds."""
        deadline = time.monotonic() + timeout
        while True:
            m = _EOL.search(self._buf)
            while m:
                line = bytes(self._buf[:m.start()])
                del self._buf[:m.end()]
                if line.strip():
                    return line.decode("ascii", errors="replace").strip()
                m = _EOL.search(self._buf)
            if time.monotonic() >= deadline:
                return None
            chunk = self.ser.read(self.ser.in_waiting or 1)   # waits <= 10 ms
            if chunk:
                self._buf += chunk

    def _write(self, cmd: str) -> None:
        # drop any stale, unsolicited bytes so replies stay in sync with commands
        if self.ser.in_waiting:
            self.ser.reset_input_buffer()
        self._buf.clear()
        self.ser.write(cmd.encode("ascii") + self.eol)

    def query(self, cmd: str, n_lines: int = 1, timeout: float | None = None) -> list[str]:
        """Send cmd and return exactly n_lines reply lines (raises on timeout)."""
        with self.lock:
            self._write(cmd)
            out = []
            for _ in range(n_lines):
                line = self._read_line(self.timeout if timeout is None else timeout)
                if line is None:
                    raise DeviceError(f"No reply to {cmd!r} from {self.ser.port}")
                out.append(line)
            return out

    def query_lines(self, cmd: str, first_timeout: float | None = None,
                    gap: float = 0.05) -> list[str]:
        """Send cmd and collect a reply of unknown length: wait up to first_timeout for
        the first line, then keep reading until no new line arrives for `gap` s."""
        with self.lock:
            self._write(cmd)
            lines = []
            line = self._read_line(self.timeout if first_timeout is None else first_timeout)
            while line is not None:
                lines.append(line)
                line = self._read_line(gap)
            return lines
