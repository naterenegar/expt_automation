"""Serial-port emulators for the pE-800 and Prior OptiScan III, served on a pseudo-terminal.

Unlike the in-process simulators, these exercise the *real* drivers end-to-end through
pyserial (timeouts, line endings, byte-by-byte reads), so they catch I/O-latency bugs.
Linux/macOS only (uses os.openpty).
"""
from __future__ import annotations

import os
import re
import threading
import time
import tty

CHANNELS = "ABCDEFGH"


class _PtyDevice:
    eol = b"\r"
    baud = 9600

    def __init__(self):
        self.master, slave = os.openpty()
        tty.setraw(slave)
        self.port = os.ttyname(slave)
        self._slave = slave
        self.received: list[str] = []
        self._stop = False
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _send(self, text: str):
        data = text.encode("ascii") + self.eol
        time.sleep(len(data) * 10 / self.baud)         # emulate wire time at 9600 baud
        os.write(self.master, data)

    def _loop(self):
        buf = b""
        while not self._stop:
            try:
                chunk = os.read(self.master, 256)
            except OSError:
                return
            buf += chunk
            while True:
                m = re.search(rb"[\r\n]", buf)
                if not m:
                    break
                line, buf = buf[:m.start()].decode(), buf[m.end():]
                if line:
                    self.received.append(line)
                    time.sleep(0.002)                   # controller processing time
                    for reply in self.handle(line):
                        self._send(reply)

    def close(self):
        self._stop = True
        for fd in (self.master, self._slave):
            try:
                os.close(fd)
            except OSError:
                pass


class FakePE800(_PtyDevice):
    eol = b"\r\n"

    def __init__(self, keep_lit_selected: bool = False, csx_set: bool = True):
        # keep_lit_selected: refuse to deselect a line while it is on (CxX ignored)
        self.state = {c: {"sel": False, "on": False, "i": 0} for c in CHANNELS}
        self.keep_lit_selected = keep_lit_selected
        self.csx_set = csx_set          # False: unit without the CSX set command
        super().__init__()

    def _csx(self):
        # replies carry an explicit decimal point, e.g. CSXASN012.5 (tenths -> percent)
        return "CSX" + "".join(f"{c}{'S' if s['sel'] else 'X'}{'N' if s['on'] else 'F'}"
                               f"{s['i'] // 10:03d}.{s['i'] % 10}"
                               for c, s in self.state.items())

    def handle(self, cmd):
        if cmd == "LAMS":
            return [f"LAM:{c}:{wl}" for c, wl in zip(CHANNELS, (365, 400, 435, 470, 500, 550,
                                                                580, 635))]
        if cmd == "CSX?":
            return [self._csx()]
        if cmd in ("CSF", "CSN"):
            for s in self.state.values():
                if s["sel"]:
                    s["on"] = cmd == "CSN"
            return [self._csx()]
        if self.csx_set and re.fullmatch(r"CSX(?:[A-H][SX][NF]\d{1,4})+", cmd):
            for c, sel, on, n in re.findall(r"([A-H])([SX])([NF])(\d{1,4})", cmd[3:]):
                s = self.state[c]
                s["on"], s["i"] = on == "N", int(n)
                s["sel"] = sel == "S"
            return [self._csx()]
        m = re.fullmatch(r"C([A-H])IX(\d+)", cmd)
        if m:
            self.state[m[1]]["i"] = int(m[2])
            n = int(m[2])
            return [f"C{m[1]}IX{n // 10:03d}.{n % 10}"]
        m = re.fullmatch(r"C([A-H])([NFSX])", cmd)
        if m:
            s = self.state[m[1]]
            if m[2] in "NF":
                s["on"] = m[2] == "N"
            elif not (m[2] == "X" and s["on"] and self.keep_lit_selected):
                s["sel"] = m[2] == "S"
            return [cmd]
        return ["?"]


class FakePrior(_PtyDevice):
    """int_only=True mimics a controller that only takes whole units: C rounds the
    step to an integer and V with decimals is rejected with E,4 (string parse)."""

    def __init__(self, int_only: bool = False):
        self.pos = [0, 0, 0]
        self.step_z = 1.0
        self.int_only = int_only
        super().__init__()

    @staticmethod
    def _num(v):
        return str(int(v)) if float(v).is_integer() else f"{v:g}"

    def handle(self, cmd):
        parts = re.split(r"[ ,]+", cmd.strip())
        c, raw = parts[0].upper(), [a for a in parts[1:] if a]
        if self.int_only and c == "V" and any("." in a for a in raw):
            return ["E,4"]
        args = [float(a) for a in raw]
        if c == "P":
            return [",".join(self._num(v) for v in self.pos)]
        if c == "G":
            self.pos[0], self.pos[1] = args[:2]
            return ["R"]
        if c == "V":
            self.pos[2] = args[0]
            return ["R"]
        if c == "C":
            if not args:
                return [self._num(self.step_z)]
            self.step_z = float(max(1, round(args[0]))) if self.int_only else args[0]
            return ["0"]
        if c in ("U", "D"):
            d = args[0] if args else self.step_z
            self.pos[2] = round(self.pos[2] + (d if c == "U" else -d), 6)
            return ["R"]
        if c == "FOCUS":
            return ["FOCUS = NORMAL", "TYPE = 0", "MICRONS/REV = 100", "END"]
        if c == "$":
            return ["0"]
        if c == "PS":
            if not args:
                return [",".join(self._num(v) for v in self.pos[:2])]
            self.pos[0], self.pos[1] = args[:2]
            return ["0"]
        if c == "PZ":
            if not args:
                return [self._num(self.pos[2])]
            self.pos[2] = args[0]
            return ["0"]
        if c == "COMP":
            return ["0"]
        if c in ("I", "K"):
            return ["R"]
        return ["E,5"]
