"""CoolLED pE-800 illumination platform over USB virtual serial port.

Commands used (DOC-048 Iss 4):
    LAMS        report wavelength of all channels
    CSX?        on/off, selection and 0.1 % intensity of all channels in one line
                e.g.  CSXASN0500BXF0000...  (channel, S/X selected, N/F on, intensity*10)
    CxIXn       set channel x intensity, n = 0..1000 (tenths of a percent)
    CxN / CxF   channel x on / off at its current intensity
    CxS / CxX   select / deselect channel x
    CSF         all selected channels off
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .serial_port import DeviceError, LinePort

CHANNELS = "ABCDEFGH"
# intensity is "0125" (tenths, as in the command) or "012.5" (as the replies show it)
_CSX_RE = re.compile(r"([A-H])([SX])([NF])(\d{1,4}(?:\.\d+)?)")
_LAM_RE = re.compile(r"LAM:([A-H]):(\S+)")


_NM_RE = re.compile(r"(\d{3,4})")


def wavelength_nm(text: str) -> int | None:
    """'470' / '470nm' / 'LED470' -> 470; anything without a wavelength -> None."""
    m = _NM_RE.search(str(text))
    return int(m.group(1)) if m else None


def lines_by_wavelength(wavelengths: dict[str, str]) -> list[tuple[int, str]]:
    """[(nm, channel)] for channels with a known wavelength, sorted by wavelength.
    Channel letters stay internal: the UI only ever shows the nm value."""
    out = [(wavelength_nm(wl), ch) for ch, wl in wavelengths.items()]
    return sorted((nm, ch) for nm, ch in out if nm is not None)


def channel_for(wavelengths: dict[str, str], nm: int) -> str | None:
    for n, ch in lines_by_wavelength(wavelengths):
        if n == int(nm):
            return ch
    return None


@dataclass
class ChannelState:
    channel: str
    wavelength: str = "?"
    selected: bool = False
    on: bool = False
    intensity: float = 0.0  # percent

    @property
    def nm(self) -> int | None:
        return wavelength_nm(self.wavelength)


def parse_csx(reply: str, decimal: bool = True) -> dict[str, tuple[bool, bool, float]]:
    """Parse a CSS?/CSX? reply into {channel: (selected, on, intensity%)}."""
    body = reply.strip()
    for prefix in ("CSX", "CSS"):
        if body.startswith(prefix):
            body = body[len(prefix):]
            break
    out = {}
    for ch, sel, on, n in _CSX_RE.findall(body):
        if "." in n:                 # explicit decimal point: already in percent
            val = float(n)
        else:                        # CSX without a point: tenths; CSS: whole percent
            val = int(n) / 10.0 if decimal else float(n)
        out[ch] = (sel == "S", on == "N", val)
    return out


class CoolLED:
    def __init__(self, port: str, baud: int = 9600):
        self.port = LinePort(port, baud, eol=b"\r\n", timeout=0.5)
        # Set commands answer with one line (e.g. "CBI056"). If this unit turns out not
        # to answer, stop waiting for replies instead of paying a timeout per command.
        self._expect_reply = True
        try:
            self.wavelengths = self._read_wavelengths()
        except Exception:
            self.port.close()      # don't leave the COM port locked after a failed connect
            raise

    def close(self) -> None:
        try:
            self.all_off()
        finally:
            self.port.close()

    def _read_wavelengths(self) -> dict[str, str]:
        lines = self.port.query_lines("LAMS", first_timeout=1.0)
        if not lines:
            raise DeviceError("pE-800 did not answer LAMS - wrong COM port or unit off?")
        wl = {}
        for line in lines:
            m = _LAM_RE.search(line)
            if m:
                wl[m.group(1)] = m.group(2)
        return {ch: wl.get(ch, "?") for ch in CHANNELS}

    def _cmd(self, cmd: str) -> None:
        if not self._expect_reply:
            with self.port.lock:
                self.port._write(cmd)
            return
        try:
            self.port.query(cmd, timeout=0.3)
        except DeviceError:
            self._expect_reply = False

    def status(self) -> list[ChannelState]:
        reply = next((l for l in self.port.query("CSX?") if l.startswith("CSX")), "")
        parsed = parse_csx(reply, decimal=True)
        return [ChannelState(ch, self.wavelengths.get(ch, "?"), *parsed.get(ch, (False, False, 0.0)))
                for ch in CHANNELS]

    def set_intensity(self, ch: str, percent: float) -> None:
        n = max(0, min(1000, round(percent * 10)))
        self._cmd(f"C{ch}IX{n}")

    def select(self, ch: str, selected: bool = True) -> None:
        self._cmd(f"C{ch}{'S' if selected else 'X'}")

    def set_on(self, ch: str, on: bool) -> None:
        self._cmd(f"C{ch}{'N' if on else 'F'}")

    def set_channel(self, ch: str, selected: bool, on: bool,
                    percent: float | None = None) -> ChannelState:
        """Set selection and on/off of one line in one command (CSXxsfn, manual DOC-048),
        then read back what the unit actually did. Returns the line's new state.

        If the unit ignored part of it (e.g. a lit line stayed selected), fall back to the
        single commands in a safe order: off before deselect, select before on."""
        if percent is None:
            percent = next((st.intensity for st in self.status() if st.channel == ch), 0.0)
        n = max(0, min(1000, round(percent * 10)))
        self._cmd(f"CSX{ch}{'S' if selected else 'X'}{'N' if on else 'F'}{n}")
        st = next(st for st in self.status() if st.channel == ch)
        if (st.selected, st.on) != (selected, on):
            steps = ([f"C{ch}S", f"C{ch}{'N' if on else 'F'}"] if selected else
                     [f"C{ch}F", f"C{ch}X"] if not on else [f"C{ch}N", f"C{ch}X"])
            for c in steps:
                self._cmd(c)
            st = next(st for st in self.status() if st.channel == ch)
        return st

    def selected_on(self, on: bool) -> None:
        """Global switch: all selected channels on / off at their set intensity."""
        self._cmd("CSN" if on else "CSF")

    def all_off(self) -> None:
        self._cmd("CSF")                      # all selected channels off
        for st in self.status():              # then anything still on
            if st.on:
                self._cmd(f"C{st.channel}F")


class SimCoolLED:
    def __init__(self, *_, **__):
        # deliberately not in wavelength order, like a real unit can be
        self.wavelengths = dict(zip(CHANNELS, ["470", "365", "635", "400", "550", "435",
                                               "580", "500"]))
        self._state = {ch: ChannelState(ch, self.wavelengths[ch]) for ch in CHANNELS}

    def close(self):
        pass

    def status(self):
        return [ChannelState(**vars(s)) for s in self._state.values()]

    def set_intensity(self, ch, percent):
        self._state[ch].intensity = round(max(0.0, min(100.0, percent)), 1)

    def select(self, ch, selected=True):
        self._state[ch].selected = selected

    def set_on(self, ch, on):
        self._state[ch].on = on

    def set_channel(self, ch, selected, on, percent=None):
        st = self._state[ch]
        st.selected, st.on = selected, on
        if percent is not None:
            self.set_intensity(ch, percent)
        return ChannelState(**vars(st))

    def selected_on(self, on):
        for s in self._state.values():
            if s.selected:
                s.on = on

    def all_off(self):
        for s in self._state.values():
            s.on = False
