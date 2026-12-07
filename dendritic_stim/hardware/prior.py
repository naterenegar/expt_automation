"""Prior OptiScan III controller (stage XY + focus Z) over a USB virtual COM port.

Commands used (from the OptiScan III manual, section 5):
    COMP,0      standard mode (moves return 'R' immediately; poll '$' for motion)
    P           -> "x,y,z"     report position
    G,x,y       absolute XY move
    V,z         absolute Z move (focus)
    C / C,w     report / set the focus step size used by U and D
    U / D       move focus up / down by one C step
    FOCUS       focus-unit info (lines until END)
    $           -> decimal bitfield, 0 = nothing moving
    I           controlled stop, empties command queue
    PS,x,y / PZ,z   set the controller's absolute position; used for zeroing, so the
                    zero lives in the controller (a software offset went stale whenever
                    the controller was power-cycled, as it restarts at 0)

Units: P, G, V, C, U and D are in controller *steps*. For XY a step is normally 1 µm;
for the focus it depends on the drive (FOCUS reports MICRONS/REV), so the µm per Z
step must be calibrated (Stage tab).

On top of the raw controller frame this module keeps a *user frame* (the MaxOne
chip frame): a software origin plus a rotation angle. All GUI/experiment
coordinates are in user-frame microns.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .serial_port import DeviceError, LinePort


def _fmt(v: float) -> str:
    """Whole numbers without decimals; otherwise up to 4 decimals (e.g. 0.25)."""
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return f"{v:.4f}".rstrip("0").rstrip(".")


@dataclass
class Frame:
    """Rigid transform between controller units and user (chip) microns."""
    origin_x: float = 0.0
    origin_y: float = 0.0
    origin_z: float = 0.0
    angle_deg: float = 0.0
    um_per_unit_xy: float = 1.0
    um_per_unit_z: float = 1.0

    def to_user(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        dx = (x - self.origin_x) * self.um_per_unit_xy
        dy = (y - self.origin_y) * self.um_per_unit_xy
        a = math.radians(self.angle_deg)
        u = math.cos(a) * dx + math.sin(a) * dy
        v = -math.sin(a) * dx + math.cos(a) * dy
        w = (z - self.origin_z) * self.um_per_unit_z
        return u, v, w

    def to_stage(self, u: float, v: float, w: float) -> tuple[float, float, float]:
        a = math.radians(self.angle_deg)
        dx = math.cos(a) * u - math.sin(a) * v
        dy = math.sin(a) * u + math.cos(a) * v
        x = self.origin_x + dx / self.um_per_unit_xy
        y = self.origin_y + dy / self.um_per_unit_xy
        z = self.origin_z + w / self.um_per_unit_z
        return x, y, z

    @staticmethod
    def angle_from_points(p1: tuple[float, float], p2: tuple[float, float],
                          axis: str = "x") -> float:
        """Angle (deg) of the user axis given two stage-frame points that should lie
        on the same user axis. axis='x' -> points on a line of constant y (a row);
        axis='y' -> points on a line of constant x (a column)."""
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        if dx == 0 and dy == 0:
            raise ValueError("The two points are identical")
        ang = math.degrees(math.atan2(dy, dx))
        if axis == "y":
            ang -= 90.0
        # keep it in (-90, 90] so a point order swap gives the same answer
        while ang > 90:
            ang -= 180
        while ang <= -90:
            ang += 180
        return ang


class PriorStage:
    def __init__(self, port: str, baud: int = 9600):
        self.port = LinePort(port, baud, eol=b"\r")
        try:
            self.port.query("COMP,0")  # standard mode -> answers "0"
        except Exception:
            self.port.close()
            raise DeviceError("Prior controller did not answer - wrong COM port or "
                              "controller off?") from None

    def close(self) -> None:
        self.port.close()

    # --- raw controller-frame access ---
    def position(self) -> tuple[float, float, float]:
        resp = self.port.query("P")[0]
        try:
            x, y, z = (float(v) for v in resp.split(","))
        except ValueError as exc:
            raise DeviceError(f"Unexpected position reply: {resp!r}") from exc
        return x, y, z

    def _check(self, resp: str, cmd: str) -> None:
        if resp.startswith("E"):
            raise DeviceError(f"Stage error for {cmd!r}: {resp}")

    def move_xy(self, x: float, y: float) -> None:
        cmd = f"G,{round(x)},{round(y)}"
        self._check(self.port.query(cmd)[0], cmd)

    def move_z(self, z: float) -> None:
        """Absolute focus move, in whole controller steps (the manual: 'in steps')."""
        cmd = f"V,{round(z)}"
        self._check(self.port.query(cmd)[0], cmd)

    def set_position_xy(self, x: float = 0, y: float = 0) -> None:
        """Redefine the controller's current XY position (used to zero)."""
        self.wait_idle()
        cmd = f"PS,{_fmt(x)},{_fmt(y)}"
        self._check(self.port.query(cmd)[0], cmd)

    def set_position_z(self, z: float = 0) -> None:
        """Redefine the controller's current Z position (used to zero)."""
        self.wait_idle()
        cmd = f"PZ,{_fmt(z)}"
        self._check(self.port.query(cmd)[0], cmd)

    def focus_step(self) -> float:
        """Current focus step size (controller units) used by U and D."""
        resp = self.port.query("C")[0]
        try:
            return float(resp)
        except ValueError as exc:
            raise DeviceError(f"Unexpected reply to 'C': {resp!r}") from exc

    def set_focus_step(self, step: float) -> float:
        """Set the U/D step and return what the controller actually reports back."""
        cmd = f"C,{max(1, round(step))}"     # whole steps, at least one
        self._check(self.port.query(cmd)[0], cmd)
        return self.focus_step()

    def focus_up(self) -> None:
        self._check(self.port.query("U")[0], "U")

    def focus_down(self) -> None:
        self._check(self.port.query("D")[0], "D")

    def focus_info(self) -> list[str]:
        return [l for l in self.port.query_lines("FOCUS") if l.upper() != "END"]

    def is_moving(self) -> bool:
        resp = self.port.query("$")[0]
        try:
            return int(resp) != 0
        except ValueError:
            return False

    def wait_idle(self, timeout: float = 30.0) -> None:
        t0 = time.monotonic()
        while self.is_moving():
            if time.monotonic() - t0 > timeout:
                raise DeviceError("Stage move timed out")
            time.sleep(0.02)

    def stop(self) -> None:
        self.port.query("I")


class SimPriorStage:
    """In-memory stand-in with simple finite-speed motion."""

    SPEED = 2000.0  # units / s

    def __init__(self, *_, **__):
        self._step_z = 50.0
        self._pos = [0.0, 0.0, 0.0]
        self._target = [0.0, 0.0, 0.0]
        self._t = time.monotonic()

    def _update(self):
        now = time.monotonic()
        step = self.SPEED * (now - self._t)
        self._t = now
        for i in range(3):
            d = self._target[i] - self._pos[i]
            self._pos[i] += max(-step, min(step, d))

    def close(self):
        pass

    def position(self):
        self._update()
        return tuple(self._pos)

    def move_xy(self, x, y):
        self._update()
        self._target[0], self._target[1] = float(round(x)), float(round(y))

    def move_z(self, z):
        self._update()
        self._target[2] = float(round(z))

    def set_position_xy(self, x=0, y=0):
        self._update()
        for i, v in ((0, x), (1, y)):
            d = float(v) - self._pos[i]
            self._pos[i] += d
            self._target[i] += d

    def set_position_z(self, z=0):
        self._update()
        d = float(z) - self._pos[2]
        self._pos[2] += d
        self._target[2] += d

    def focus_step(self):
        return self._step_z

    def set_focus_step(self, step):
        self._step_z = float(max(1, round(step)))
        return self._step_z

    def focus_up(self):
        self._update()
        self._target[2] = round(self._target[2] + self._step_z, 4)

    def focus_down(self):
        self._update()
        self._target[2] = round(self._target[2] - self._step_z, 4)

    def focus_info(self):
        return ["FOCUS = SIMULATED"]

    def is_moving(self):
        self._update()
        return any(abs(p - t) > 1e-9 for p, t in zip(self._pos, self._target))

    def wait_idle(self, timeout=30.0):
        t0 = time.monotonic()
        while self.is_moving():
            if time.monotonic() - t0 > timeout:
                raise DeviceError("Stage move timed out")
            time.sleep(0.01)

    def stop(self):
        self._update()
        self._target = list(self._pos)
