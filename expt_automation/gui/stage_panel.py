from __future__ import annotations

import threading
import time

import numpy as np
from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGridLayout, QGroupBox,
                             QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout,
                             QWidget)

from ..hardware.mosaic import SequenceEvent
from ..hardware.prior import Frame
from .common import dspin, start_worker


def step_ok(want_units: float, got_units: float, um_per_unit: float) -> bool:
    """Is the controller's focus step close enough to the request? A fine focus drive
    rounds to whole steps (e.g. 0.02 µm), which is fine; a coarse one that turns
    0.25 µm into 1 µm is not."""
    if got_units <= 0:
        return False
    err_um = abs(got_units - want_units) * um_per_unit
    return err_um <= max(0.011, 0.02 * want_units * um_per_unit)


class ZStackWorker(QObject):
    """Moves to the bottom plane with an absolute move, then steps up with 'U' using a
    focus step ('C') that is read back and verified before the stack starts.

    At each plane: wait the dwell time, then expose an all-on (white) mask on the DMD
    for the exposure time, as a one-event DMD sequence. The camera is triggered by the
    DMD's own exposure-active output, so the PC sends no trigger. The time between
    planes is not critical and is set by the stage moves."""
    step = pyqtSignal(int, int, float)     # i, n, z_user (measured)
    finished = pyqtSignal(bool, str)

    def __init__(self, stage, dmd, frame: Frame, bottom_um, step_um, n, dwell_s,
                 exposure_ms):
        super().__init__()
        self.stage, self.dmd, self.frame = stage, dmd, frame
        self.bottom, self.step_um, self.n = bottom_um, step_um, n
        self.dwell, self.exposure_ms = dwell_s, exposure_ms
        self._abort = threading.Event()

    def abort(self):
        self._abort.set()

    def run(self):
        st, f = self.stage, self.frame
        x, y, z0 = st.position()
        try:
            want = self.step_um / f.um_per_unit_z
            got = st.set_focus_step(want)
            if not step_ok(want, got, f.um_per_unit_z):
                raise ValueError(f"controller set the focus step to {got * f.um_per_unit_z:g} "
                                 f"µm instead of {self.step_um:g} µm - stack not started")
            dmd = self.dmd
            white = np.ones((dmd.height, dmd.width), np.uint8)
            dmd.upload_frames([white])
            dmd.upload_sequence([SequenceEvent(0, exposure_s=self.exposure_ms / 1000.0)])
            u, v, _ = f.to_user(x, y, z0)
            st.move_z(f.to_stage(u, v, self.bottom)[2])
            st.wait_idle()
            for i in range(self.n):
                if self._abort.is_set():
                    raise InterruptedError
                if i:
                    st.focus_up()
                    st.wait_idle()
                time.sleep(self.dwell)
                if self._abort.is_set():
                    raise InterruptedError
                dmd.run_sequence(0, 1, 1, wait=True)     # white mask for the exposure
                self.step.emit(i + 1, self.n, f.to_user(*st.position())[2])
            msg, ok = f"Z-stack done ({self.n} planes)", True
        except InterruptedError:
            msg, ok = "Z-stack aborted", False
        except Exception as exc:
            msg, ok = f"Z-stack error: {exc}", False
        finally:
            try:
                self.dmd.abort()
            except Exception:
                pass
            try:
                st.move_z(z0)   # return to where we started
                st.wait_idle()
            except Exception:
                pass
        self.finished.emit(ok, msg)


class StagePanel(QWidget):
    position_changed = pyqtSignal(float, float, float)   # chip-frame µm

    def __init__(self, settings, manager, parent=None):
        super().__init__(parent)
        self.s = settings
        self.mgr = manager
        # Zeroing now happens in the controller (PS/PZ). Old versions kept a software
        # origin in the settings file, which went stale when the controller restarted
        # at 0 - drop it.
        if any((settings.stage_origin_x, settings.stage_origin_y, settings.stage_origin_z)):
            settings.stage_origin_x = settings.stage_origin_y = settings.stage_origin_z = 0.0
            settings.save()
        self.frame = self._frame_from_settings()
        self._p1 = self._p2 = None
        self._raw = None              # last polled controller position
        self._jog_busy = False
        self._zworker = None
        self._build()
        self.mgr.worker("stage").set_poll(lambda d: d.position(), self._on_position, 0.25,
                                          self._on_poll_error)
        self.mgr.state_changed.connect(self._state_changed)
        self._state_changed("stage")

    def _frame_from_settings(self) -> Frame:
        s = self.s
        return Frame(s.stage_origin_x, s.stage_origin_y, s.stage_origin_z, s.stage_angle_deg,
                     s.stage_um_per_unit_xy, s.stage_um_per_unit_z)

    def _store_frame(self):
        f = self.frame
        self.s.stage_origin_x, self.s.stage_origin_y, self.s.stage_origin_z = \
            f.origin_x, f.origin_y, f.origin_z
        self.s.stage_angle_deg = f.angle_deg
        self.s.save()

    def _state_changed(self, name):
        if name != "stage":
            return
        self.frame.um_per_unit_xy = self.s.stage_um_per_unit_xy
        self.frame.um_per_unit_z = self.s.stage_um_per_unit_z
        on = self.mgr.is_connected("stage")
        self.setEnabled(on)
        if on:
            self._ctrl_step = None
            self.read_focus_step()
        if not on:
            self._raw = None
            for ax in "XYZ":
                self.lbl[ax].setText("—")
            self.raw_lbl.setText("stage not connected (Hardware tab)")

    # ---------- UI ----------
    def _build(self):
        root = QHBoxLayout(self)
        self.responsive = root           # columns stack in a narrow window
        left = QVBoxLayout()
        root.addLayout(left, 1)

        # position readout
        g = QGroupBox("Position (chip frame, µm)")
        grid = QGridLayout(g)
        self.lbl = {}
        for row, ax in enumerate("XYZ"):
            grid.addWidget(QLabel(f"<b>{ax}</b>"), row, 0)
            self.lbl[ax] = QLabel("—")
            self.lbl[ax].setStyleSheet("font: 16pt monospace;")
            self.lbl[ax].setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(self.lbl[ax], row, 1)
        self.raw_lbl = QLabel("raw: —")
        self.raw_lbl.setStyleSheet("color:#888;")
        grid.addWidget(self.raw_lbl, 3, 0, 1, 2)
        self.angle_lbl = QLabel()
        grid.addWidget(self.angle_lbl, 4, 0, 1, 2)
        left.addWidget(g)

        # zero
        g = QGroupBox("Zero at the current location")
        g.setToolTip("Sets the controller's own position to 0 (PS / PZ)")
        h = QHBoxLayout(g)
        for text, axes in (("Zero XY", "xy"), ("Zero Z", "z"), ("Zero XYZ", "xyz")):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, a=axes: self.zero(a))
            h.addWidget(b)
        left.addWidget(g)

        # jog
        g = QGroupBox("Step")
        grid = QGridLayout(g)
        self.step_xy = dspin(10, 0.1, 10000, 1, 1, "µm")
        self.step_z = dspin(1, 0.01, 1000, 2, 0.1, "µm")
        grid.addWidget(QLabel("XY step"), 0, 0)
        grid.addWidget(self.step_xy, 0, 1, 1, 2)
        grid.addWidget(QLabel("Z step"), 1, 0)
        grid.addWidget(self.step_z, 1, 1, 1, 2)
        self.zstep_lbl = QLabel("controller focus step: —")
        self.zstep_lbl.setWordWrap(True)
        read = QPushButton("Read from controller")
        read.setToolTip("Query the focus step size ('C') and put it in the Z step box")
        read.clicked.connect(self.read_focus_step)
        grid.addWidget(self.zstep_lbl, 2, 0, 1, 4)
        grid.addWidget(read, 2, 4)
        btns = {"↑ +Y": (0, 1, 0, 3, 1), "← −X": (-1, 0, 0, 4, 0), "→ +X": (1, 0, 0, 4, 2),
                "↓ −Y": (0, -1, 0, 5, 1), "Focus ↑ (+Z)": (0, 0, 1, 3, 4),
                "Focus ↓ (−Z)": (0, 0, -1, 5, 4)}
        for text, (dx, dy, dz, r, c) in btns.items():
            b = QPushButton(text)
            b.setAutoRepeat(True)
            b.setAutoRepeatDelay(400)
            b.setAutoRepeatInterval(250)
            b.clicked.connect(lambda _=False, d=(dx, dy, dz): self.jog(*d))
            grid.addWidget(b, r, c)
        stop = QPushButton("STOP")
        stop.setStyleSheet("background:#c0392b;color:white;font-weight:bold;")
        stop.clicked.connect(self.stop)
        grid.addWidget(stop, 4, 1)
        left.addWidget(g)

        # go to
        g = QGroupBox("Go to (chip frame, µm)")
        h = QHBoxLayout(g)
        self.goto = [dspin(0, -1e5, 1e5, 1, 10) for _ in range(3)]
        for ax, w in zip("XYZ", self.goto):
            h.addWidget(QLabel(ax))
            h.addWidget(w)
        b = QPushButton("Go")
        b.clicked.connect(self.go_to)
        h.addWidget(b)
        left.addWidget(g)
        left.addStretch()

        right = QVBoxLayout()
        root.addLayout(right, 1)

        # rotation
        g = QGroupBox("Rotate coordinate system")
        f = QFormLayout(g)
        f.addRow(QLabel("Move to two features that should lie on the same chip axis\n"
                        "(e.g. two electrodes in one row), record each, then compute."))
        self.axis_combo = QComboBox()
        self.axis_combo.addItems(["Points share a row (chip X axis)",
                                  "Points share a column (chip Y axis)"])
        f.addRow(self.axis_combo)
        h = QHBoxLayout()
        self.p1_btn, self.p2_btn = QPushButton("Record point 1"), QPushButton("Record point 2")
        self.p1_btn.clicked.connect(lambda: self.record_point(1))
        self.p2_btn.clicked.connect(lambda: self.record_point(2))
        h.addWidget(self.p1_btn)
        h.addWidget(self.p2_btn)
        f.addRow(h)
        self.pts_lbl = QLabel("P1: —   P2: —")
        f.addRow(self.pts_lbl)
        self.angle_spin = dspin(self.frame.angle_deg, -180, 180, 3, 0.1, "°")
        b = QPushButton("Compute from points")
        b.clicked.connect(self.compute_angle)
        f.addRow(b)
        h = QHBoxLayout()
        h.addWidget(self.angle_spin)
        b = QPushButton("Apply angle")
        b.clicked.connect(lambda: self.set_angle(self.angle_spin.value()))
        h.addWidget(b)
        f.addRow("Angle", h)
        right.addWidget(g)

        # z stack
        g = QGroupBox("Z-stack (deeper → higher)")
        f = QFormLayout(g)
        s = self.s
        self.z_bottom = dspin(s.zstack_bottom_um, -5000, 5000, 2, 1, "µm")
        self.z_top = dspin(s.zstack_top_um, -5000, 5000, 2, 1, "µm")
        self.z_step = dspin(s.zstack_step_um, 0.01, 1000, 2, 0.1, "µm")
        self.z_dwell = dspin(s.zstack_dwell_s, 0, 60, 3, 0.05, "s")
        self.z_dwell.setToolTip("Wait after the stage reaches a plane, before the light")
        self.z_exposure = dspin(s.zstack_exposure_ms, 0.1, 60000, 1, 1, "ms")
        self.z_exposure.setToolTip("White mask on the DMD at each plane. The camera is "
                                   "triggered by the DMD's exposure-active signal.")
        self.z_relative = QCheckBox("Relative to current Z")
        self.z_relative.setChecked(True)
        for label, spin in (("Bottom (deepest)", self.z_bottom), ("Top", self.z_top)):
            h = QHBoxLayout()
            h.addWidget(spin, 1)
            b = QPushButton("Set Z")
            b.setToolTip("Use the stage's current Z (turns off 'Relative to current Z')")
            b.clicked.connect(lambda _=False, sp=spin: self.set_z_here(sp))
            h.addWidget(b)
            f.addRow(label, h)
        f.addRow("Step", self.z_step)
        f.addRow("Dwell before light", self.z_dwell)
        f.addRow("Exposure (white mask)", self.z_exposure)
        f.addRow(self.z_relative)
        self.z_info = QLabel()
        f.addRow(self.z_info)
        h = QHBoxLayout()
        self.z_run = QPushButton("Run Z-stack")
        self.z_run.clicked.connect(self.run_zstack)
        self.z_stop = QPushButton("Abort")
        self.z_stop.setEnabled(False)
        self.z_stop.clicked.connect(lambda: self._zworker.abort())
        h.addWidget(self.z_run)
        h.addWidget(self.z_stop)
        f.addRow(h)
        for w in (self.z_bottom, self.z_top, self.z_step):
            w.valueChanged.connect(self._update_z_info)
        self._update_z_info()
        right.addWidget(g)
        right.addStretch()
        self._update_angle_label()

    def set_z_scale(self, um_per_step: float):
        """Set µm per controller Z step (from the Hardware tab)."""
        if um_per_step <= 0 or abs(um_per_step - self.frame.um_per_unit_z) < 1e-12:
            return
        self.s.stage_um_per_unit_z = self.frame.um_per_unit_z = um_per_step
        self.s.save()
        self._ctrl_step = None
        if self._raw is not None:
            self._on_position(self._raw)

    # ---------- actions (all hardware access goes through the stage worker) ----------
    def _on_position(self, pos):
        self._raw = pos
        x, y, z = pos
        u, v, w = self.frame.to_user(x, y, z)
        self.lbl["X"].setText(f"{u:10.1f}")
        self.lbl["Y"].setText(f"{v:10.1f}")
        self.lbl["Z"].setText(f"{w:10.2f}")
        self.position_changed.emit(u, v, w)
        self.raw_lbl.setText(f"raw controller: {x:.0f}, {y:.0f}, {z:g}")

    def _on_poll_error(self, msg):
        self.raw_lbl.setText(f"position read error: {msg}")

    def _submit(self, fn, on_ok=None):
        def ok(res):
            self.mgr.worker("stage").poll_now()
            if on_ok:
                on_ok(res)
        return self.mgr.submit("stage", fn, ok)

    def stop(self):
        dev = self.mgr.dev("stage")
        if dev is not None:      # bypass the queue so STOP is immediate
            threading.Thread(target=dev.stop, daemon=True).start()

    def jog(self, dx, dy, dz):
        if self._jog_busy:       # auto-repeat: drop clicks while a jog is in flight
            return
        sxy, sz, f = self.step_xy.value(), self.step_z.value(), self.frame
        want = sz / f.um_per_unit_z            # focus step in controller units
        known = getattr(self, "_ctrl_step", None)

        def job(d):
            if dz:
                # Z: relative U/D moves with a verified 'C' step (absolute V moves can be
                # limited to whole units on this controller)
                step = known
                if step is None or abs(step - max(1, round(want))) > 1e-6:
                    step = d.set_focus_step(want)
                (d.focus_up if dz > 0 else d.focus_down)()
                return step
            u, v, w = f.to_user(*d.position())
            x, y, _ = f.to_stage(u + dx * sxy, v + dy * sxy, w)
            d.move_xy(x, y)
            return None

        def done(step=None):
            self._jog_busy = False
            if step is not None:
                self._show_focus_step(step, requested_um=sz)
            self.mgr.worker("stage").poll_now()

        self._jog_busy = True
        if not self.mgr.submit("stage", job, done, lambda msg: (done(), self._err(msg))):
            self._jog_busy = False

    def read_focus_step(self):
        def ok(step):
            self._show_focus_step(step)
            self.step_z.setValue(step * self.frame.um_per_unit_z)
        self.mgr.submit("stage", lambda d: d.focus_step(), ok,
                        lambda m: self.zstep_lbl.setText(f"could not read focus step: {m}"))

    def _show_focus_step(self, step, requested_um=None):
        """Show the controller's focus step; warn if it isn't what was asked for."""
        self._ctrl_step = step
        um = step * self.frame.um_per_unit_z
        u = self.frame.um_per_unit_z
        if requested_um is not None and not step_ok(requested_um / u, step, u):
            self.zstep_lbl.setText(
                f"<span style='color:#c0392b'><b>⚠ controller focus step is {um:g} µm</b>, "
                f"not the requested {requested_um:g} µm: the controller did not accept "
                "that step size.</span>")
        else:
            self.zstep_lbl.setText(f"controller focus step: {um:g} µm ✓")

    def _err(self, msg):
        self.raw_lbl.setText(f"error: {msg}")

    def go_to(self):
        x, y, z = self.frame.to_stage(*(s.value() for s in self.goto))
        self._submit(lambda d: (d.move_xy(x, y), d.move_z(z)))

    def zero(self, axes):
        """Zero in the controller itself (PS / PZ), so the zero survives restarts of
        this program and can never disagree with the raw position."""
        def job(d):
            if "x" in axes:
                d.set_position_xy(0, 0)
            if "z" in axes:
                d.set_position_z(0)
            return d.position()

        def ok(pos):
            self.frame.origin_x = self.frame.origin_y = self.frame.origin_z = 0.0
            self._store_frame()
            self._on_position(pos)
        self._submit(job, ok)

    def record_point(self, which):
        def ok(pos):
            if which == 1:
                self._p1 = pos[:2]
            else:
                self._p2 = pos[:2]
            fmt = lambda p: "—" if p is None else f"({p[0]:.0f}, {p[1]:.0f})"  # noqa: E731
            self.pts_lbl.setText(f"P1: {fmt(self._p1)}   P2: {fmt(self._p2)}")
        self._submit(lambda d: d.position(), ok)

    def compute_angle(self):
        if self._p1 is None or self._p2 is None:
            QMessageBox.information(self, "Rotation", "Record both points first.")
            return
        axis = "x" if self.axis_combo.currentIndex() == 0 else "y"
        try:
            ang = Frame.angle_from_points(self._p1, self._p2, axis)
        except ValueError as exc:
            QMessageBox.warning(self, "Rotation", str(exc))
            return
        self.angle_spin.setValue(ang)

    def set_angle(self, ang):
        self.frame.angle_deg = ang
        self._store_frame()
        self._update_angle_label()
        if self._raw is not None:
            self._on_position(self._raw)

    def _update_angle_label(self):
        self.angle_lbl.setText(f"frame rotation: {self.frame.angle_deg:.3f}°")

    def _z_positions(self):
        b, t, st = self.z_bottom.value(), self.z_top.value(), self.z_step.value()
        if t < b:
            b, t = t, b
        n = int(np.floor((t - b) / st + 1e-9)) + 1
        return [b + i * st for i in range(n)]

    def set_z_here(self, spin):
        """Fill a Z-stack limit with the current stage Z (chip frame). The limits are
        then absolute positions, so 'Relative to current Z' is switched off."""
        def ok(pos):
            self._on_position(pos)
            spin.setValue(self.frame.to_user(*pos)[2])
            self.z_relative.setChecked(False)
        self.mgr.submit("stage", lambda d: d.position(), ok)

    def _update_z_info(self):
        n = len(self._z_positions())
        self.z_info.setText(f"{n} planes, bottom → top")

    def run_zstack(self):
        stage = self.mgr.dev("stage")
        if stage is None or self._raw is None:
            return
        dmd = self.mgr.dev("dmd")
        if dmd is None:
            QMessageBox.warning(self, "Z-stack", "Connect the DMD first: each plane is "
                                "exposed with a white mask, which also triggers the camera.")
            return
        zs = self._z_positions()
        if self.z_relative.isChecked():
            w0 = self.frame.to_user(*self._raw)[2]
            zs = [w0 + z for z in zs]
        self._ctrl_step = None              # the stack sets its own 'C' step
        s = self.s
        s.zstack_bottom_um, s.zstack_top_um = self.z_bottom.value(), self.z_top.value()
        s.zstack_step_um, s.zstack_dwell_s = self.z_step.value(), self.z_dwell.value()
        s.zstack_exposure_ms = self.z_exposure.value()
        s.save()
        self.mgr.worker("stage").pause_polling(True)
        self._zworker = ZStackWorker(stage, dmd, self.frame, zs[0], self.z_step.value(),
                                     len(zs), self.z_dwell.value(), self.z_exposure.value())
        self._zworker.step.connect(lambda i, n, z: self.z_info.setText(
            f"plane {i}/{n}  z = {z:.2f} µm"))
        self._zworker.finished.connect(self._zstack_done)
        self.z_run.setEnabled(False)
        self.z_stop.setEnabled(True)
        start_worker(self, self._zworker)

    def set_dmd_busy(self, busy):
        """An experiment owns the DMD: no Z-stack meanwhile."""
        self._dmd_busy = busy
        self.z_run.setEnabled(not busy and getattr(self, "_zworker", None) is None)

    def _zstack_done(self, ok, msg):
        self.z_run.setEnabled(not getattr(self, "_dmd_busy", False))
        self.z_stop.setEnabled(False)
        self.z_info.setText(msg)
        self._zworker = None
        self.mgr.worker("stage").pause_polling(False)
