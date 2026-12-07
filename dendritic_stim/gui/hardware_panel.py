from __future__ import annotations

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout,
                             QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                             QVBoxLayout, QWidget)

from ..devices import DEVICE_NAMES, LABELS
from ..hardware.daq import list_do_lines
from .common import Lamp, dspin, ispin

# settings that still matter when simulating (not greyed out)
SIM_RELEVANT = {"µm / unit XY", "µm / step Z", "Pulse"}
LAMP_STATE = {"connected": True, "disconnected": False, "connecting": None, "error": "error"}


def _com_ports() -> list[str]:
    try:
        from serial.tools import list_ports
        return [p.device for p in list_ports.comports()]
    except Exception:
        return []


def _combo(current: str, options: list[str]) -> QComboBox:
    c = QComboBox()
    c.setEditable(True)
    c.addItems(sorted(set(options) | {current}))
    c.setCurrentText(current)
    return c


class HardwarePanel(QWidget):
    """One row per device: simulate checkbox, its own settings, connect/disconnect."""
    z_scale_changed = pyqtSignal(float)

    def __init__(self, settings, manager, parent=None):
        super().__init__(parent)
        self.s = settings
        self.mgr = manager
        self.rows = {}
        self._build()
        self.mgr.state_changed.connect(self._state_changed)
        for n in DEVICE_NAMES:
            self._state_changed(n)

    def _build(self):
        s = self.s
        root = QVBoxLayout(self)
        ports = _com_ports()

        # per-device settings widgets
        self.stage_port = _combo(s.stage_port, ports)
        self.um_xy = dspin(s.stage_um_per_unit_xy, 1e-4, 1e4, 4, 0.1)
        self.um_z = dspin(s.stage_um_per_unit_z, 1e-6, 1e4, 6, 0.001)
        self.um_z.valueChanged.connect(self.z_scale_changed.emit)
        self.um_z.setToolTip("µm moved per controller Z step - use Calibrate Z on the Stage tab")
        self.led_port = _combo(s.led_port, ports)
        self.dll = QLineEdit(s.atcore_dll)
        dll_btn = QPushButton("…")
        dll_btn.setFixedWidth(30)
        dll_btn.clicked.connect(self._browse_dll)
        self.dmd_idx = ispin(s.dmd_index, -1, 16)
        self.dmd_idx.setSpecialValueText("auto (find the Mosaic)")
        self.cam_line = _combo(s.camera_trigger_line, list_do_lines())
        self.cam_pulse = dspin(s.camera_trigger_pulse_ms, 0.1, 1000, 1, 1, "ms")

        fields = {
            "stage": [("COM port", self.stage_port), ("µm / unit XY", self.um_xy),
                      ("µm / step Z", self.um_z)],
            "led": [("COM port", self.led_port)],
            "dmd": [("atcore.dll", _hbox(self.dll, dll_btn)), ("Device index", self.dmd_idx)],
            "cam": [("DO line", self.cam_line), ("Pulse", self.cam_pulse)],
        }

        for name in DEVICE_NAMES:
            g = QGroupBox(LABELS[name])
            grid = QGridLayout(g)
            sim = QCheckBox("Simulate")
            sim.setChecked(bool(s.sim.get(name, True)))
            sim.setToolTip("Use the built-in simulator instead of the real device")
            form = QFormLayout()
            for label, w in fields[name]:
                form.addRow(label, w)
            con, dis = QPushButton("Connect"), QPushButton("Disconnect")
            con.clicked.connect(lambda _=False, n=name: self._connect(n))
            dis.clicked.connect(lambda _=False, n=name: self.mgr.disconnect_device(n))
            lamp, msg = Lamp(False), QLabel("disconnected")
            msg.setWordWrap(True)
            grid.addWidget(sim, 0, 0)
            grid.addLayout(form, 0, 1, 2, 1)
            grid.addWidget(con, 0, 2)
            grid.addWidget(dis, 1, 2)
            grid.addWidget(lamp, 0, 3)
            grid.addWidget(msg, 2, 0, 1, 4)           # own row: keeps the tab narrow
            grid.setColumnStretch(1, 1)
            sim.toggled.connect(lambda on, n=name: self._sim_toggled(n, on))
            self.rows[name] = dict(sim=sim, con=con, dis=dis, lamp=lamp, msg=msg,
                                   fields=[w for lbl, w in fields[name]
                                           if lbl not in SIM_RELEVANT])
            root.addWidget(g)

        h = QHBoxLayout()
        b1, b2 = QPushButton("Connect all"), QPushButton("Disconnect all")
        b1.clicked.connect(lambda: [self._connect(n) for n in DEVICE_NAMES])
        b2.clicked.connect(lambda: [self.mgr.disconnect_device(n) for n in DEVICE_NAMES])
        refresh = QPushButton("Refresh COM port list")
        refresh.clicked.connect(self._refresh_ports)
        h.addWidget(b1)
        h.addWidget(b2)
        h.addWidget(refresh)
        h.addStretch()
        root.addLayout(h)
        root.addWidget(QLabel("Each device connects on its own; tick Simulate for any device that "
                              "is off or absent. Connected devices reconnect at startup."))
        root.addStretch()

    def _browse_dll(self):
        p, _ = QFileDialog.getOpenFileName(self, "atcore.dll", "", "DLL (*.dll);;All (*)")
        if p:
            self.dll.setText(p)

    def _refresh_ports(self):
        ports = _com_ports()
        for c in (self.stage_port, self.led_port):
            cur = c.currentText()
            c.clear()
            c.addItems(sorted(set(ports) | {cur}))
            c.setCurrentText(cur)

    def _sim_toggled(self, name, on):
        self.s.sim[name] = on
        self.s.save()
        self._state_changed(name)

    def _apply(self, name):
        s = self.s
        if name == "stage":
            s.stage_port = self.stage_port.currentText()
            s.stage_um_per_unit_xy, s.stage_um_per_unit_z = self.um_xy.value(), self.um_z.value()
        elif name == "led":
            s.led_port = self.led_port.currentText()
        elif name == "dmd":
            s.atcore_dll, s.dmd_index = self.dll.text(), self.dmd_idx.value()
        elif name == "cam":
            s.camera_trigger_line = self.cam_line.currentText()
        s.camera_trigger_pulse_ms = self.cam_pulse.value()
        s.save()

    def _connect(self, name):
        self._apply(name)
        self.mgr.connect_device(name)

    def _state_changed(self, name):
        if name not in self.rows:
            return
        r = self.rows[name]
        state, msg = self.mgr.state[name]
        r["lamp"].set(LAMP_STATE[state])
        text = {"connected": f"connected ({msg})", "connecting": "connecting…",
                "disconnected": "disconnected" + (f": {msg}" if msg else ""),
                "error": f"failed: {msg}"}[state]
        r["msg"].setText(text)
        busy = self.mgr.busy
        connected_or_busy = state in ("connected", "connecting")
        r["con"].setEnabled(not busy and state != "connecting")
        r["con"].setText("Reconnect" if state == "connected" else "Connect")
        r["dis"].setEnabled(not busy and state == "connected")
        r["sim"].setEnabled(not connected_or_busy and not busy)
        for w in r["fields"]:
            # settings that only matter for real hardware are greyed out in simulation
            w.setEnabled(not busy and not r["sim"].isChecked())

    def set_busy(self, busy):
        self.mgr.busy = busy
        for n in DEVICE_NAMES:
            self._state_changed(n)


def _hbox(*widgets):
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        h.addWidget(x)
    return w
