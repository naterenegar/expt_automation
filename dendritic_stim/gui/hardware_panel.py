from __future__ import annotations

from datetime import datetime

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout,
                             QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                             QPushButton, QVBoxLayout, QWidget)

from ..devices import DEVICE_NAMES, LABELS
from ..hardware.daq import line_label, line_of, list_do_lines
from ..recording import FILENAME_FIELDS, check_template
from .common import Lamp, dspin, ispin

# settings that still matter when simulating (not greyed out)
SIM_RELEVANT = {"µm / unit XY", "µm / step Z", "Pulse", "File name", "", "Record before",
                "Record after", "Test"}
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
        self.um_z.setToolTip("µm moved per controller Z step (default 0.02: 50 steps per µm)")
        self.led_port = _combo(s.led_port, ports)
        self.dll = QLineEdit(s.atcore_dll)
        dll_btn = QPushButton("…")
        dll_btn.setFixedWidth(30)
        dll_btn.clicked.connect(self._browse_dll)
        self.dmd_idx = ispin(s.dmd_index, -1, 16)
        self.dmd_idx.setSpecialValueText("auto (find the Mosaic)")
        wiring = s.bnc_user_wiring
        lines = sorted(set(list_do_lines()) | set(wiring.values()) | {s.camera_trigger_line})
        self.cam_line = QComboBox()
        self.cam_line.setEditable(True)
        self.cam_line.addItems([line_label(l, wiring) for l in lines])
        self.cam_line.setCurrentText(line_label(s.camera_trigger_line, wiring))
        self.cam_line.setToolTip(
            "Digital output for the camera TTL.\nBNC-2090A: the USER1 / USER2 BNCs go to the "
            "USER1 / USER2 spring terminals,\nwhich must be wired to the line's terminal: " +
            ", ".join(f"{line_label(l, {}).split()[-1].strip('()')} → {u}"
                      for u, l in wiring.items()) +
            " (labels from bnc_user_wiring in the settings file).")
        self.cam_pulse = dspin(s.camera_trigger_pulse_ms, 0.1, 1000, 1, 1, "ms")

        # ephys rig over ssh
        self.eph_host = QLineEdit(s.ephys_host)
        self.eph_host.setPlaceholderText("host alias from ~/.ssh/config, or user@host")
        self.eph_cmd = QLineEdit(s.ephys_command)
        self.eph_cmd.setToolTip("Run on the ephys PC for each condition. {filename} is "
                                "replaced by the recording file name (shell-quoted).\n"
                                "The script must record until it gets Ctrl+C (SIGINT), "
                                "then save and exit.")
        self.eph_name = QLineEdit(s.ephys_filename)
        self.eph_name.setToolTip("Fields: " + " ".join("{" + f + "}" for f in FILENAME_FIELDS)
                                 + "\nPython format specs work, e.g. {index:03d}. "
                                 "Use / for directories, e.g. {date}/c{index:03d}_roi-{roi} "
                                 "(relative to the script's working directory, or start "
                                 "with / or ~/).\nIn each part, characters other than "
                                 "letters, digits, . _ , - become -.\n"
                                 "{roi} is the condition's ROI set, written without D and with n for commas: D3-5,D7-9 -> 3-5n7-9")
        self.eph_preview = QLabel()
        self.eph_preview.setWordWrap(True)
        self.eph_name.textChanged.connect(self._preview_name)
        self._preview_name()
        self.eph_ready = QLineEdit(s.ephys_ready_pattern)
        self.eph_ready.setPlaceholderText("optional regex, e.g. Recording started")
        self.eph_ready.setToolTip("If set, stimulation waits until the script prints a line "
                                  "matching this (regular expression). Otherwise the script "
                                  "only has to be running for 0.5 s.")
        self.eph_pre = dspin(s.ephys_pre_s, 0, 600, 1, 0.5, "s")
        self.eph_pre.setToolTip("Recording time before the LED is switched on / first pulse")
        self.eph_post = dspin(s.ephys_post_s, 0, 600, 1, 0.5, "s")
        self.eph_post.setToolTip("Recording time after the last pulse, before stopping")
        self.eph_sig = QComboBox()
        self.eph_sig.addItems(["INT", "TERM", "HUP"])
        self.eph_sig.setCurrentText(s.ephys_stop_signal)
        self.eph_sig.setToolTip("Signal sent to stop the script (INT = Ctrl+C). TERM and "
                                "then KILL follow if it hasn't exited after the timeout.")
        self.eph_stop_to = dspin(s.ephys_stop_timeout_s, 1, 600, 0, 5, "s")
        self.eph_meta = QLineEdit(s.ephys_remote_meta_dir)
        self.eph_meta.setPlaceholderText("optional, e.g. ~/recordings (local copy always kept)")
        self.eph_test = QPushButton("Test recording (3 s)")
        self.eph_test.setToolTip("Start a recording named test_<time>, stop it after 3 s and "
                                 "show the script's output")
        self.eph_test.clicked.connect(self._test_ephys)
        # these apply live (read at each recording), so save as they are edited
        for w in (self.eph_cmd, self.eph_name, self.eph_ready, self.eph_meta):
            w.editingFinished.connect(self.apply_ephys)
        for w in (self.eph_pre, self.eph_post, self.eph_stop_to):
            w.valueChanged.connect(self.apply_ephys)
        self.eph_sig.currentTextChanged.connect(self.apply_ephys)

        fields = {
            "stage": [("COM port", self.stage_port), ("µm / unit XY", self.um_xy),
                      ("µm / step Z", self.um_z)],
            "led": [("COM port", self.led_port)],
            "dmd": [("atcore.dll", _hbox(self.dll, dll_btn)), ("Device index", self.dmd_idx)],
            "cam": [("DO line", self.cam_line), ("Pulse", self.cam_pulse)],
            "ephys": [("SSH host", self.eph_host), ("Command", self.eph_cmd),
                      ("File name", self.eph_name), ("", self.eph_preview),
                      ("Ready text", self.eph_ready),
                      ("Record before", self.eph_pre), ("Record after", self.eph_post),
                      ("Stop with", _hbox(self.eph_sig, QLabel("timeout"), self.eph_stop_to)),
                      ("Metadata dir", self.eph_meta), ("Test", self.eph_test)],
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
            s.camera_trigger_line = line_of(self.cam_line.currentText())
        elif name == "ephys":
            self._apply_ephys()
        s.camera_trigger_pulse_ms = self.cam_pulse.value()
        s.save()

    def _apply_ephys(self):
        s = self.s
        s.ephys_host, s.ephys_command = self.eph_host.text().strip(), self.eph_cmd.text()
        s.ephys_filename, s.ephys_ready_pattern = self.eph_name.text(), self.eph_ready.text()
        s.ephys_pre_s, s.ephys_post_s = self.eph_pre.value(), self.eph_post.value()
        s.ephys_stop_signal = self.eph_sig.currentText()
        s.ephys_stop_timeout_s = self.eph_stop_to.value()
        s.ephys_remote_meta_dir = self.eph_meta.text().strip()

    def apply_ephys(self):
        """Save the ephys fields (also used right before a run: they apply live)."""
        self._apply_ephys()
        self.s.save()

    def _preview_name(self):
        try:
            ex = check_template(self.eph_name.text())
            self.eph_preview.setStyleSheet("color: gray")
            self.eph_preview.setText(f"e.g. {ex}")
        except ValueError as exc:
            self.eph_preview.setStyleSheet("color: #c0392b")
            self.eph_preview.setText(str(exc))

    def _test_ephys(self):
        self.apply_ephys()
        name = f"test_{datetime.now():%Y%m%d_%H%M%S}"
        self.eph_test.setEnabled(False)
        self.rows["ephys"]["msg"].setText(f"Test recording {name}…")

        def job(rig):
            import time as _t
            rec = rig.start(name)
            _t.sleep(3)
            code = rig.stop(rec)
            return name, code, rec.output_tail(12)

        def ok(res):
            self.eph_test.setEnabled(True)
            name, code, out = res
            QMessageBox.information(self, "Test recording",
                                    f"{name}: script exited with code {code}.\n\n"
                                    f"Output:\n{out or '(none)'}")
            self._state_changed("ephys")

        def err(msg):
            self.eph_test.setEnabled(True)
            QMessageBox.warning(self, "Test recording", msg)
            self._state_changed("ephys")

        if not self.mgr.submit("ephys", job, ok, err):
            self.eph_test.setEnabled(True)
            QMessageBox.information(self, "Test recording", "Connect the ephys rig first.")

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
        if name == "ephys":
            self.eph_test.setEnabled(not busy and state == "connected")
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
