"""Right-hand status column: emergency stop, device status, experiment progress, stage
position, DMD quick controls, and a pE-800 control laid out like CoolLED's own software
(wavelength badges, vertical sliders, % boxes, round select buttons, master ON/OFF)."""
from __future__ import annotations

import threading
import time

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import (QBrush, QColor, QFont, QImage, QPainter, QPen, QPolygonF,
                         QRadialGradient)
from PyQt5.QtWidgets import (QAbstractButton, QDoubleSpinBox, QFormLayout, QGridLayout,
                             QGroupBox,
                             QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider,
                             QVBoxLayout, QWidget)

from .. import calibration as cal
from ..devices import DEVICE_NAMES
from ..hardware.coolled import ChannelState
from .common import Lamp

SHORT = {"stage": "Stage", "led": "LED", "dmd": "DMD", "cam": "Camera trigger", "ephys": "Ephys"}
LAMP_STATE = {"connected": True, "disconnected": False, "connecting": None, "error": "error"}


# ------------------------------------------------------------------ colours
def small_font(widget, factor=0.9) -> QFont:
    f = QFont(widget.font())
    f.setPointSizeF(f.pointSizeF() * factor)
    return f


def wavelength_color(nm) -> QColor:
    """Approximate display colour of a wavelength (UV -> violet, NIR -> dark red)."""
    if nm is None:
        return QColor("#888")
    w = float(nm)
    if w < 380:
        return QColor("#7d3cb5")
    if w > 700:
        return QColor("#a01818")
    if w < 440:
        r, g, b = -(w - 440) / 60, 0.0, 1.0
    elif w < 490:
        r, g, b = 0.0, (w - 440) / 50, 1.0
    elif w < 510:
        r, g, b = 0.0, 1.0, -(w - 510) / 20
    elif w < 580:
        r, g, b = (w - 510) / 70, 1.0, 0.0
    elif w < 645:
        r, g, b = 1.0, -(w - 645) / 65, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    f = 0.3 + 0.7 * (w - 380) / 40 if w < 420 else (0.3 + 0.7 * (700 - w) / 50 if w > 650 else 1)
    return QColor(*(int(255 * (c * f) ** 0.8) for c in (r, g, b)))


# ------------------------------------------------------------------ small widgets
class RoundToggle(QAbstractButton):
    """CoolLED-style round select button: white when off, blue when selected."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)

    def sizeHint(self):
        d = int(self.fontMetrics().height() * 1.5) + 2
        return QSize(d, d)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        d = min(self.width(), self.height()) - 4
        r = QRectF((self.width() - d) / 2, (self.height() - d) / 2, d, d)
        alpha = 255 if self.isEnabled() else 110
        p.setPen(QPen(QColor(120, 120, 120, alpha), 1.5))
        p.setBrush(QColor(255, 255, 255, alpha))
        p.drawEllipse(r)
        if self.isChecked():
            g = QRadialGradient(r.center().x() - d * 0.15, r.center().y() - d * 0.15, d * 0.5)
            g.setColorAt(0, QColor(110, 180, 255, alpha))
            g.setColorAt(1, QColor(20, 100, 200, alpha))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(g))
            p.drawEllipse(r.adjusted(3, 3, -3, -3))
        p.end()


class PowerButton(QAbstractButton):
    """Round master switch: dark grey 'OFF', green 'ON'."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lit = False
        self.setCursor(Qt.PointingHandCursor)

    def sizeHint(self):
        d = int(self.fontMetrics().height() * 3)
        return QSize(d, d)

    def set_lit(self, on):
        self.lit = on
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        d = min(self.width(), self.height()) - 4
        r = QRectF((self.width() - d) / 2, (self.height() - d) / 2, d, d)
        base = QColor("#27ae60") if self.lit else QColor("#4a4a4a")
        if not self.isEnabled():
            base = QColor("#9a9a9a")
        g = QRadialGradient(r.center().x() - d * 0.2, r.center().y() - d * 0.2, d * 0.7)
        g.setColorAt(0, base.lighter(150))
        g.setColorAt(1, base)
        p.setPen(QPen(QColor("#bbb"), 2))
        p.setBrush(QBrush(g))
        p.drawEllipse(r)
        f = QFont()
        f.setBold(True)
        f.setPointSizeF(max(7.0, d / 5.5))
        p.setFont(f)
        p.setPen(QColor("white"))
        p.drawText(r, Qt.AlignCenter, "ON" if self.lit else "OFF")
        p.end()


class WavelengthBadge(QWidget):
    """Wavelength box: coloured outline; filled with the colour while the line is on."""

    def __init__(self, nm, parent=None):
        super().__init__(parent)
        self.nm, self.on = nm, False
        self.color = wavelength_color(nm)
        self.setFont(small_font(self))
        fm = self.fontMetrics()
        self.setFixedHeight(fm.height() + 7)
        self.setMinimumWidth(fm.horizontalAdvance("888") + 9)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setToolTip(f"{nm} nm" if nm is not None else "wavelength not reported")

    def set_on(self, on):
        if on != self.on:
            self.on = on
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(2, 2, self.width() - 4, self.height() - 4)
        fill = self.color if self.on else QColor("#3b3b4f")
        p.setPen(QPen(self.color, 2.5))
        p.setBrush(fill)
        p.drawRoundedRect(r, 3, 3)
        lum = 0.299 * fill.red() + 0.587 * fill.green() + 0.114 * fill.blue()
        p.setPen(QColor("black") if lum > 150 else QColor("white"))
        f = QFont(self.font())
        f.setBold(True)
        p.setFont(f)
        p.drawText(r, Qt.AlignCenter, str(self.nm) if self.nm is not None else "?")
        p.end()


class MaskPreview(QWidget):
    """Thumbnail of the mask on the DMD mirrors, kept at the DMD's aspect ratio.
    Mirrors on are drawn light, mirrors off dark. During a run the ROI outlines are drawn
    on top, the ones the current condition stimulates highlighted (set_rois)."""

    HIGHLIGHT = QColor("#f1c40f")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._img = None
        self.rois: list = []            # [(name, Nx2 DMD vertices)]
        self.active: set = set()
        self._key = None
        self.dmd_size = (1280, 800)
        self.note = "not connected"
        h = self.fontMetrics().height()
        self.setMinimumSize(h * 4, int(h * 1.5))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def sizeHint(self):
        h = self.fontMetrics().height()
        return QSize(h * 12, h * 2)     # small; the layout stretch grows it

    def set_mask(self, mask, note=""):
        key = (id(mask), note)
        if key == self._key:
            return
        self._key, self.note = key, note
        if mask is None:
            self._img = None
        else:
            self.dmd_size = (mask.shape[1], mask.shape[0])
            # max-pool to ~1/4 so thin ROIs survive the down-scaling
            f = max(1, min(mask.shape) // 200)
            hh, ww = mask.shape[0] // f * f, mask.shape[1] // f * f
            small = mask[:hh, :ww].reshape(hh // f, f, ww // f, f).max(axis=(1, 3))
            a = np.ascontiguousarray(np.where(small > 0, 235, 28).astype(np.uint8))
            self._img = QImage(a.data, a.shape[1], a.shape[0], a.shape[1],
                               QImage.Format_Grayscale8).copy()
        self.update()

    def set_rois(self, rois, active=()):
        """ROI outlines in DMD mirror coordinates ([(name, Nx2 array)], or None to hide
        them) and the names to highlight."""
        self.rois = list(rois or [])
        self.active = set(active or ())
        self.update()

    def set_active(self, names):
        self.active = set(names or ())
        self.update()

    def _draw_rois(self, p, r):
        if not self.rois:
            return
        s = r.width() / self.dmd_size[0]
        p.setRenderHint(QPainter.Antialiasing)
        p.setClipRect(r)
        fill = QColor(self.HIGHLIGHT)
        fill.setAlpha(90)
        labels = []
        for lit in (False, True):                       # highlighted ones on top
            for name, pts in self.rois:
                if (name in self.active) != lit or len(pts) < 2:
                    continue
                poly = QPolygonF([QPointF(r.x() + x * s, r.y() + y * s) for x, y in pts])
                if lit:
                    p.setPen(QPen(self.HIGHLIGHT, 2))
                    p.setBrush(fill)
                    labels.append((name, poly.boundingRect()))
                else:
                    p.setPen(QPen(QColor(120, 170, 220, 170), 1))
                    p.setBrush(Qt.NoBrush)
                p.drawPolygon(poly) if len(pts) > 2 else p.drawPolyline(poly)
        p.setFont(small_font(self, 0.8))
        p.setPen(self.HIGHLIGHT)
        for name, br in labels:
            p.drawText(QPointF(br.right() + 2, br.top() + p.fontMetrics().ascent()), name)
        p.setClipping(False)

    def _frame(self):
        w, h = self.dmd_size
        s = min((self.width() - 2) / w, (self.height() - 2) / h)
        return QRectF((self.width() - w * s) / 2, (self.height() - h * s) / 2, w * s, h * s)

    def paintEvent(self, _):
        p = QPainter(self)
        r = self._frame()
        if self._img is not None:
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(r, self._img)
        else:
            p.fillRect(r, QColor(28, 28, 28))
        self._draw_rois(p, r)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#888"), 1))
        p.drawRect(r.adjusted(-0.5, -0.5, 0.5, 0.5))
        if self.note:
            p.setPen(QColor("#bbb") if self._img is None else QColor("#d35400"))
            p.setFont(small_font(self))
            p.drawText(r.adjusted(4, 2, -4, -2),
                       (Qt.AlignCenter if self._img is None else Qt.AlignLeft | Qt.AlignTop),
                       self.note)
        p.end()


class _Channel:
    """Widgets of one LED line (column in the LED control)."""

    def __init__(self, ch, nm, owner):
        self.ch, self.nm, self.owner = ch, nm, owner
        self.badge = WavelengthBadge(nm)
        self.slider = QSlider(Qt.Vertical)
        self.slider.setRange(0, 1000)              # tenths of a percent
        self.slider.setPageStep(50)
        fm = owner.fontMetrics()
        self.slider.setFixedHeight(int(fm.height() * 3.5))
        self.spin = QDoubleSpinBox()
        self.spin.setRange(0, 100)
        self.spin.setDecimals(1)
        self.spin.setSingleStep(1)
        self.spin.setKeyboardTracking(False)
        self.spin.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.spin.setAlignment(Qt.AlignCenter)
        self.spin.setFont(small_font(self.spin))
        self.spin.setFixedWidth(self.spin.fontMetrics().horizontalAdvance("100.0") + 9)
        self.toggle = RoundToggle()
        self._last_user = 0.0
        self._timer = QTimer(owner, singleShot=True, interval=150)
        self._timer.timeout.connect(self._send)
        self.slider.valueChanged.connect(self._slider_moved)
        self.slider.sliderReleased.connect(self._send)
        self.spin.valueChanged.connect(self._spin_changed)
        self.toggle.clicked.connect(lambda on: self._user(owner.select_requested.emit, ch, on))
        self.widgets = [self.badge, self.slider, self.spin, self.toggle]

    def _user(self, fn, *args):
        self._last_user = time.monotonic()
        fn(*args)

    def _slider_moved(self, v):
        self._last_user = time.monotonic()
        self.spin.blockSignals(True)
        self.spin.setValue(v / 10)
        self.spin.blockSignals(False)
        self._timer.start()               # send at most every 150 ms while dragging

    def _spin_changed(self, v):
        self._last_user = time.monotonic()
        self.slider.blockSignals(True)
        self.slider.setValue(round(v * 10))
        self.slider.blockSignals(False)
        self._send()

    def _send(self):
        self._timer.stop()
        self._last_user = time.monotonic()
        self.owner.intensity_requested.emit(self.ch, self.slider.value() / 10)

    def show_state(self, st):
        self.badge.set_on(st.on)
        busy = (self.slider.isSliderDown() or self.spin.hasFocus() or self._timer.isActive()
                or time.monotonic() - self._last_user < 1.5)
        if not busy:
            for w, v in ((self.slider, round(st.intensity * 10)), (self.spin, st.intensity)):
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
            self.toggle.setChecked(st.selected)


class LedControl(QGroupBox):
    """pE-800 control in the style of the CoolLED software."""
    intensity_requested = pyqtSignal(str, float)
    select_requested = pyqtSignal(str, bool)
    master_requested = pyqtSignal(bool)
    rebuilt = pyqtSignal()
    HINT = "Round buttons select lines; the big button switches them."

    def __init__(self, parent=None):
        super().__init__("pE-800 LED", parent)
        v = QVBoxLayout(self)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(2)
        v.setContentsMargins(6, 6, 6, 6)
        v.addLayout(self.grid)
        h = QHBoxLayout()
        self.master = PowerButton()
        self.master.setFixedSize(self.master.sizeHint())
        self.master.clicked.connect(lambda: self.master_requested.emit(not self.master.lit))
        h.addWidget(self.master)
        self.hint = QLabel(self.HINT)
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#666;")
        h.addWidget(self.hint, 1)
        self.online = QLabel()
        h.addWidget(self.online)
        v.addLayout(h)
        self.channels: dict[str, _Channel] = {}
        self._order = None
        self.armed, self._armed_t = False, 0.0
        self.set_connection("disconnected", False)

    def _rebuild(self, states):
        order = sorted(states, key=lambda st: (st.nm is None, st.nm or 0, st.channel))
        key = [(st.channel, st.nm) for st in order]
        if key == self._order:
            return
        self._order = key
        while self.grid.count():
            it = self.grid.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.channels = {}
        for col, st in enumerate(order):
            c = _Channel(st.channel, st.nm, self)
            self.channels[st.channel] = c
            for row, w in enumerate(c.widgets):
                self.grid.addWidget(w, row, col, Qt.AlignHCenter)
        pct = QLabel("%")
        self.grid.addWidget(pct, 2, len(order))
        self._apply_enabled()
        self.rebuilt.emit()

    def set_states(self, states):
        self._rebuild(states)
        for st in states:
            self.channels[st.channel].show_state(st)
        # The button shows the master switch, not just "something is lit": deselecting
        # the last line leaves it ON, so the next line selected lights up at once.
        if any(st.on for st in states):
            self.armed = True                   # lit (also if switched on elsewhere)
        elif (any(st.selected for st in states)
              and time.monotonic() - self._armed_t > 1.5):
            self.armed = False                  # selected but dark: switched off elsewhere
        self.master.set_lit(self.armed)

    def arm(self, on):
        """Master switch set by the user (or cleared by a stop / experiment)."""
        self.armed, self._armed_t = on, time.monotonic()
        self.master.set_lit(on)

    def set_connection(self, state, simulated, locked=False):
        self._state, self._locked = state, locked
        if state == "connected":
            text, col = ("Simulated", "#e67e22") if simulated else ("Online", "#27ae60")
        elif state == "connecting":
            text, col = "Connecting…", "#999"
        else:
            text, col = "Offline", "#999"
        if locked and state == "connected":
            text, col = "Experiment", "#2980b9"
        self.online.setText(f"<b style='color:{col}'>● {text}</b>")
        self._apply_enabled()

    def _apply_enabled(self):
        on = getattr(self, "_state", "") == "connected" and not getattr(self, "_locked", False)
        for c in self.channels.values():
            for w in (c.slider, c.spin, c.toggle):
                w.setEnabled(on)
        self.master.setEnabled(on)


# ------------------------------------------------------------------ the column
class StatusPanel(QWidget):
    stop_requested = pyqtSignal()
    min_width_changed = pyqtSignal()

    def __init__(self, settings, manager, parent=None):
        super().__init__(parent)
        self.s = settings
        self.mgr = manager
        self.locked = False
        self._dmd_text = "—"
        self._build()
        self.mgr.worker("led").set_poll(lambda d: d.status(), self.set_led_states, 0.5,
                                        self._led_poll_error)
        self.mgr.state_changed.connect(self.device_changed)
        for n in DEVICE_NAMES:
            self.device_changed(n)
        self.calibration_changed()

    def _build(self):
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(3)

        stop = QPushButton("EMERGENCY STOP")
        stop.setToolTip("LED off · DMD blank · stage stop")
        stop.setStyleSheet("QPushButton{background:#c0392b;color:white;font-weight:bold;"
                           "padding:8px;border-radius:4px;} QPushButton:pressed{"
                           "background:#922b21;}")
        stop.setMinimumHeight(int(self.fontMetrics().height() * 2.1))
        stop.clicked.connect(self.stop_requested.emit)
        v.addWidget(stop)

        g = QGroupBox("Devices")
        gv = QVBoxLayout(g)
        grid = QGridLayout()
        self.dev_rows = {}
        for i, n in enumerate(DEVICE_NAMES):
            lamp, name = Lamp(False), QLabel(SHORT[n])
            r, c = divmod(i, 2)
            grid.addWidget(lamp, r, 2 * c)
            grid.addWidget(name, r, 2 * c + 1)
            self.dev_rows[n] = (lamp, name)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        gv.addLayout(grid)
        self.dev_msg = QLabel()
        self.dev_msg.setWordWrap(True)
        self.dev_msg.setStyleSheet("color:#c0392b;")
        self.dev_msg.hide()
        gv.addWidget(self.dev_msg)
        v.addWidget(g)

        g = QGroupBox("Now")
        form = QFormLayout(g)
        form.setContentsMargins(8, 4, 8, 4)
        self.exp_lbl = QLabel("<b>Idle</b>")
        self.exp_lbl.setWordWrap(True)
        form.addRow("Run", self.exp_lbl)
        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 0)
        self.pos = {}
        for ax in "XYZ":
            lbl = QLabel("—")
            lbl.setStyleSheet("font-family: monospace; font-weight: bold;")
            h.addWidget(QLabel(f"<b>{ax}</b>"))
            h.addWidget(lbl, 1)
            self.pos[ax] = lbl
        stage_lbl = QLabel("Stage")
        stage_lbl.setToolTip("Stage position in the chip frame, µm")
        form.addRow(stage_lbl, h)
        v.addWidget(g)

        g = QGroupBox("DMD")
        gv = QVBoxLayout(g)
        gv.setContentsMargins(8, 4, 8, 4)
        row = QHBoxLayout()
        self.dmd_lbl = QLabel()
        self.cal_lbl = QLabel()
        row.addWidget(self.dmd_lbl, 1)
        row.addWidget(self.cal_lbl)
        gv.addLayout(row)
        h = QHBoxLayout()
        self.white_btn = QPushButton("White mask")
        self.white_btn.setToolTip("All mirrors on, held until 'Blank'")
        self.white_btn.clicked.connect(self.dmd_white)
        self.blank_btn = QPushButton("Blank")
        self.blank_btn.setToolTip("No mask: all mirrors off")
        self.blank_btn.clicked.connect(self.dmd_blank)
        h.addWidget(self.white_btn)
        h.addWidget(self.blank_btn)
        gv.addLayout(h)
        self.preview = MaskPreview()
        self.preview.setToolTip("What the DMD mirrors are showing now (whole DMD)")
        gv.addWidget(self.preview, 1)
        v.addWidget(g, 1)                  # the preview takes the spare height
        self._last_mask_t = 0.0
        self._last_mask = None
        self.preview_timer = QTimer(self, interval=100, timeout=self._poll_preview)
        self.preview_timer.start()

        self.led = LedControl()
        self.led.intensity_requested.connect(self.led_intensity)
        self.led.select_requested.connect(self.led_select)
        self.led.master_requested.connect(self.led_master)
        v.addWidget(self.led)
        self._led_states = {}
        self.led.rebuilt.connect(self.min_width_changed.emit)
        # lay out the lines known from last time, so the column has its final width
        # before the LED connects (shown disabled until then)
        if self.s.led_wavelengths:
            self.led.set_states([ChannelState(ch, str(nm))
                                 for ch, nm in sorted(self.s.led_wavelengths.items())])

    # ---------------------------------------------------------------- updates
    def device_changed(self, name):
        state, msg = self.mgr.state[name]
        lamp, lbl = self.dev_rows[name]
        lamp.set(LAMP_STATE[state])
        sim = state == "connected" and self.mgr.worker(name).simulated
        lbl.setText(SHORT[name] + (" (sim)" if sim else ""))
        lbl.setStyleSheet("color:#e67e22;font-weight:bold;" if sim else "")
        detail = {"connected": "simulated" if sim else (msg or "connected"),
                  "connecting": "connecting…", "disconnected": "not connected",
                  "error": f"failed: {msg}"}[state]
        for w_ in (lamp, lbl):
            w_.setToolTip(f"{SHORT[name]}: {detail}")
        errs = [f"{SHORT[n]}: {self.mgr.state[n][1]}" for n in DEVICE_NAMES
                if self.mgr.state[n][0] == "error"]
        self.dev_msg.setText("<br>".join(errs))
        self.dev_msg.setVisible(bool(errs))
        if name == "stage" and state != "connected":
            for lbl_ in self.pos.values():
                lbl_.setText("—")
        if name == "led":
            self.led.set_connection(state, sim, self.locked)
        if name == "dmd":
            if state != "connected":
                self._dmd_text = "—"
            self._update_dmd()

    def set_position(self, u, v, w):
        self.pos["X"].setText(f"{u:.1f}")
        self.pos["Y"].setText(f"{v:.1f}")
        self.pos["Z"].setText(f"{w:.2f}")

    def set_experiment(self, html):
        self.exp_lbl.setText(html)

    def _led_poll_error(self, msg):
        self.led.hint.setText(f"status error: {msg}")

    def set_led_states(self, states):
        self._led_states = {st.channel: st for st in states}
        wl = {st.channel: st.wavelength for st in states}
        if wl != self.s.led_wavelengths and not any(v == "?" for v in wl.values()):
            self.s.led_wavelengths = wl          # remembered for the next start
            self.s.save()
        self.led.set_states(states)

    def calibration_changed(self):
        if cal.matrix_from_settings(self.s) is None:
            self.cal_lbl.setText("<span style='color:#d35400'>not calibrated</span>")
            self.cal_lbl.setToolTip("No camera → DMD calibration saved: camera pixels are "
                                    "used directly as mirrors")
        else:
            c = self.s.dmd_calibration
            self.cal_lbl.setText(f"calibrated ({c.get('rms', 0):.2f} RMS)")
            self.cal_lbl.setToolTip(cal.summary_text(c))

    def set_locked(self, locked):
        self.locked = locked
        if locked:
            self.led.arm(False)          # the experiment switches the LEDs itself
        if locked:
            self._dmd_text = "controlled by the experiment"
        elif self._dmd_text == "controlled by the experiment":
            self._dmd_text = "blank"
        self.mgr.worker("led").pause_polling(locked)   # the runner owns the serial line
        state, _ = self.mgr.state["led"]
        self.led.set_connection(state, self.mgr.worker("led").simulated, locked)
        self._update_dmd()

    def _update_dmd(self):
        on = self.mgr.is_connected("dmd")
        d = self.mgr.dev("dmd")
        size = f" {d.width}×{d.height}" if d is not None else ""
        self.dmd_lbl.setText(f"Showing: <b>{self._dmd_text}</b>" if on else
                             "<span style='color:#777'>not connected</span>")
        self.dmd_lbl.setToolTip(f"Mosaic{size}" if on else "")
        for b in (self.white_btn, self.blank_btn):
            b.setEnabled(on and not self.locked)

    def _poll_preview(self):
        """Mirror state from the driver's own bookkeeping (no hardware I/O)."""
        d = self.mgr.dev("dmd") if self.mgr.is_connected("dmd") else None
        if d is None:
            self.preview.set_mask(None, "not connected")
            return
        m = d.displayed()
        now = time.monotonic()
        if m is not None:
            self._last_mask, self._last_mask_t = m, now
            self.preview.set_mask(m)
        elif self._last_mask is not None and now - self._last_mask_t < 0.3:
            pass                       # keep short pulses visible for a moment
        else:
            self._last_mask = None
            self.preview.set_mask(None, "blank")

    # ---------------------------------------------------------------- DMD actions
    def dmd_white(self):
        d = self.mgr.dev("dmd")
        if d is None:
            return
        mask = np.ones((d.height, d.width), np.uint8)

        def ok(_):
            self._dmd_text = "white mask (all mirrors on)"
            self._update_dmd()
        self.mgr.submit("dmd", lambda dev: dev.show_mask(mask), ok)

    def dmd_blank(self):
        dev = self.mgr.dev("dmd")
        if dev is not None:      # bypass the queue, like Abort elsewhere
            threading.Thread(target=dev.abort, daemon=True).start()
            self._dmd_text = "blank"
            self._update_dmd()

    def note_dmd(self, text):
        """Other tabs report what they put on the DMD."""
        self._dmd_text = text
        self._update_dmd()

    # ---------------------------------------------------------------- LED actions
    def _led(self, fn):
        self.mgr.submit("led", fn, lambda _: self.mgr.worker("led").poll_now())

    def led_intensity(self, ch, value):
        self._led(lambda d: d.set_intensity(ch, value))

    def led_select(self, ch, on):
        # One atomic command (CSX set): a line that is deselected is also switched off,
        # and a line selected while the light is on joins the lit group, as in the
        # vendor software. Turning off before deselecting matters: a pE-800 keeps a lit
        # line selected, which made the round button re-check itself.
        lit = self.led.master.lit
        st = self._led_states.get(ch)
        pct = st.intensity if st is not None else None

        def done(res):
            self.mgr.worker("led").poll_now()
            if res is not None and res.selected != on:
                nm = res.wavelength if res.wavelength != "?" else ch
                self.led.hint.setText(f"<span style='color:#c0392b'>pE-800 kept {nm} nm "
                                      f"{'selected' if res.selected else 'deselected'}"
                                      f"</span>")
            else:
                self.led.hint.setText(self.led.HINT)
        self.mgr.submit("led", lambda d: d.set_channel(ch, on, on and lit, pct), done)

    def led_master(self, on):
        self.led.arm(on)
        if on and not any(st.selected for st in self._led_states.values()):
            self.led.hint.setText("ON: lines light up as you select them.")
            return
        self.led.hint.setText(self.led.HINT)
        self._led((lambda d: d.selected_on(True)) if on else (lambda d: d.all_off()))
