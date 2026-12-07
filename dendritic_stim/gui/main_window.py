from __future__ import annotations

from PyQt5.QtCore import QByteArray, QEvent, QObject, Qt, QTimer
from PyQt5.QtWidgets import (QApplication, QBoxLayout, QFrame, QLabel, QMainWindow, QMessageBox,
                             QScrollArea, QSplitter, QTabWidget, QWidget)

from ..devices import DEVICE_NAMES, DeviceManager
from .calibration_panel import CalibrationPanel
from .dmd_panel import DmdPanel
from .experiment_panel import ExperimentPanel
from .hardware_panel import HardwarePanel
from .sequence_panel import SequencePanel
from ..recording import SshRecording
from .stage_panel import StagePanel
from .status_panel import StatusPanel



class MainWindow(QMainWindow):
    def __init__(self, settings, autoconnect=True):
        super().__init__()
        self.s = settings
        self.mgr = DeviceManager(settings)
        self.setWindowTitle("Dendritic Integration Automation")
        self._fit_to_screen()

        self.tabs = QTabWidget()
        self.status_panel = StatusPanel(settings, self.mgr)
        side = QScrollArea()
        side.setWidget(self.status_panel)
        side.setWidgetResizable(True)
        side.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._side = side
        self._fit_column()
        # new LED widgets only count once shown: measure after the event loop runs
        self.status_panel.min_width_changed.connect(
            lambda: QTimer.singleShot(0, self._fit_column))
        self.split = split = QSplitter(Qt.Horizontal)
        split.addWidget(self.tabs)
        split.addWidget(side)
        split.setCollapsible(0, False)
        split.setCollapsible(1, False)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        self.setCentralWidget(split)
        self.dmd_panel = DmdPanel(settings, self.mgr)
        self._stage_pos = None
        self.recording = SshRecording(settings, self.mgr, self._run_context)
        self.exp_panel = ExperimentPanel(settings, self.mgr, self.dmd_panel, self.recording)
        self.seq_panel = SequencePanel(settings, self.mgr, self.dmd_panel)
        self.exp_panel.set_sequences(self.seq_panel)
        self.cal_panel = CalibrationPanel(settings, self.mgr)
        self.cal_panel.calibration_saved.connect(self.dmd_panel.calibration_changed)
        self.stage_panel = StagePanel(settings, self.mgr)
        self.hw_panel = HardwarePanel(settings, self.mgr)
        self.hw_panel.z_scale_changed.connect(self.stage_panel.set_z_scale)
        self.pages = {}
        for panel, title in ((self.exp_panel, "Experiment"), (self.dmd_panel, "ROIs && DMD"),
                             (self.seq_panel, "Sequences"),
                             (self.cal_panel, "DMD calibration"),
                             (self.stage_panel, "Stage && Z-stack"),
                             (self.hw_panel, "Hardware")):
            self._add_tab(panel, title)
        wrap_long_labels(self)

        self.dmd_panel.rois_changed.connect(self.exp_panel.rois_updated)
        self.dmd_panel.rois_changed.connect(self.seq_panel.rois_updated)
        self.exp_panel.run_state_changed.connect(self._running)
        self.exp_panel.dmd_busy = lambda: (
            "A Z-stack is running (it uses the DMD)" if self.stage_panel._zworker else "")
        self.mgr.message.connect(lambda m: self.statusBar().showMessage(m, 8000))
        self.mgr.state_changed.connect(self._device_message)

        # status column
        sp = self.status_panel
        sp.stop_requested.connect(self.emergency_stop)
        self.exp_panel.run_rois.connect(sp.preview.set_rois)
        self.exp_panel.active_rois.connect(sp.preview.set_active)
        self.stage_panel.position_changed.connect(sp.set_position)
        self.stage_panel.position_changed.connect(
            lambda u, v, w: setattr(self, "_stage_pos", [round(u, 2), round(v, 2), round(w, 2)]))
        # pre/post recording time is part of the run-time estimate
        self.mgr.state_changed.connect(
            lambda n: n == "ephys" and self.exp_panel._update_estimate())
        for w in (self.hw_panel.eph_pre, self.hw_panel.eph_post):
            w.valueChanged.connect(lambda *_: self.exp_panel._update_estimate())
        self.exp_panel.status_changed.connect(sp.set_experiment)
        self.cal_panel.calibration_saved.connect(sp.calibration_changed)
        self.cal_panel.dmd_shown.connect(sp.note_dmd)
        self.exp_panel._update_estimate()

        self.exp_panel.rois_updated()
        self.seq_panel.rois_updated()
        self.restore_layout()
        if autoconnect:   # after the window is shown; connecting happens on worker threads
            QTimer.singleShot(0, self._autoconnect)

    def _run_context(self) -> dict:
        """Extra run-level metadata for the recordings file (read on the runner thread:
        only plain values, no widget calls)."""
        cal = self.s.dmd_calibration or {}
        d = self.dmd_panel
        return {
            "stage_position_um": self._stage_pos,
            "calibration": {k: cal.get(k) for k in ("model", "rms", "saved") if k in cal},
            "roi_image": d._image_path or None,
            "roi_files": {f["path"]: {"scale": [f["align"].sx, f["align"].sy],
                                      "offset_px": [f["align"].tx, f["align"].ty],
                                      "aligned": f["aligned"]}
                          for f in list(d.files.values()) if f.get("path")},
        }

    def _add_tab(self, panel, title):
        """Each tab scrolls if the window is smaller than the tab's content, so the
        window always fits the screen (small laptops, 125-150 % display scaling)."""
        sa = QScrollArea()
        sa.setWidget(panel)
        sa.setWidgetResizable(True)
        sa.setFrameShape(QFrame.NoFrame)
        self.pages[panel] = sa
        self.tabs.addTab(sa, title)
        if getattr(panel, "responsive", None) is not None:
            f = _Responsive(panel, sa)
            sa.viewport().installEventFilter(f)
            self._filters = getattr(self, "_filters", []) + [f]

    def show_tab(self, panel):
        self.tabs.setCurrentWidget(self.pages[panel])

    def _fit_to_screen(self):
        """Last session's window and column sizes, or ~90 % of this screen."""
        scr = QApplication.primaryScreen()
        avail = scr.availableGeometry() if scr is not None else None
        if avail is not None:
            w = min(1700, int(avail.width() * 0.92))
            h = min(1000, int(avail.height() * 0.95))
            self.resize(w, h)
            self.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)
        else:
            self.resize(1500, 900)

    def _fit_column(self):
        """The column is never narrower than its content (no clipping on the right)."""
        sp = self.status_panel
        if sp.layout() is not None:
            sp.layout().activate()
        need = sp.minimumSizeHint().width() + self._side.verticalScrollBar().sizeHint().width() + 4
        if need != self._side.minimumWidth():
            self._side.setMinimumWidth(need)
            split = getattr(self, "split", None)
            sizes = split.sizes() if split is not None else [0, need]
            if sizes[1] < need:                 # widen the column, take it from the tabs
                split.setSizes([max(200, sum(sizes) - need), need])

    def showEvent(self, ev):
        super().showEvent(ev)
        QTimer.singleShot(0, self._fit_column)
        if not getattr(self, "_split_done", False):
            self._split_done = True
            if not self.s.window_splitter:          # first run: column ~30 % of the window
                side = self.split.widget(1)
                col = max(side.minimumWidth(), min(int(self.width() * 0.3), 470))
                self.split.setSizes([max(300, self.width() - col), col])

    def restore_layout(self):
        """Called once the window exists (geometry restore needs the splitter built)."""
        try:
            if self.s.window_geometry:
                self.restoreGeometry(QByteArray.fromHex(self.s.window_geometry.encode()))
            if self.s.window_splitter:
                self.split.restoreState(QByteArray.fromHex(self.s.window_splitter.encode()))
        except Exception:
            pass

    def _autoconnect(self):
        for n in DEVICE_NAMES:
            if self.s.autoconnect.get(n):
                self.mgr.connect_device(n)

    def _device_message(self, name):
        state, msg = self.mgr.state[name]
        if state == "error":
            self.statusBar().showMessage(f"{name} connection failed: {msg}", 15000)

    def _running(self, running):
        self.dmd_panel.set_locked(running)
        self.seq_panel.set_locked(running, {c.seq for c in self.exp_panel.model.conds
                                            if c.seq})
        self.cal_panel.set_locked(running)
        self.stage_panel.set_dmd_busy(running)
        self.hw_panel.set_busy(running)
        self.status_panel.set_locked(running)

    def emergency_stop(self):
        if self.exp_panel.runner is not None:
            self.exp_panel.runner.abort()
        self.mgr.emergency_stop()
        self.status_panel.led.arm(False)
        self.status_panel.note_dmd("blank")
        self.statusBar().showMessage("Emergency stop issued", 5000)

    def closeEvent(self, ev):
        if self.dmd_panel.unsaved_drawn:
            r = QMessageBox.question(
                self, "Quit", "Drawn ROIs are not saved. Save them before quitting?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if r == QMessageBox.Cancel:
                ev.ignore()
                return
            if r == QMessageBox.Save:
                self.dmd_panel.save_drawn()
                if self.dmd_panel.unsaved_drawn:     # save dialog cancelled
                    ev.ignore()
                    return
        if self.exp_panel.runner is not None:
            if QMessageBox.question(self, "Quit", "An experiment is running. Abort and quit?") \
                    != QMessageBox.Yes:
                ev.ignore()
                return
            self.exp_panel.runner.abort()
            if getattr(self.exp_panel, "_thread", None) is not None:
                self.exp_panel._thread.wait(5000)
        self.s.window_geometry = bytes(self.saveGeometry().toHex()).decode()
        self.s.window_splitter = bytes(self.split.saveState().toHex()).decode()
        self.s.save()
        self.mgr.close_all()
        ev.accept()


def wrap_long_labels(root, chars: int = 35):
    """Let long one-line labels wrap so they don't set a huge minimum window width."""
    for lbl in root.findChildren(QLabel):
        if len(lbl.text()) > chars or lbl.wordWrap():
            lbl.setWordWrap(True)
            # form layouts size wrapped labels by their unwrapped width unless told
            lbl.setMinimumWidth(min(lbl.minimumSizeHint().width(), 160))
    for w in [root] + root.findChildren(QWidget):     # drop sizes cached before wrapping
        if w.layout() is not None:
            w.layout().invalidate()


class _Responsive(QObject):
    """Side-by-side columns when the tab is wide enough for both, stacked otherwise.
    The tab scrolls vertically when stacked, so nothing is ever cut off."""

    def __init__(self, panel, area):
        super().__init__(panel)
        self.panel, self.area = panel, area

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Resize:
            self.fit(ev.size().width())
        return False

    def fit(self, width):
        r = self.panel.responsive
        if self.panel.layout() is not None:
            self.panel.layout().activate()
        if isinstance(r, QSplitter):
            parts = [r.widget(i) for i in range(r.count())]
            need = sum(p.minimumSizeHint().expandedTo(p.minimumSize()).width()
                       for p in parts) + 30
            want = Qt.Horizontal if width >= need else Qt.Vertical
            if r.orientation() != want:
                r.setOrientation(want)
                total = sum(r.sizes()) or 600
                r.setSizes([total // r.count()] * r.count())     # even split after a flip
        elif isinstance(r, QBoxLayout):
            parts = [r.itemAt(i) for i in range(r.count())]
            need = sum(p.minimumSize().width() for p in parts) + 30
            want = QBoxLayout.LeftToRight if width >= need else QBoxLayout.TopToBottom
            if r.direction() != want:
                r.setDirection(want)
