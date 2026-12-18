from __future__ import annotations

from PyQt5.QtCore import QByteArray, QEvent, QObject, Qt, QTimer
from PyQt5.QtWidgets import (QAction, QActionGroup, QApplication, QBoxLayout, QFrame, QLabel,
                             QMainWindow, QMessageBox, QScrollArea, QSplitter, QTabWidget,
                             QWidget)

from .. import experiments
from ..devices import DEVICE_NAMES, DeviceManager
from ..recording import Naming, SshRecording
from .calibration_panel import CalibrationPanel
from .dmd_panel import DmdPanel
from .hardware_panel import HardwarePanel
from .stage_panel import StagePanel
from .status_panel import StatusPanel

APP_TITLE = "Experiment Automation"


class MainWindow(QMainWindow):
    def __init__(self, settings, autoconnect=True):
        super().__init__()
        self.s = settings
        self.mgr = DeviceManager(settings)
        self.setWindowTitle(APP_TITLE)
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
        self.cal_panel = CalibrationPanel(settings, self.mgr)
        self.cal_panel.calibration_saved.connect(self.dmd_panel.calibration_changed)
        self.stage_panel = StagePanel(settings, self.mgr)
        self.hw_panel = HardwarePanel(settings, self.mgr)
        self.hw_panel.z_scale_changed.connect(self.stage_panel.set_z_scale)
        self.pages = {}
        # the core's tabs; the experiment module's tabs go in front of them
        for panel, title in ((self.dmd_panel, "ROIs && DMD"),
                             (self.cal_panel, "DMD calibration"),
                             (self.stage_panel, "Stage && Z-stack"),
                             (self.hw_panel, "Hardware")):
            self._add_tab(panel, title)
        wrap_long_labels(self)

        self.mgr.message.connect(lambda m: self.statusBar().showMessage(m, 8000))
        self.mgr.state_changed.connect(self._device_message)

        # status column
        sp = self.status_panel
        sp.stop_requested.connect(self.emergency_stop)
        self.stage_panel.position_changed.connect(sp.set_position)
        self.stage_panel.position_changed.connect(
            lambda u, v, w: setattr(self, "_stage_pos", [round(u, 2), round(v, 2), round(w, 2)]))
        self.cal_panel.calibration_saved.connect(sp.calibration_changed)
        self.cal_panel.dmd_shown.connect(sp.note_dmd)

        # experiment module
        self.rig = experiments.Rig(
            settings, self.mgr, self.recording, self.dmd_panel, sp, self.hw_panel,
            dmd_busy=lambda: ("A Z-stack is running (it uses the DMD)"
                              if self.stage_panel._zworker else ""))
        self.modules = experiments.available()
        self.module = None
        self._module_tabs = []
        self._build_menu()
        self.load_module(self._pick_module(settings.experiment), save=False)

        self.restore_layout()
        if autoconnect:   # after the window is shown; connecting happens on worker threads
            QTimer.singleShot(0, self._autoconnect)

    def _run_context(self) -> dict:
        """Extra run-level metadata for the recordings file (read on the runner thread:
        only plain values, no widget calls)."""
        cal = self.s.dmd_calibration or {}
        d = self.dmd_panel
        return {
            "experiment": self.s.experiment,
            "stage_position_um": self._stage_pos,
            "calibration": {k: cal.get(k) for k in ("model", "rms", "saved") if k in cal},
            "roi_image": d._image_path or None,
            "roi_files": {f["path"]: {"scale": [f["align"].sx, f["align"].sy],
                                      "offset_px": [f["align"].tx, f["align"].ty],
                                      "aligned": f["aligned"]}
                          for f in list(d.files.values()) if f.get("path")},
        }

    def _add_tab(self, panel, title, index=-1):
        """Each tab scrolls if the window is smaller than the tab's content, so the
        window always fits the screen (small laptops, 125-150 % display scaling)."""
        sa = QScrollArea()
        sa.setWidget(panel)
        sa.setWidgetResizable(True)
        sa.setFrameShape(QFrame.NoFrame)
        self.pages[panel] = sa
        self.tabs.insertTab(index, sa, title)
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

    # ------------------------------------------------------------ experiment modules
    def _pick_module(self, name):
        if name in self.modules:
            return name
        if experiments.DEFAULT in self.modules:
            return experiments.DEFAULT
        return next(iter(self.modules), None)

    def _build_menu(self):
        menu = self.menuBar().addMenu("&Experiment")
        self._module_actions = {}
        group = QActionGroup(self)
        group.setExclusive(True)
        for name, cls in self.modules.items():
            act = QAction(cls.title or name, self, checkable=True)
            if cls.description:
                act.setStatusTip(cls.description)
                act.setToolTip(cls.description)
            act.triggered.connect(lambda _=False, n=name: self.switch_module(n))
            group.addAction(act)
            menu.addAction(act)
            self._module_actions[name] = act
        menu.setToolTipsVisible(True)

    def switch_module(self, name):
        """Unload the current experiment module and load another (refused while it runs
        or if it doesn't want to close). Returns True if `name` is loaded afterwards."""
        if self.module is not None and self.module.name == name:
            return True
        if self.module is not None:
            if self.module.is_running():
                QMessageBox.information(self, "Experiment",
                                        "Stop the running experiment before switching.")
                self._check_action()
                return False
            if not self.module.can_close(self):
                self._check_action()
                return False
        self.load_module(name)
        return True

    def unload_module(self):
        m = self.module
        if m is None:
            return
        current = self.tabs.currentWidget()
        for panel in self._module_tabs:
            sa = self.pages.pop(panel)
            self.tabs.removeTab(self.tabs.indexOf(sa))
            sa.deleteLater()
        self._module_tabs = []
        m.close()
        m.deleteLater()
        self.module = None
        self._running(False)
        self.status_panel.set_experiment("<b>Idle</b>")
        self.status_panel.preview.set_rois(None)
        if current is not None and self.tabs.indexOf(current) < 0:
            self.tabs.setCurrentIndex(0)

    def load_module(self, name, save=True):
        self.unload_module()
        cls = self.modules.get(name)
        if cls is None:
            self.recording.naming = Naming()
            self.hw_panel.set_naming(None)
            self._check_action()
            return
        m = cls(self.rig)
        self.module = m
        for i, (panel, title) in enumerate(m.tabs()):
            self._add_tab(panel, title, index=i)
            wrap_long_labels(panel)
            self._module_tabs.append(panel)
        m.running.connect(self._running)
        m.status_changed.connect(self.status_panel.set_experiment)
        m.preview_rois.connect(self.status_panel.preview.set_rois)
        m.preview_active.connect(self.status_panel.preview.set_active)
        self.recording.naming = m.naming or Naming()
        self.hw_panel.set_naming(m.naming)
        self.tabs.setCurrentIndex(0)
        self.setWindowTitle(f"{APP_TITLE} — {m.title or m.name}")
        self._check_action()
        if save and self.s.experiment != m.name:
            self.s.experiment = m.name
            self.s.save()
        elif not save:
            self.s.experiment = m.name

    def _check_action(self):
        for n, act in self._module_actions.items():
            act.setChecked(self.module is not None and n == self.module.name)

    def _running(self, running):
        self.dmd_panel.set_locked(running)
        self.cal_panel.set_locked(running)
        self.stage_panel.set_dmd_busy(running)
        self.hw_panel.set_busy(running)
        self.status_panel.set_locked(running)
        for act in getattr(self, "_module_actions", {}).values():
            act.setEnabled(not running)

    def emergency_stop(self):
        if self.module is not None:
            self.module.abort()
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
        if self.module is not None and not self.module.can_close(self):
            ev.ignore()
            return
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
