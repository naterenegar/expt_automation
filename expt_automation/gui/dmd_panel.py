from __future__ import annotations

import colorsys

import numpy as np
from PyQt5.QtCore import QPointF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
import os

import json

from PyQt5.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox,
                             QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                             QListWidget, QListWidgetItem, QMessageBox, QPushButton,
                             QShortcut, QSlider, QSplitter, QTabWidget, QToolButton,
                             QVBoxLayout, QWidget)
from PyQt5.QtGui import QKeySequence

from ..calibration import (display_range, load_stack, matrix_from_settings, max_projection,
                           summary_text)
from ..imgmeta import describe, frame_map, read_camera_frame
from ..hardware.mosaic import FRAME_MEMORY_LIMIT, SequenceEvent
from ..roi import ROI, Alignment, load_rois, roi_mask, save_camera_rois, to_dmd
from .common import dspin, ispin
from .roi_align import RoiAlignView


DRAWN = "__drawn__"          # file key of the ROIs drawn in this program
TOOLS = (("select", "Select"), ("rect", "Rectangle"), ("ellipse", "Ellipse"),
         ("polygon", "Polygon"), ("freehand", "Freehand"), ("line", "Line"))


def plane_qimage(plane: np.ndarray, lo: float, hi: float) -> QImage:
    a = (np.asarray(plane, np.float32) - lo) * (255.0 / (hi - lo))
    a = np.ascontiguousarray(np.clip(a, 0, 255).astype(np.uint8))
    return QImage(a.data, a.shape[1], a.shape[0], a.shape[1], QImage.Format_Grayscale8).copy()


def roi_color(i: int) -> QColor:
    r, g, b = colorsys.hsv_to_rgb((i * 0.618) % 1, 0.8, 1.0)
    return QColor(int(r * 255), int(g * 255), int(b * 255))


class MaskPreview(QWidget):
    """Draws ROI outlines in DMD coordinates plus whatever the DMD shows right now."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 260)
        self.w, self.h = 1280, 800
        self.polys: list[tuple[str, np.ndarray, bool]] = []
        self.selected: set[str] = set()
        self.zoom = True
        self.live: QImage | None = None

    def set_geometry(self, w, h):
        self.w, self.h = w, h
        self.update()

    def set_polys(self, polys, selected=()):
        self.polys, self.selected = polys, set(selected)
        self.update()

    def set_zoom(self, on):
        self.zoom = on
        self.update()

    def _view(self):
        """Region of DMD space to show: whole DMD, or the ROIs' bounding box + margin."""
        if not (self.zoom and self.polys):
            return 0.0, 0.0, float(self.w), float(self.h)
        pts = np.concatenate([p for _, p, _ in self.polys])
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        m = 0.15 * max(x1 - x0, y1 - y0, 20)
        return x0 - m, y0 - m, (x1 - x0) + 2 * m, (y1 - y0) + 2 * m

    def set_live(self, mask):
        if mask is None:
            self.live = None
        else:
            m = np.ascontiguousarray((mask > 0).astype(np.uint8) * 255)
            self.live = QImage(m.data, m.shape[1], m.shape[0], m.shape[1],
                               QImage.Format_Grayscale8).copy()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#111"))
        vx, vy, vw, vh = self._view()
        sc = min(self.width() / vw, self.height() / vh)
        ox, oy = (self.width() - vw * sc) / 2, (self.height() - vh * sc) / 2
        p.translate(ox, oy)
        p.scale(sc, sc)
        p.translate(-vx, -vy)
        p.fillRect(0, 0, self.w, self.h, QColor("#000"))
        if self.live is not None:
            p.setOpacity(0.8)
            p.drawImage(0, 0, self.live)
            p.setOpacity(1.0)
        p.setPen(QPen(QColor("#444"), 1 / sc))
        p.drawRect(0, 0, self.w, self.h)
        order = sorted(enumerate(self.polys), key=lambda t: t[1][0] in self.selected)
        for i, (name, pts, checked) in order:   # selected ROIs drawn on top
            c = roi_color(i)
            if not checked:
                c.setAlpha(70)
            sel = name in self.selected
            p.setPen(QPen(QColor("white") if sel else c, (4 if sel else 2) / sc))
            fill = QColor(c)
            fill.setAlpha(150 if sel else (60 if checked else 15))
            p.setBrush(fill)
            p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in pts]))
            cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
            p.save()
            p.translate(cx, cy)
            p.scale(1 / sc, 1 / sc)
            p.setPen(QColor("white"))
            p.drawText(-100, -8, 200, 16, Qt.AlignCenter, name)
            p.restore()
        p.end()


def key_label(f) -> str:
    return "" if f.get("camera") and not f["path"] else f["label"]


class DmdPanel(QWidget):
    rois_changed = pyqtSignal()

    def __init__(self, settings, manager, parent=None):
        super().__init__(parent)
        self.s = settings
        self.mgr = manager
        self.rois = {}          # name -> ROI (ordered)
        # loaded ROI files: key -> {"path", "label", "names", "align", "aligned"}
        self.files: dict[str, dict] = {}
        self._active = ""       # key of the file being aligned
        # undo entries: ("align", file key, old Alignment) | ("move", names, dx, dy)
        #               | ("draw", name)
        self._undo: list[tuple] = []
        self._image_path = ""
        self.stack = None       # (Z, H, W) camera image stack
        self.z = 0
        self._range = (0.0, 1.0)
        self._mip = None        # max projection, computed on demand
        self.img_frame = {}     # binning / crop of the loaded image (from its metadata)
        self.unsaved_drawn = False
        self.locked = False
        self._build()
        self._set_tool("select")
        self.live_timer = QTimer(self, interval=100, timeout=self._poll_live)
        self.live_timer.start()
        self.mgr.state_changed.connect(self._state_changed)
        self._state_changed("dmd")
        self.calibration_changed()

    @property
    def dmd(self):
        return self.mgr.dev("dmd")

    def _state_changed(self, name):
        if name != "dmd":
            return
        dmd = self.dmd
        self.dmd_box.setEnabled(dmd is not None and not self.locked)
        if dmd is not None:
            self.preview.set_geometry(dmd.width, dmd.height)
            sim = " (simulated)" if self.mgr.worker("dmd").simulated else ""
            self.info.setText(f"DMD{sim} {dmd.width}×{dmd.height} mirrors · "
                              f"frame memory {FRAME_MEMORY_LIMIT} masks")
        else:
            self.info.setText("DMD not connected: ROIs shown on a 1280×800 grid")
            self.info.setToolTip("Connect on the Hardware tab. ROIs can be loaded, aligned "
                                 "and planned without the DMD.")
        self._refresh_preview()

    def set_locked(self, locked):
        self.locked = locked
        self.align.locked = locked              # no re-aligning during a run
        for w in (self.load_btn, self.clear_btn, self.sx_spin, self.sy_spin, self.tx_spin,
                  self.ty_spin, self.reset_btn, self.undo_btn, self.aligned_chk,
                  self.delete_btn, *self.tool_btns.values()):
            w.setEnabled(not locked)
        if locked:
            self._set_tool("select")
        self.dmd_box.setEnabled(not locked and self.dmd is not None)

    # ---------- UI ----------
    def _build(self):
        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        self.responsive = split
        root.addWidget(split)

        left = QWidget()
        lv = QVBoxLayout(left)
        h = QHBoxLayout()
        self.load_btn = QPushButton("Load ROI file(s)…")
        self.load_btn.clicked.connect(self.load_files)
        self.save_btn = QPushButton("Save drawn…")
        self.save_btn.setToolTip("Save the ROIs drawn here (camera pixels) to a JSON file. "
                                 "Load it again with 'Load ROI file(s)'.")
        self.save_btn.clicked.connect(self.save_drawn)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear_rois)
        h.addWidget(self.load_btn)
        h.addWidget(self.save_btn)
        h.addWidget(self.clear_btn)
        lv.addLayout(h)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.itemChanged.connect(lambda *_: (self._refresh_preview(), self.rois_changed.emit()))
        self.list.itemSelectionChanged.connect(self._list_selection)
        lv.addWidget(QLabel("ROIs (checked = used for condition generation / sequences)"))
        lv.addWidget(self.list, 1)
        h = QHBoxLayout()
        for text, state in (("Check all", Qt.Checked), ("Uncheck all", Qt.Unchecked)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, st=state: self._check_all(st))
            h.addWidget(b)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setToolTip("Remove the selected ROIs (Delete key)")
        self.delete_btn.clicked.connect(self.delete_selected)
        h.addWidget(self.delete_btn)
        lv.addLayout(h)

        split.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        self.info = QLabel("DMD not connected")
        rv.addWidget(self.info)
        self.cal_lbl = QLabel()
        rv.addWidget(self.cal_lbl)
        self.out_lbl = QLabel()
        self.out_lbl.setStyleSheet("color:#c0392b;")
        rv.addWidget(self.out_lbl)
        self.views = QTabWidget()
        rv.addWidget(self.views, 1)

        # --- page 1: camera image / z-stack; draw ROIs, align imported ROI files
        page = QWidget()
        pv = QVBoxLayout(page)
        pv.setContentsMargins(4, 4, 4, 4)
        pv.setSpacing(4)
        h = QHBoxLayout()
        b = QPushButton("Load image / stack…")
        b.setToolTip("Camera image or z-stack (multi-page TIFF, .npy). Its binning and "
                     "crop are read from the image metadata.")
        b.clicked.connect(self.load_image)
        h.addWidget(b)
        b = QPushButton("Load folder…")
        b.setToolTip("A folder with one image per plane, sorted by name (file2 before "
                     "file10), like ImageJ's Import > Image Sequence")
        b.clicked.connect(self.load_folder)
        h.addWidget(b)
        b = QPushButton("Fit")
        b.clicked.connect(lambda: self.align.fit())
        h.addWidget(b)
        h.addStretch(1)
        h.addWidget(QLabel("Binning"))
        self.bin_spin = ispin(0, 0, 16)
        self.bin_spin.setSpecialValueText("?")
        self.bin_spin.setToolTip(
            "Camera binning of this image (from its metadata, or set it here).\n"
            "The image is scaled onto the calibration image's pixels, so ROIs drawn here "
            "land correctly on the DMD whatever the binning. ? = same as the calibration.")
        self.bin_spin.valueChanged.connect(self._binning_changed)
        h.addWidget(self.bin_spin)
        pv.addLayout(h)
        self.img_lbl = QLabel("no image")
        self.img_lbl.setStyleSheet("color:#555;")
        self.img_lbl.setWordWrap(True)
        pv.addWidget(self.img_lbl)

        self.z_row = QWidget()
        h = QHBoxLayout(self.z_row)
        h.setContentsMargins(0, 0, 0, 0)
        self.z_slider = QSlider(Qt.Horizontal)
        self.z_slider.setRange(0, 0)
        self.z_slider.valueChanged.connect(self._z_changed)
        self.z_lbl = QLabel("z 1/1")
        self.z_lbl.setMinimumWidth(self.z_lbl.fontMetrics().horizontalAdvance("z 999/999") + 4)
        self.mip_chk = QCheckBox("Max projection")
        self.mip_chk.toggled.connect(self._show_plane)
        h.addWidget(QLabel("Plane"))
        h.addWidget(self.z_slider, 1)
        h.addWidget(self.z_lbl)
        h.addWidget(self.mip_chk)
        self.z_row.setVisible(False)
        pv.addWidget(self.z_row)

        h = QHBoxLayout()
        h.setSpacing(2)
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_btns = {}
        for key, text in TOOLS:
            tb = QToolButton()
            tb.setText(text)
            tb.setCheckable(True)
            tb.setToolButtonStyle(Qt.ToolButtonTextOnly)
            tb.clicked.connect(lambda _=False, k=key: self._set_tool(k))
            self.tool_group.addButton(tb)
            self.tool_btns[key] = tb
            h.addWidget(tb)
        self.tool_btns["select"].setChecked(True)
        self.width_spin = dspin(3, 0.5, 200, 1, 0.5, "px")
        self.width_spin.setToolTip("Width of 'Line' ROIs, in calibration-image pixels")
        self.width_spin.valueChanged.connect(lambda v: setattr(self.align, "line_width", v))
        self.width_spin.setVisible(False)
        h.addWidget(self.width_spin)
        h.addStretch(1)
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.setToolTip("Undo the last drawing, move or alignment change (Ctrl+Z)")
        self.undo_btn.clicked.connect(self.undo)
        h.addWidget(self.undo_btn)
        pv.addLayout(h)
        self.tool_help = QLabel()
        self.tool_help.setWordWrap(True)
        self.tool_help.setStyleSheet("color:#555;")
        pv.addWidget(self.tool_help)

        self.align = RoiAlignView()
        self.align.setMinimumSize(240, 180)
        self.align.moved.connect(self._moved)
        self.align.scaled.connect(self._scaled)
        self.align.picked.connect(self._picked)
        self.align.drawn.connect(self._drawn)
        self.align.z_step.connect(lambda d: self.z_slider.setValue(self.z_slider.value() + d))
        self.align.tool_finished.connect(lambda: self._set_tool("select"))
        pv.addWidget(self.align, 1)
        QShortcut(QKeySequence.Undo, self, activated=self.undo,
                  context=Qt.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence.Delete, self.list, activated=self.delete_selected)
        QShortcut(QKeySequence.Delete, self.align, activated=self.delete_selected)

        self.align_box = QGroupBox("Align an imported ROI file (iQ .rgn)")
        abv = QVBoxLayout(self.align_box)
        abv.setContentsMargins(6, 4, 6, 4)
        abv.setSpacing(3)
        g = QGridLayout()
        g.setHorizontalSpacing(6)
        g.setVerticalSpacing(3)
        self.file_combo = QComboBox()
        self.file_combo.setToolTip("ROI file being aligned. All ROIs of a file share one "
                                   "alignment (they were drawn in the same capture window).")
        self.file_combo.currentIndexChanged.connect(self._file_changed)
        g.addWidget(QLabel("File"), 0, 0)
        g.addWidget(self.file_combo, 0, 1, 1, 3)
        self.sx_spin = dspin(100, 0.1, 100000, 3, 0.5, "%")
        self.sy_spin = dspin(100, 0.1, 100000, 3, 0.5, "%")
        self.tx_spin = dspin(0, -1e6, 1e6, 1, 1, "px")
        self.ty_spin = dspin(0, -1e6, 1e6, 1, 1, "px")
        self.lock_chk = QCheckBox("Same X/Y scale")
        self.lock_chk.setChecked(True)
        self.lock_chk.toggled.connect(self._lock_toggled)
        for sp in (self.sx_spin, self.sy_spin, self.tx_spin, self.ty_spin):
            sp.valueChanged.connect(self._spins_changed)
        g.addWidget(QLabel("Scale X"), 1, 0)
        g.addWidget(self.sx_spin, 1, 1)
        g.addWidget(QLabel("Y"), 1, 2)
        g.addWidget(self.sy_spin, 1, 3)
        g.addWidget(QLabel("Offset X"), 2, 0)
        g.addWidget(self.tx_spin, 2, 1)
        g.addWidget(QLabel("Y"), 2, 2)
        g.addWidget(self.ty_spin, 2, 3)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        abv.addLayout(g)
        h = QHBoxLayout()
        h.addWidget(self.lock_chk)
        h.addStretch(1)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setToolTip("Back to the file's own coordinates (scale 100 %, offset 0)")
        self.reset_btn.clicked.connect(lambda: self._set_alignment(self._active, Alignment()))
        h.addWidget(self.reset_btn)
        abv.addLayout(h)
        self.aligned_chk = QCheckBox("Aligned: these ROIs match the image")
        self.aligned_chk.setToolTip("Tick when the ROIs sit on the structures they were "
                                    "drawn on. Experiments warn about ROIs from files that "
                                    "are not ticked.")
        self.aligned_chk.toggled.connect(self._aligned_toggled)
        abv.addWidget(self.aligned_chk)
        self.align_box.setVisible(False)       # shown once an iQ file is loaded
        pv.addWidget(self.align_box)
        self.views.addTab(page, "Camera image")

        # --- page 2: ROIs in DMD space
        page = QWidget()
        pv = QVBoxLayout(page)
        pv.setContentsMargins(4, 4, 4, 4)
        self.preview = MaskPreview()
        pv.addWidget(self.preview, 1)
        self.zoom_chk = QCheckBox("Zoom to ROIs (untick to show the whole DMD)")
        self.zoom_chk.setChecked(True)
        self.zoom_chk.toggled.connect(self.preview.set_zoom)
        pv.addWidget(self.zoom_chk)
        dmd_page = pv
        self.views.addTab(page, "On the DMD")

        self.dmd_box = QGroupBox("DMD control")
        g = QGridLayout(self.dmd_box)
        g.setVerticalSpacing(4)
        self.test_exp = dspin(100, 0.1, 60000, 1, 10, "ms")
        b = QPushButton("Expose selected ROI(s) once")
        b.setToolTip("Union mask of the selected ROIs (or the checked ones), Live mode")
        b.clicked.connect(self.test_expose)
        g.addWidget(QLabel("Exposure"), 0, 0)
        g.addWidget(self.test_exp, 0, 1)
        g.addWidget(b, 0, 2, 1, 2)
        g.addWidget(QLabel("<b>Sequence of checked ROIs</b>"), 1, 0, 1, 4)
        self.seq_exp = dspin(10, 0.1, 60000, 1, 1, "ms")
        self.seq_gap = dspin(500, 0, 60000, 1, 10, "ms")
        self.seq_cycles = ispin(1, 1, 10000)
        self.seq_loops = ispin(1, 1, 10000)
        self.seq_cont = QCheckBox("Continuous (until Abort)")
        rep_lbl = QLabel("Repeats / ROI")
        rep_lbl.setToolTip("FrameCycleCount")
        for i, (lbl, wdg) in enumerate(((QLabel("Exposure / frame"), self.seq_exp),
                                        (QLabel("Gap"), self.seq_gap),
                                        (rep_lbl, self.seq_cycles),
                                        (QLabel("Loops"), self.seq_loops))):
            r, c = 2 + i // 2, (i % 2) * 2
            g.addWidget(lbl, r, c)
            g.addWidget(wdg, r, c + 1)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        g.addWidget(self.seq_cont, 4, 0, 1, 4)
        h = QHBoxLayout()
        for text, fn in (("Upload sequence", self.upload_sequence),
                         ("Run sequence", self.run_sequence), ("Abort", self.abort)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            h.addWidget(b)
        g.addLayout(h, 5, 0, 1, 4)
        self.seq_status = QLabel("")
        self.seq_status.setWordWrap(True)
        g.addWidget(self.seq_status, 6, 0, 1, 4)
        dmd_page.addWidget(self.dmd_box)          # DMD controls live with the DMD view
        split.addWidget(right)
        split.setSizes([350, 700])

    # ---------- ROI handling ----------
    def load_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Load ROIs", "", "Andor iQ regions (*.rgn);;JSON/CSV polygons (*.json *.csv);;All files (*)")
        errors = []
        for p in paths:
            try:
                new = load_rois(p)
            except Exception as exc:
                errors.append(f"{p}: {exc}")
                continue
            if not new:
                errors.append(f"{p}: no _FRAPPA regions found")
                continue
            self.add_file(p, new)
        if errors:
            QMessageBox.warning(self, "ROI loading", "\n".join(errors))
        self._refresh_preview()
        self.rois_changed.emit()

    def add_file(self, path, rois):
        """Add the ROIs of one file, with the alignment remembered for that file."""
        path = os.path.abspath(path)
        key, k = path, 2
        while key in self.files:
            key, k = f"{path}#{k}", k + 1
        camera = bool(rois) and all(r.meta.get("space") == "camera" for r in rois)
        saved = {} if camera else self.s.roi_alignments.get(path, {})
        a = Alignment(*(float(saved.get(f, d)) for f, d in
                        (("sx", 1), ("sy", 1), ("tx", 0), ("ty", 0))))
        label = os.path.basename(path) + (f" #{k - 1}" if key != path else "")
        # camera: ROIs drawn in this program, already in camera pixels (no alignment)
        self.files[key] = {"path": path, "label": label, "names": [], "align": a,
                           "aligned": camera or bool(saved.get("aligned", False)),
                           "camera": camera}
        if camera:
            self._rebase_camera_rois(path, rois)
        for roi in rois:
            name, n = roi.name, 2
            while name in self.rois:
                name, n = f"{roi.name}_{n}", n + 1
            roi.name = name
            roi.meta["file"] = key
            roi.set_alignment(a)
            self.files[key]["names"].append(name)
            self.add_roi(roi)
        img = saved.get("image", "")
        if camera:
            try:
                img = json.loads(open(path).read()).get("image", "") or ""
            except Exception:
                img = ""
        if img and not self.align.has_image() and os.path.exists(img):
            self.set_image(img)                 # the image this file was aligned / drawn on
        if camera:
            self._refresh_preview()
            return
        self.file_combo.blockSignals(True)
        self.file_combo.addItem(label, key)
        self.file_combo.blockSignals(False)
        self.align_box.setVisible(True)
        self._activate(key)

    def _rebase_camera_rois(self, path, rois):
        """Drawn-ROI files store calibration-image pixels of the calibration in use when
        they were saved. If that one had another binning / crop, convert."""
        try:
            saved = json.loads(open(path).read()).get("frame")
        except Exception:
            saved = None
        k, ox, oy = frame_map(saved, self.cal_frame())
        if (k, ox, oy) != (1.0, 0.0, 0.0):
            for r in rois:
                r.raw = r.vertices = np.asarray(r.vertices, float) * k + (ox, oy)

    def add_roi(self, roi):
        self.rois[roi.name] = roi
        shape = roi.meta.get("shape", "polygon")
        n = roi.meta.get("n_points", len(roi.vertices))
        if roi.meta.get("space") == "camera":
            z = roi.meta.get("z")
            roi.meta["label"] = (f"ROI {roi.name}   (drawn {shape}"
                                 f"{'' if z is None else f', plane {z + 1}'})")
        else:
            detail = f"{shape}, {n} pts" if shape == "polygon" else shape
            roi.meta["label"] = (f"ROI {roi.name}   ({detail}, "
                                 f"type {roi.meta.get('overlay_type', '?')})")
        it = QListWidgetItem()
        it.setData(Qt.UserRole, roi.name)
        it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
        it.setCheckState(Qt.Checked)
        self.list.blockSignals(True)
        self.list.addItem(it)
        self._label(it)
        self.list.blockSignals(False)

    def _label(self, it):
        roi = self.rois[it.data(Qt.UserRole)]
        f = self.files.get(roi.meta.get("file", ""))
        text = roi.meta["label"]
        if f is not None:
            if len(self.files) > 1 and key_label(f):
                text += f"   · {key_label(f)}"
            if not f["aligned"]:
                text += "   ⚠ not aligned"
        it.setText(text)
        it.setForeground(QColor("#b9770e") if f is not None and not f["aligned"]
                         else QColor("black"))

    def _relabel(self):
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            self._label(self.list.item(i))
        self.list.blockSignals(False)

    def clear_rois(self):
        if self.unsaved_drawn and QMessageBox.question(
                self, "Clear ROIs", "Drawn ROIs are not saved. Clear anyway?") \
                != QMessageBox.Yes:
            return
        self.unsaved_drawn = False
        self.align_box.setVisible(False)
        self.rois.clear()
        self.files.clear()
        self._undo.clear()
        self._active = ""
        self.file_combo.blockSignals(True)
        self.file_combo.clear()
        self.file_combo.blockSignals(False)
        self.list.clear()
        self._show_alignment()
        self._refresh_preview()
        self.rois_changed.emit()

    # ---------- camera image / z-stack ----------
    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Camera image or z-stack", os.path.dirname(self._image_path),
            "Images and stacks (*.tif *.tiff *.png *.jpg *.npy);;All files (*)")
        if path:
            self.set_image(path)

    def load_folder(self):
        path = QFileDialog.getExistingDirectory(
            self, "Folder of images (one per plane)", os.path.dirname(self._image_path))
        if path:
            self.set_image(path)

    def set_image(self, path):
        from PyQt5.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            stack = load_stack(path)
            self._range = display_range(stack)
            frame = read_camera_frame(path)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Image", f"Could not load {path}:\n{exc}")
            return
        QApplication.restoreOverrideCursor()
        self._image_path = os.path.abspath(path)
        self.stack, self._mip = stack, None
        self.img_frame = frame
        self.bin_spin.blockSignals(True)
        self.bin_spin.setValue(int(frame.get("binning", 0) or 0))
        self.bin_spin.blockSignals(False)
        self._update_img_label()
        nz = stack.shape[0]
        self.z_row.setVisible(nz > 1)
        self.z_slider.blockSignals(True)
        self.z_slider.setRange(0, nz - 1)
        self.z_slider.setValue(nz // 2)
        self.z_slider.blockSignals(False)
        self.z = nz // 2
        self._show_plane(fit=True)
        self._refresh_preview()

    def _z_changed(self, z):
        self.z = z
        if self.mip_chk.isChecked():
            self.mip_chk.setChecked(False)      # scrolling means: look at single planes
        else:
            self._show_plane()

    def _show_plane(self, *_, fit=False):
        if self.stack is None:
            return
        nz = self.stack.shape[0]
        if self.mip_chk.isChecked() and nz > 1:
            if self._mip is None:
                self._mip = max_projection(self.stack)
            plane = self._mip
            self.z_lbl.setText("max")
        else:
            plane = self.stack[self.z]
            self.z_lbl.setText(f"z {self.z + 1}/{nz}")
        self.align.set_image(plane_qimage(plane, *self._range), keep_view=not fit,
                             frame=self.image_to_camera())

    # ---------- image binning / crop vs the calibration image ----------
    def cal_frame(self) -> dict:
        return dict((self.s.dmd_calibration or {}).get("camera_frame") or {})

    def image_to_camera(self):
        """(k, ox, oy): loaded image pixels -> calibration-image pixels (the 'camera'
        pixels that ROIs and the camera -> DMD calibration use)."""
        return frame_map(self.img_frame, self.cal_frame())

    def _binning_changed(self, v):
        if v:
            self.img_frame["binning"] = v
        else:
            self.img_frame.pop("binning", None)
        self._update_img_label()
        self._show_plane()

    def _update_img_label(self):
        if self.stack is None:
            return
        nz, h, w = self.stack.shape
        k, ox, oy = self.image_to_camera()
        text = (f"{os.path.basename(self._image_path)}  ({w}×{h} px"
                f"{f', {nz} planes' if nz > 1 else ''})")
        ib, cb = self.img_frame.get("binning"), self.cal_frame().get("binning")
        warn = ""
        if k != 1 or ox or oy:
            text += f" · scaled ×{k:g} to the calibration image"
            if ox or oy:
                text += f", shifted {ox:+g}, {oy:+g}"
        elif bool(ib) != bool(cb) and matrix_from_settings(self.s) is not None:
            warn = ("calibration binning unknown (DMD calibration tab)" if ib else
                    "image binning unknown: set it if it differs from the calibration")
        self.img_lbl.setText(text + (f"  · <span style='color:#d35400'>{warn}</span>"
                                     if warn else ""))
        self.img_lbl.setToolTip(f"{self._image_path}\nThis image: {describe(self.img_frame)}"
                                f"\nCalibration image: {describe(self.cal_frame())}")

    # ---------- drawing ROIs ----------
    def _set_tool(self, tool):
        self.tool_btns[tool].setChecked(True)
        self.align.set_tool(tool)
        self.width_spin.setVisible(tool == "line")
        from .roi_align import HELP
        self.tool_help.setText(HELP[tool])
        if tool != "select":
            self.views.setCurrentIndex(0)
            self.align.setFocus()

    def _drawn_file(self):
        if DRAWN not in self.files:
            self.files[DRAWN] = {"path": "", "label": "drawn here", "names": [],
                                 "align": Alignment(), "aligned": True, "camera": True}
        return self.files[DRAWN]

    def _next_name(self):
        """Drawn ROIs are numbered: the lowest number not used by any ROI."""
        k = 1
        while str(k) in self.rois:
            k += 1
        return str(k)

    def _drawn(self, shape, pts):
        if self.locked:
            return
        name = self._next_name()
        z = None if (self.stack is None or self.mip_chk.isChecked()) else int(self.z)
        roi = ROI(name, np.asarray(pts, float), source="drawn",
                  meta={"shape": shape, "z": z, "space": "camera", "file": DRAWN,
                        "n_points": len(pts)})
        self._drawn_file()["names"].append(name)
        self.add_roi(roi)
        self._undo.append(("draw", name))
        self.unsaved_drawn = True
        self.list.blockSignals(True)
        self.list.clearSelection()
        self.list.item(self.list.count() - 1).setSelected(True)
        self.list.blockSignals(False)
        self._refresh_preview()
        self.rois_changed.emit()

    def _remove(self, names):
        names = [n for n in names if n in self.rois]
        for n in names:
            roi = self.rois.pop(n)
            f = self.files.get(roi.meta.get("file", ""))
            if f is not None and n in f["names"]:
                f["names"].remove(n)
        for i in range(self.list.count() - 1, -1, -1):
            if self.list.item(i).data(Qt.UserRole) in names:
                self.list.takeItem(i)
        for key in [k for k, f in self.files.items() if not f["names"]]:
            del self.files[key]                  # file with no ROIs left
            i = self.file_combo.findData(key)
            if i >= 0:
                self.file_combo.removeItem(i)
        if self._active not in self.files:
            self._active = self.file_combo.itemData(0) or ""
        self.align_box.setVisible(self.file_combo.count() > 0)
        self._show_alignment()
        self._refresh_preview()
        self.rois_changed.emit()

    def delete_selected(self):
        names = self.selected_names()
        if not names or self.locked:
            return
        if len(names) > 1 and QMessageBox.question(
                self, "Delete ROIs", f"Delete {len(names)} ROIs?") != QMessageBox.Yes:
            return
        if any(self.rois[n].meta.get("space") == "camera" for n in names):
            self.unsaved_drawn = True
        self._undo = [u for u in self._undo if not (u[0] == "draw" and u[1] in names)]
        self._remove(names)

    def camera_rois(self):
        return [r for r in self.rois.values() if r.meta.get("space") == "camera"]

    def save_drawn(self):
        rois = self.camera_rois()
        if not rois:
            QMessageBox.information(self, "Save ROIs", "No drawn ROIs to save.")
            return
        start = os.path.splitext(self._image_path)[0] + "_rois.json" if self._image_path \
            else "rois.json"
        path, _ = QFileDialog.getSaveFileName(self, "Save drawn ROIs", start,
                                              "ROI JSON (*.json)")
        if not path:
            return
        try:
            save_camera_rois(rois, path, self._image_path, self.cal_frame())
        except Exception as exc:
            QMessageBox.warning(self, "Save ROIs", f"{path}: {exc}")
            return
        self.unsaved_drawn = False
        self.seq_status.setText(f"Saved {len(rois)} drawn ROIs to {path}")

    def _activate(self, key):
        if key not in self.files:
            return
        self._active = key
        i = self.file_combo.findData(key)
        if i != self.file_combo.currentIndex():
            self.file_combo.blockSignals(True)
            self.file_combo.setCurrentIndex(i)
            self.file_combo.blockSignals(False)
        self._show_alignment()
        self._refresh_preview()

    def _file_changed(self, i):
        self._activate(self.file_combo.itemData(i))
        self.align.fit()

    def _show_alignment(self):
        f = self.files.get(self._active)
        a = f["align"] if f else Alignment()
        for sp, v in ((self.sx_spin, a.sx * 100), (self.sy_spin, a.sy * 100),
                      (self.tx_spin, a.tx), (self.ty_spin, a.ty)):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        if f and abs(a.sx - a.sy) > 1e-9:
            self.lock_chk.setChecked(False)
        self.sy_spin.setEnabled(not self.lock_chk.isChecked() and not self.locked)
        self.aligned_chk.blockSignals(True)
        self.aligned_chk.setChecked(bool(f and f["aligned"]))
        self.aligned_chk.blockSignals(False)
        for w in (self.sx_spin, self.tx_spin, self.ty_spin, self.reset_btn, self.aligned_chk):
            w.setEnabled(bool(f) and not self.locked)
        self.undo_btn.setEnabled(bool(self._undo) and not self.locked)

    def _set_alignment(self, key, a, record=True):
        f = self.files.get(key)
        if f is None or self.locked or f.get("camera"):
            return
        if record:
            self._undo.append(("align", key, f["align"]))
        f["align"] = a
        for n in f["names"]:
            self.rois[n].set_alignment(a)
        self._save_alignment(key)
        self._show_alignment()
        self._refresh_preview()

    def _save_alignment(self, key):
        f = self.files[key]
        a = f["align"]
        rec = {"sx": a.sx, "sy": a.sy, "tx": a.tx, "ty": a.ty, "aligned": f["aligned"]}
        if self._image_path:
            rec["image"] = self._image_path
        self.s.roi_alignments[f["path"]] = rec
        self.s.save()

    def undo(self):
        if not self._undo or self.locked:
            return
        entry = self._undo.pop()
        if entry[0] == "align":
            self._set_alignment(entry[1], entry[2], record=False)
        elif entry[0] == "move":
            self._move_drawn(entry[1], -entry[2], -entry[3], record=False)
        elif entry[0] == "draw":
            self._remove([entry[1]])
        self._show_alignment()

    def _move_drawn(self, names, dx, dy, record=True):
        names = [n for n in names if n in self.rois]
        for n in names:
            r = self.rois[n]
            r.raw = r.raw + np.array([dx, dy])
            r.set_alignment(Alignment())
        if record and names:
            self._undo.append(("move", names, dx, dy))
        self.unsaved_drawn = True
        self._show_alignment()
        self._refresh_preview()

    def _moved(self, names, dx, dy):
        if self.locked:
            return
        drawn = [n for n in names if n in self.rois and self.rois[n].meta.get("space") == "camera"]
        if drawn:
            self._move_drawn(drawn, dx, dy)
            return
        f = self.files.get(self._active)
        if f:
            self._set_alignment(self._active, f["align"].moved(dx, dy))

    def _scaled(self, k, x, y):
        f = self.files.get(self._active)
        if f:
            self._set_alignment(self._active, f["align"].scaled_about(x, y, k, k))

    def _spins_changed(self, *_):
        f = self.files.get(self._active)
        if not f:
            return
        a = f["align"]
        sx = self.sx_spin.value() / 100
        sy = sx if self.lock_chk.isChecked() else self.sy_spin.value() / 100
        # scale about the middle of the ROIs so they stay in view
        pts = np.concatenate([self.rois[n].vertices for n in f["names"]])
        cx, cy = pts.mean(axis=0)
        b = a.scaled_about(cx, cy, sx / a.sx, sy / a.sy)
        b = b.moved(self.tx_spin.value() - b.tx if self.sender() is self.tx_spin else 0,
                    self.ty_spin.value() - b.ty if self.sender() is self.ty_spin else 0)
        self._set_alignment(self._active, b)

    def _lock_toggled(self, on):
        self.sy_spin.setEnabled(not on and not self.locked)
        f = self.files.get(self._active)
        if on and f and abs(f["align"].sx - f["align"].sy) > 1e-9:
            self._spins_changed()               # make Y follow X

    def _aligned_toggled(self, on):
        f = self.files.get(self._active)
        if f:
            f["aligned"] = on
            self._save_alignment(self._active)
            self._relabel()
            self.rois_changed.emit()

    def _picked(self, name, add):
        if name in self.rois and not self.files.get(
                self.rois[name].meta.get("file"), {}).get("camera"):
            self._activate(self.rois[name].meta.get("file", self._active))
        self.list.blockSignals(True)
        if not add:
            self.list.clearSelection()
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.data(Qt.UserRole) == name:
                it.setSelected(not it.isSelected() if add else True)
        self.list.blockSignals(False)
        self._refresh_preview()

    def _list_selection(self):
        keys = {self.rois[n].meta.get("file") for n in self.selected_names()}
        if len(keys) == 1 and next(iter(keys)) in self.files \
                and not self.files[next(iter(keys))].get("camera"):
            self._activate(next(iter(keys)))     # align the file of the selected ROI
        else:
            self._refresh_preview()

    def alignment_summary(self, names) -> list[str]:
        """One line per ROI file used by these ROIs: its file -> camera alignment."""
        out, seen = [], set()
        for n in names:
            key = self.rois[n].meta.get("file") if n in self.rois else None
            if key in self.files and key not in seen:
                seen.add(key)
                f, a = self.files[key], self.files[key]["align"]
                out.append(f"ROI file {f['path']}: scale {a.sx * 100:.3f} % × "
                           f"{a.sy * 100:.3f} %, offset {a.tx:+.1f}, {a.ty:+.1f} camera px"
                           f"{'' if f['aligned'] else ' (NOT marked aligned)'}")
        return out

    def unaligned_files(self, names) -> list[str]:
        """Labels of the files (among these ROIs') that are not marked aligned."""
        out = []
        for n in names:
            f = self.files.get(self.rois[n].meta.get("file", "")) if n in self.rois else None
            if f is not None and not f["aligned"] and f["label"] not in out:
                out.append(f["label"])
        return out

    def _check_all(self, state):
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(state)
        self.list.blockSignals(False)
        self._refresh_preview()
        self.rois_changed.emit()

    def checked_names(self) -> list[str]:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    def selected_names(self) -> list[str]:
        return [it.data(Qt.UserRole) for it in self.list.selectedItems()]

    def transform(self):
        """Camera -> DMD calibration matrix, or None (camera pixels used as mirrors).
        ROI vertices are camera pixels once their file is aligned to the image."""
        return matrix_from_settings(self.s)

    def calibration_changed(self):
        cal = self.s.dmd_calibration
        if self.transform() is None:
            self.cal_lbl.setText("<span style='color:#d35400'><b>No camera → DMD "
                                 "calibration</b> (DMD calibration tab)</span>")
            self.cal_lbl.setToolTip("Without it, camera pixels are used directly as DMD "
                                    "mirrors.")
        else:
            self.cal_lbl.setText(f"Camera → DMD: calibrated ({cal.get('rms', 0):.2f} RMS)")
            self.cal_lbl.setToolTip("ROI file → camera: aligned per file on the image below."
                                    f"\nCamera → DMD: {summary_text(cal)}")
        if self.stack is not None:               # the calibration's binning may differ
            self._update_img_label()
            self._show_plane()
        self._refresh_preview()

    def _refresh_preview(self):
        if not hasattr(self, "cal_lbl"):
            return
        checked = set(self.checked_names())
        T = self.transform()
        d = self.dmd
        w, h = (d.width, d.height) if d is not None else (1280, 800)
        polys, outside = [], []
        for n, r in self.rois.items():
            pts = to_dmd(r.vertices, T)
            polys.append((n, pts, n in checked))
            if (pts[:, 0].min() < 0 or pts[:, 1].min() < 0 or pts[:, 0].max() > w
                    or pts[:, 1].max() > h):
                outside.append(n)
        self.out_lbl.setText(f"Outside the DMD: {', '.join(outside[:8])}"
                             f"{'…' if len(outside) > 8 else ''}" if outside else "")
        self.out_lbl.setToolTip("Partly or fully outside the DMD: " + ", ".join(outside))
        sel = self.selected_names()
        self.preview.set_polys(polys, sel)
        active = self.files.get(self._active, {}).get("names", [])
        single = [r.name for r in self.camera_rois()]
        self.align.set_rois([(n, r.vertices, roi_color(i), n in checked)
                             for i, (n, r) in enumerate(self.rois.items())], active, sel,
                            single)
        self.undo_btn.setEnabled(bool(self._undo) and not self.locked)
        if not self.align.has_image():
            self.img_lbl.setText("no image: load a camera image or z-stack")

    def _poll_live(self):
        dev = self.dmd     # software bookkeeping only, no hardware I/O here
        cur = dev.displayed() if dev is not None else None
        if cur is not None or self.preview.live is not None:
            self.preview.set_live(cur)

    def mask_for(self, names):
        d = self.dmd
        w, h = (d.width, d.height) if d is not None else (1280, 800)
        m = np.zeros((h, w), np.uint8)
        for n in names:
            m |= roi_mask(self.rois[n], w, h, self.transform())
        return m

    # ---------- DMD actions (run on the DMD worker thread) ----------
    def _submit(self, fn, ok_text=None):
        def ok(_):
            if ok_text:
                self.seq_status.setText(ok_text)

        def err(msg):
            self.seq_status.setText(f"<span style='color:#c0392b'>DMD error: {msg}</span>")
        self.mgr.submit("dmd", fn, ok, err)

    def test_expose(self):
        names = self.selected_names() or self.checked_names()
        if not names:
            QMessageBox.information(self, "DMD", "Select an ROI first.")
            return
        mask, exp = self.mask_for(names), self.test_exp.value() / 1000.0
        self._submit(lambda d: d.expose_live(mask, exp, False),
                     f"Exposed {', '.join(names)} for {exp * 1000:g} ms")

    def upload_sequence(self):
        names = self.checked_names()
        if not names:
            QMessageBox.information(self, "DMD", "Check at least one ROI.")
            return
        if len(names) > FRAME_MEMORY_LIMIT:
            QMessageBox.warning(self, "DMD", f"At most {FRAME_MEMORY_LIMIT} masks fit.")
            return
        d = self.dmd
        if d is None:
            return
        T = self.transform()
        masks = [roi_mask(self.rois[n], d.width, d.height, T) for n in names]
        events = [SequenceEvent(i, 1, self.seq_cycles.value(), self.seq_exp.value() / 1000.0,
                                self.seq_gap.value() / 1000.0) for i in range(len(names))]
        self._seq_len = 0
        self.seq_status.setText(f"Uploading {len(masks)} masks…")

        def job(dev):
            dev.upload_frames(masks)
            dev.upload_sequence(events)

        def ok(_):
            self._seq_len = len(events)
            self.seq_status.setText(f"Uploaded {len(masks)} masks, {len(events)} sequence "
                                    "events: " + ", ".join(names))
        self.mgr.submit("dmd", job, ok, lambda m: self.seq_status.setText(f"Upload failed: {m}"))

    def run_sequence(self):
        n = getattr(self, "_seq_len", 0)
        if not n:
            QMessageBox.information(self, "DMD", "Upload a sequence first.")
            return
        loops, cont = self.seq_loops.value(), self.seq_cont.isChecked()
        self._submit(lambda d: d.run_sequence(0, n, loops, cont, False), "Sequence running")

    def abort(self):
        dev = self.dmd
        if dev is not None:      # bypass the queue: abort must not wait behind other jobs
            import threading
            threading.Thread(target=dev.abort, daemon=True).start()
