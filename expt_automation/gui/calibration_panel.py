"""Camera -> DMD calibration tab (see calibration.py for the method)."""
from __future__ import annotations

import datetime
import os
import threading

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog,
                             QFormLayout, QGraphicsEllipseItem, QGraphicsItem,
                             QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView,
                             QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
                             QPushButton, QScrollArea, QSplitter, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from .. import calibration as cal
from .common import dspin, ispin

GREEN, YELLOW, RED, CYAN = QColor("#2ecc71"), QColor("#f1c40f"), QColor("#e74c3c"), QColor("#00d0ff")


def to_qimage(img: np.ndarray, lo_pct=0.5, hi_pct=99.9) -> QImage:
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1
    a = np.ascontiguousarray(np.clip((img - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8))
    return QImage(a.data, a.shape[1], a.shape[0], a.shape[1], QImage.Format_Grayscale8).copy()


class ImageView(QGraphicsView):
    """Camera image with markers. Left click = mark, wheel = zoom, right drag = pan."""
    clicked = pyqtSignal(float, float, bool)       # x, y (image coords), shift held

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#111"))
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setRenderHint(QPainter.Antialiasing)
        self._pix = None
        self._marks = []
        self._pan = None
        self.setMinimumSize(260, 260)

    def set_image(self, qimg: QImage | None):
        sc = self.scene()
        sc.clear()
        self._marks, self._pix = [], None
        if qimg is None:
            return
        self._pix = sc.addPixmap(QPixmap.fromImage(qimg))
        sc.setSceneRect(QRectF(0, 0, qimg.width(), qimg.height()))
        self.fit()

    def fit(self):
        if self._pix is not None:
            self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)

    def set_marks(self, marks):
        """marks: list of (x, y, text, QColor, dashed)."""
        sc = self.scene()
        for it in self._marks:
            sc.removeItem(it)
        self._marks = []
        if self._pix is None:
            return
        f = QFont()
        f.setBold(True)
        for x, y, text, color, dashed in marks:
            pen = QPen(color, 2)
            if dashed:
                pen.setStyle(Qt.DashLine)
            e = QGraphicsEllipseItem(-9, -9, 18, 18)
            e.setPen(pen)
            e.setPos(x, y)
            e.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            t = QGraphicsSimpleTextItem(text)
            t.setBrush(QBrush(color))
            t.setFont(f)
            t.setPos(x, y)
            t.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            t.setTransform(t.transform().translate(10, -22))
            c = QGraphicsEllipseItem(-1.5, -1.5, 3, 3)
            c.setBrush(QBrush(color))
            c.setPen(QPen(Qt.NoPen))
            c.setPos(x, y)
            c.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            for it in (e, t, c):
                sc.addItem(it)
                self._marks.append(it)

    def wheelEvent(self, ev):
        f = 1.25 if ev.angleDelta().y() > 0 else 0.8
        self.scale(f, f)

    def mousePressEvent(self, ev):
        if ev.button() in (Qt.RightButton, Qt.MiddleButton):
            self._pan = ev.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return
        if ev.button() == Qt.LeftButton and self._pix is not None:
            p = self.mapToScene(ev.pos())
            self.clicked.emit(p.x(), p.y(), bool(ev.modifiers() & Qt.ShiftModifier))
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._pan is not None:
            d = ev.pos() - self._pan
            self._pan = ev.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._pan is not None:
            self._pan = None
            self.unsetCursor()
            return
        super().mouseReleaseEvent(ev)


def pattern_thumbnail(mask, centres, width=320) -> QPixmap:
    h, w = mask.shape
    sc = width / w
    img = to_qimage(mask.astype(float) * 255, 0, 100).scaled(
        int(w * sc), int(h * sc), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    pm = QPixmap(img.size())
    pm.fill(QColor("#222"))
    p = QPainter(pm)
    p.drawImage(0, 0, img)
    p.setPen(QPen(QColor("#555")))
    p.drawRect(0, 0, pm.width() - 1, pm.height() - 1)
    p.setPen(QColor("#f1c40f"))
    f = QFont()
    f.setBold(True)
    p.setFont(f)
    for i, (x, y) in enumerate(centres):
        p.drawText(QPointF(x * sc + 9, y * sc - 6), str(i + 1))
    p.end()
    return pm


class CalibrationPanel(QWidget):
    calibration_saved = pyqtSignal()
    dmd_shown = pyqtSignal(str)          # what we put on the DMD, for the status column

    def __init__(self, settings, manager, parent=None):
        super().__init__(parent)
        self.s = settings
        self.mgr = manager
        self.img = None
        self.img_name = ""
        self.cam_frame = dict((settings.dmd_calibration or {}).get("camera_frame") or {})
        self.result = None
        self._history = []          # clicked spot indices, for Undo
        self._build()
        self.mgr.state_changed.connect(self._state_changed)
        self._new_pattern()
        self._show_saved()
        self._state_changed("dmd")

    # ------------------------------------------------------------ UI
    def _build(self):
        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        self.responsive = split
        root.addWidget(split)

        left = QWidget()
        lv = QVBoxLayout(left)

        g = QGroupBox("1 · Project the spot pattern")
        f = QFormLayout(g)
        self.grid_n = ispin(3, 2, 6)
        self.margin = dspin(20, 2, 45, 0, 5, "% border")
        self.half = ispin(8, 1, 60)
        self.half.setSuffix(" mirrors (half-width)")
        for w in (self.grid_n, self.margin, self.half):
            w.valueChanged.connect(self._new_pattern)
        f.addRow("Grid", self.grid_n)
        f.addRow("Extent", self.margin)
        f.addRow("Spot size", self.half)
        self.thumb = QLabel()
        f.addRow(self.thumb)
        lbl = QLabel("Spot 1 is the largest square and spot 2 the medium one, so the "
                     "camera image shows any rotation or mirror flip.")
        lbl.setWordWrap(True)
        f.addRow(lbl)
        h = QHBoxLayout()
        self.show_btn = QPushButton("Show pattern on DMD")
        self.show_btn.clicked.connect(self.show_pattern)
        self.blank_btn = QPushButton("Blank DMD")
        self.blank_btn.clicked.connect(self.blank)
        h.addWidget(self.show_btn)
        h.addWidget(self.blank_btn)
        f.addRow(h)
        lv.addWidget(g)

        g = QGroupBox("2 · Camera image of the pattern")
        f = QFormLayout(g)
        lbl = QLabel("Image the pattern on a flat fluorescent sample (e.g. a dye-coated "
                     "slide) and save it as TIFF. Its binning is read from the image "
                     "metadata; images you draw ROIs on may use a different binning.")
        lbl.setWordWrap(True)
        f.addRow(lbl)
        h = QHBoxLayout()
        b = QPushButton("Load image…")
        b.clicked.connect(self.load_image)
        h.addWidget(b)
        b = QPushButton("Practice image (simulated)")
        b.setToolTip("Make a synthetic camera image of the pattern to try the procedure")
        b.clicked.connect(self.practice_image)
        h.addWidget(b)
        f.addRow(h)
        self.img_lbl = QLabel("no image")
        self.img_lbl.setWordWrap(True)
        f.addRow(self.img_lbl)
        self.bin_spin = ispin(int(self.cam_frame.get("binning", 0) or 0), 0, 16)
        self.bin_spin.setSpecialValueText("unknown")
        self.bin_spin.setPrefix("")
        self.bin_spin.setToolTip(
            "Camera binning of the calibration image (from its metadata; set it by hand if "
            "the file has none). ROIs drawn on images with another binning are rescaled.\n"
            "With no image loaded this edits the saved calibration.")
        self.bin_spin.valueChanged.connect(self._binning_changed)
        f.addRow("Camera binning", self.bin_spin)
        lv.addWidget(g)

        g = QGroupBox("3 · Mark the spots")
        f = QFormLayout(g)
        self.prompt = QLabel()
        self.prompt.setWordWrap(True)
        f.addRow(self.prompt)
        self.radius = ispin(15, 3, 300)
        self.radius.setSuffix(" camera px")
        self.radius.setToolTip("How far from your click to look for the spot centre")
        f.addRow("Search radius", self.radius)
        h = QHBoxLayout()
        for text, fn in (("Undo", self.undo), ("Clear marks", self.clear_marks),
                         ("Fit view", lambda: self.view.fit())):
            b = QPushButton(text)
            b.clicked.connect(fn)
            h.addWidget(b)
        f.addRow(h)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Spot", "DMD x", "DMD y", "Camera x",
                                              "Camera y", "Error", "How"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(170)
        f.addRow(self.table)
        lv.addWidget(g)

        g = QGroupBox("4 · Fit, save and check")
        f = QFormLayout(g)
        self.model = QComboBox()
        self.model.addItem("Affine (≥3 spots): shift, rotation, scale, shear, flip", "affine")
        self.model.addItem("Projective (≥4 spots): also corrects tilt / keystone",
                           "projective")
        self.model.currentIndexChanged.connect(self._refit)
        f.addRow("Model", self.model)
        self.fit_lbl = QLabel("—")
        self.fit_lbl.setWordWrap(True)
        f.addRow(self.fit_lbl)
        h = QHBoxLayout()
        self.save_btn = QPushButton("Save calibration")
        self.save_btn.clicked.connect(self.save)
        b = QPushButton("Remove saved calibration")
        b.clicked.connect(self.remove)
        h.addWidget(self.save_btn)
        h.addWidget(b)
        f.addRow(h)
        self.test_chk = QCheckBox("Test mode: a click on the image projects a spot\n"
                                  "there through the saved calibration")
        self.test_chk.toggled.connect(lambda _: self._update_prompt())
        f.addRow(self.test_chk)
        self.saved_lbl = QLabel()
        self.saved_lbl.setWordWrap(True)
        f.addRow(self.saved_lbl)
        lv.addWidget(g)
        lv.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(left)
        scroll.setMinimumWidth(left.minimumSizeHint().width() + 20)
        split.addWidget(scroll)

        right = QWidget()
        rv = QVBoxLayout(right)
        self.view = ImageView()
        self.view.clicked.connect(self.on_click)
        rv.addWidget(self.view, 1)
        hint = QLabel("Left click: mark a spot (Shift+click: place exactly, no centroid) · "
                      "wheel: zoom · right-drag: pan")
        hint.setWordWrap(True)
        rv.addWidget(hint)
        split.addWidget(right)
        split.setSizes([480, 800])

    # ------------------------------------------------------------ state
    def dmd_size(self):
        d = self.mgr.dev("dmd")
        return (d.width, d.height) if d is not None else (1280, 800)

    def _state_changed(self, name):
        if name != "dmd":
            return
        on = self.mgr.is_connected("dmd")
        self.show_btn.setEnabled(on)
        self.blank_btn.setEnabled(on)
        if on and self.dmd_size() != self._mask.shape[::-1]:
            self._new_pattern()

    def set_locked(self, locked):
        on = self.mgr.is_connected("dmd") and not locked
        self.show_btn.setEnabled(on)
        self.blank_btn.setEnabled(on)
        self.test_chk.setEnabled(not locked)
        if locked:
            self.test_chk.setChecked(False)

    def _new_pattern(self):
        w, h = self.dmd_size()
        self._mask, centres = cal.pattern(w, h, self.grid_n.value(),
                                          self.margin.value() / 100.0, self.half.value())
        self.spots = cal.Spots(centres)
        self._history = []
        self.result = None
        self.thumb.setPixmap(pattern_thumbnail(self._mask, centres))
        self._update()

    def _order(self):
        """Spots the user clicks first: 1, 2 and the one below 1."""
        return [0, 1, cal.neighbour_below(self.grid_n.value())]

    # ------------------------------------------------------------ DMD
    def show_pattern(self):
        mask = self._mask.copy()
        self.mgr.submit("dmd", lambda d: d.show_mask(mask),
                        lambda _: (self.img_lbl.setText(
                            "Pattern shown until Blank: acquire the camera image now."),
                            self.dmd_shown.emit("calibration pattern")),
                        lambda m: QMessageBox.warning(self, "DMD", m))

    def blank(self):
        dev = self.mgr.dev("dmd")
        if dev is not None:
            threading.Thread(target=dev.abort, daemon=True).start()
            self.dmd_shown.emit("blank")

    # ------------------------------------------------------------ image
    def load_image(self):
        p, _ = QFileDialog.getOpenFileName(self, "Camera image of the pattern", "",
                                           "Images (*.tif *.tiff *.png *.jpg *.npy);;All (*)")
        if not p:
            return
        try:
            img = cal.load_image(p)
        except Exception as exc:
            QMessageBox.warning(self, "Image", f"Could not read {p}:\n{exc}")
            return
        from ..imgmeta import read_camera_frame
        self.set_image(img, os.path.basename(p), read_camera_frame(p))

    def _binning_changed(self, v):
        if v:
            self.cam_frame["binning"] = v
        else:
            self.cam_frame.pop("binning", None)
        cal = self.s.dmd_calibration
        if self.img is None and cal and cal.get("matrix") is not None:
            cal["camera_frame"] = dict(self.cam_frame)   # describes the saved calibration
            self.s.save()
            self._show_saved()
            self.calibration_saved.emit()

    def practice_image(self):
        w, h = self.dmd_size()
        T = cal.example_dmd_to_cam(w, h, seed=None)
        self.set_image(cal.synthetic_image(self._mask, T, seed=None).astype(np.float32),
                       "simulated practice image")

    def set_image(self, img, name, frame=None):
        from ..imgmeta import describe
        self.img, self.img_name = img, name
        self.cam_frame = dict(frame or {})
        self.bin_spin.blockSignals(True)
        self.bin_spin.setValue(int(self.cam_frame.get("binning", 0) or 0))
        self.bin_spin.blockSignals(False)
        self.img_lbl.setText(f"{name}: {img.shape[1]}×{img.shape[0]} px, "
                             f"{img.min():.0f}…{img.max():.0f}, "
                             f"{describe(self.cam_frame) if frame else 'no camera metadata'}")
        self.view.set_image(to_qimage(img))
        self.spots = cal.Spots(self.spots.dmd)
        self._history = []
        self.result = None
        self._update()

    # ------------------------------------------------------------ marking
    def on_click(self, x, y, exact):
        if self.test_chk.isChecked():
            self._test_spot(x, y)
            return
        if self.img is None:
            return
        missing = [i for i in self._order() if i not in self.spots.cam]
        if missing:
            idx = missing[0]
        else:   # correcting: the spot whose predicted / found position is nearest
            pred = self._predicted()
            idx = int(np.argmin(np.hypot(pred[:, 0] - x, pred[:, 1] - y)))
        if exact:
            pos = (x, y)
        else:
            got = cal.refine_spot(self.img, x, y, self.radius.value())
            if got is None:
                self.prompt.setText(self._prompt_text() + "<br><span style='color:#c0392b'>"
                                    "No clear spot near that click: click on a spot, raise "
                                    "the search radius, or Shift+click.</span>")
                return
            pos = got[:2]
        self.spots.cam[idx] = pos
        self.spots.source[idx] = "clicked" if not exact else "placed"
        self._history.append(idx)
        if len([i for i in self._order() if i in self.spots.cam]) == 3:
            cal.locate_all(self.img, self.spots, self.radius.value())
        self._update()

    def undo(self):
        if self._history:
            idx = self._history.pop()
            self.spots.cam.pop(idx, None)
            self.spots.source.pop(idx, None)
            if any(i not in self.spots.cam for i in self._order()):
                for i in [i for i, s in self.spots.source.items() if s == "auto"]:
                    self.spots.cam.pop(i)
                    self.spots.source.pop(i)
            self._update()

    def clear_marks(self):
        self.spots = cal.Spots(self.spots.dmd)
        self._history = []
        self._update()

    def _predicted(self):
        """Camera position of every spot: found ones as found, others from a fit."""
        idx, camp, dmdp = self.spots.pairs()
        pred = np.full((len(self.spots.dmd), 2), np.nan)
        if len(idx) >= 3:
            try:
                pred = cal.apply(cal.fit(dmdp, camp, "affine"), self.spots.dmd)
            except ValueError:
                pass
        for i, p in self.spots.cam.items():
            pred[i] = p
        return np.nan_to_num(pred, nan=1e9)

    # ------------------------------------------------------------ fit
    def _refit(self):
        self.result = None
        model = self.model.currentData()
        n = len(self.spots.cam)
        if n >= cal.MODELS[model]:
            try:
                self.result = cal.calibrate(self.spots, model)
            except ValueError as exc:
                self.fit_lbl.setText(f"<span style='color:#c0392b'>{exc}</span>")
                return
            r = self.result
            d = cal.describe(r.matrix)
            worst = r.indices[int(np.argmax(r.residuals))] + 1
            ok = r.residuals.max() < 1.0
            col = "#27ae60" if ok else "#d35400"
            self.fit_lbl.setText(
                f"<b style='color:{col}'>RMS error {r.rms:.2f} mirrors</b>, worst "
                f"{r.residuals.max():.2f} (spot {worst}), {n} spots.<br>"
                f"{d['scale_x']:.3f} × {d['scale_y']:.3f} mirrors per camera px, rotation "
                f"{d['rotation_deg']:.1f}°{', mirrored' if d['mirrored'] else ''}"
                + ("" if ok else "<br>A spot with a large error may be mis-marked: "
                                 "click it again or Undo."))
        else:
            self.fit_lbl.setText(f"Need {cal.MODELS[model]} spots for this model "
                                 f"(have {n}).")
        self.save_btn.setEnabled(self.result is not None)

    def _prompt_text(self):
        if self.test_chk.isChecked():
            return ("<b>Test mode</b>: click a feature in the image (or watch the live "
                    "camera): a spot is projected where the calibration says it is.")
        if self.img is None:
            return "Load a camera image of the pattern (step 2)."
        n = self.grid_n.value()
        names = {0: "spot 1 (the <b>largest</b> square)",
                 1: "spot 2 (the <b>medium</b> square, next to spot 1)",
                 n: f"spot {n + 1} (the <b>other</b> spot next to spot 1)"}
        missing = [i for i in self._order() if i not in self.spots.cam]
        if missing:
            return f"Click {names[missing[0]]}."
        total = len(self.spots.dmd)
        lost = total - len(self.spots.cam)
        msg = f"Found {len(self.spots.cam)} of {total} spots."
        if lost:
            msg += (f" {lost} not found (dashed red, outside the image or too faint): "
                    "click near one to mark it, or fit without it.")
        return msg + " Click any spot to re-mark it."

    def _update_prompt(self):
        self.prompt.setText(self._prompt_text())

    def _update(self):
        self._refit()
        self._update_prompt()
        # table
        res = {}
        if self.result is not None:
            res = dict(zip(self.result.indices, self.result.residuals))
        self.table.setRowCount(len(self.spots.dmd))
        for i, (dx, dy) in enumerate(self.spots.dmd):
            cam = self.spots.cam.get(i)
            vals = [str(i + 1), f"{dx:.1f}", f"{dy:.1f}",
                    f"{cam[0]:.2f}" if cam else "—", f"{cam[1]:.2f}" if cam else "—",
                    f"{res[i]:.2f}" if i in res else "", self.spots.source.get(i, "")]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c == 5 and i in res and res[i] >= 1.0:
                    it.setForeground(QBrush(QColor("#d35400")))
                self.table.setItem(i, c, it)
        # markers
        marks = []
        have3 = all(i in self.spots.cam for i in self._order())
        pred = self._predicted() if have3 else None
        for i in range(len(self.spots.dmd)):
            if i in self.spots.cam:
                x, y = self.spots.cam[i]
                col = GREEN if self.spots.source.get(i) == "auto" else YELLOW
                marks.append((x, y, str(i + 1), col, False))
            elif pred is not None and pred[i][0] < 1e8:
                marks.append((pred[i][0], pred[i][1], str(i + 1), RED, True))
        self.view.set_marks(marks)

    # ------------------------------------------------------------ save / test
    def save(self):
        r = self.result
        if r is None:
            return
        w, h = self.dmd_size()
        self.s.dmd_calibration = {
            "matrix": r.matrix.tolist(), "model": r.model, "rms": r.rms,
            "max_error": float(r.residuals.max()), "n_spots": len(r.indices),
            "image": self.img_name,
            "image_size": f"{self.img.shape[1]}×{self.img.shape[0]}" if self.img is not None
            else "?",
            "dmd_size": f"{w}×{h}",
            "camera_frame": dict(self.cam_frame),
            "created": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "spots_dmd": [list(map(float, self.spots.dmd[i])) for i in r.indices],
            "spots_camera": [list(map(float, self.spots.cam[i])) for i in r.indices],
        }
        self.s.save()
        self._show_saved()
        self.calibration_saved.emit()

    def remove(self):
        if not self.s.dmd_calibration:
            return
        if QMessageBox.question(self, "Calibration", "Remove the saved camera → DMD "
                                "calibration?") != QMessageBox.Yes:
            return
        self.s.dmd_calibration = {}
        self.s.save()
        self._show_saved()
        self.calibration_saved.emit()

    def _show_saved(self):
        self.saved_lbl.setText("<b>Saved calibration in use:</b> "
                               + cal.summary_text(self.s.dmd_calibration))

    def _test_spot(self, x, y):
        M = cal.matrix_from_settings(self.s)
        if M is None:
            QMessageBox.information(self, "Test", "Save a calibration first.")
            return
        w, h = self.dmd_size()
        u, v = cal.apply(M, [(x, y)])[0]
        if not (0 <= u < w and 0 <= v < h):
            self.prompt.setText(f"That point maps to DMD ({u:.0f}, {v:.0f}), outside the "
                                "DMD.")
            return
        k = max(2, self.half.value() // 2)
        mask = np.zeros((h, w), np.uint8)
        mask[max(0, int(v) - k):int(v) + k + 1, max(0, int(u) - k):int(u) + k + 1] = 1
        self.prompt.setText(f"Camera ({x:.1f}, {y:.1f}) → DMD ({u:.1f}, {v:.1f}): spot "
                            "projected.")
        self.mgr.submit("dmd", lambda d: d.show_mask(mask),
                        lambda _: self.dmd_shown.emit("calibration test spot"))
