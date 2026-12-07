"""Camera image with the ROIs drawn on top in camera pixels. The ROIs of the active file
can be dragged (moved) and Ctrl+wheel-scaled to line them up with the image."""
from __future__ import annotations

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import QGraphicsItem, QGraphicsPolygonItem, QGraphicsSimpleTextItem

from .calibration_panel import ImageView

HELP = ("Drag ROIs to move them · Ctrl+wheel scales about the cursor · arrow keys nudge "
        "1 px (Shift: 10) · +/− scale 0.5 % · wheel zooms · right-drag pans")


class RoiAlignView(ImageView):
    """Moves/scales are reported, not applied: the owner updates the alignment and calls
    set_rois again."""
    moved = pyqtSignal(float, float)                 # dx, dy (camera px)
    scaled = pyqtSignal(float, float, float)         # factor, about x, y (camera px)
    picked = pyqtSignal(str, bool)                   # ROI name ("" = none), ctrl held

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setToolTip(HELP)
        self._polys: dict[str, QGraphicsPolygonItem] = {}
        self._active: set[str] = set()
        self._drag = None
        self._img_rect = QRectF()
        self.locked = False

    # -------------------------------------------------------------- content
    def set_image(self, qimg):
        sc = self.scene()
        if self._pix is not None:
            sc.removeItem(self._pix)
            self._pix = None
        self._img_rect = QRectF()
        if qimg is not None:
            self._pix = sc.addPixmap(QPixmap.fromImage(qimg))
            self._pix.setZValue(-1)
            self._img_rect = QRectF(0, 0, qimg.width(), qimg.height())
        self._update_rect()
        self.fit()

    def has_image(self):
        return self._pix is not None

    def _update_rect(self):
        r = QRectF(self._img_rect)
        for it in self._polys.values():
            r = r.united(it.sceneBoundingRect())
        if r.isEmpty():
            r = QRectF(0, 0, 1280, 800)
        m = 0.05 * max(r.width(), r.height())
        self.scene().setSceneRect(r.adjusted(-m, -m, m, m))

    def fit(self):
        r = QRectF(self._img_rect)
        for n in self._active:                       # image plus the ROIs being aligned
            r = r.united(self._polys[n].sceneBoundingRect()) if n in self._polys else r
        if r.isEmpty():
            r = self.scene().sceneRect()
        self.fitInView(r, Qt.KeepAspectRatio)

    def set_rois(self, rois, active, selected=()):
        """rois: list of (name, (N,2) camera points, QColor, checked). `active` = names
        of the file being aligned (bright, draggable); the others are dimmed."""
        sc = self.scene()
        for it in self._polys.values():
            sc.removeItem(it)
        self._polys, self._active = {}, set(active)
        selected = set(selected)
        f = QFont()
        f.setBold(True)
        for name, pts, color, checked in rois:
            act, sel = name in self._active, name in selected
            c = QColor(color)
            if not act:
                c.setAlpha(110)
            it = QGraphicsPolygonItem(QPolygonF([QPointF(x, y) for x, y in pts]))
            pen = QPen(QColor("white") if sel else c, 3 if sel else (2 if act else 1))
            pen.setCosmetic(True)
            if not checked:
                pen.setStyle(Qt.DashLine)
            it.setPen(pen)
            fill = QColor(c)
            fill.setAlpha(45 if sel else (12 if act else 0))   # keep the image visible
            it.setBrush(QBrush(fill))
            it.setZValue(2 if act else 1)
            it.setData(0, name)
            if act:
                t = QGraphicsSimpleTextItem(name, it)
                t.setBrush(QBrush(QColor("white") if sel else c))
                t.setFont(f)
                t.setFlag(QGraphicsItem.ItemIgnoresTransformations)
                t.setPos(float(pts[:, 0].max()), float(pts[:, 1].min()))
            sc.addItem(it)
            self._polys[name] = it
        self._update_rect()

    # -------------------------------------------------------------- mouse / keys
    def _roi_at(self, pos):
        hits = []
        for it in self.items(pos):
            while it.parentItem() is not None:
                it = it.parentItem()
            name = it.data(0)
            if name in self._polys:
                hits.append(name)
        act = [n for n in hits if n in self._active]
        return (act or hits or [None])[0]

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self.setFocus()
            name = self._roi_at(ev.pos())
            self.picked.emit(name or "", bool(ev.modifiers() & Qt.ControlModifier))
            if name in self._active and not self.locked:
                self._drag = self.mapToScene(ev.pos())
                self.setCursor(Qt.ClosedHandCursor)
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._drag is not None:
            d = self.mapToScene(ev.pos()) - self._drag
            for n in self._active:
                if n in self._polys:
                    self._polys[n].setPos(d)
            return
        if self._pan is None:
            if self._roi_at(ev.pos()) in self._active and not self.locked:
                self.setCursor(Qt.OpenHandCursor)
            else:
                self.unsetCursor()
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._drag is not None and ev.button() == Qt.LeftButton:
            d = self.mapToScene(ev.pos()) - self._drag
            self._drag = None
            self.unsetCursor()
            dx, dy = round(d.x(), 1), round(d.y(), 1)
            if dx or dy:
                self.moved.emit(dx, dy)            # owner rebuilds the items
            else:
                for it in self._polys.values():
                    it.setPos(0, 0)
            return
        super().mouseReleaseEvent(ev)

    def wheelEvent(self, ev):
        if ev.modifiers() & Qt.ControlModifier:
            if not self.locked and self._active:
                p = self.mapToScene(ev.pos())
                k = 1.01 if ev.angleDelta().y() > 0 else 1 / 1.01
                if ev.modifiers() & Qt.ShiftModifier:
                    k = k ** 0.2                    # fine
                self.scaled.emit(k, p.x(), p.y())
            return
        super().wheelEvent(ev)

    def keyPressEvent(self, ev):
        if self.locked:
            return super().keyPressEvent(ev)
        step = 10.0 if ev.modifiers() & Qt.ShiftModifier else 1.0
        d = {Qt.Key_Left: (-step, 0), Qt.Key_Right: (step, 0),
             Qt.Key_Up: (0, -step), Qt.Key_Down: (0, step)}.get(ev.key())
        if d is not None:
            self.moved.emit(*d)
            return
        k = {Qt.Key_Plus: 1.005, Qt.Key_Equal: 1.005, Qt.Key_Minus: 1 / 1.005}.get(ev.key())
        if k is not None:
            r = self._active_rect()
            if r is not None:
                self.scaled.emit(k, r.center().x(), r.center().y())
            return
        super().keyPressEvent(ev)

    def _active_rect(self):
        r = None
        for n in self._active:
            if n in self._polys:
                b = self._polys[n].sceneBoundingRect()
                r = b if r is None else r.united(b)
        return r
