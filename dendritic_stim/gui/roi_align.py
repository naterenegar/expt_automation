"""Camera image (or one plane of a z-stack) with the ROIs drawn on top in camera pixels.

Tools:
* select: click to select; drag moves. Dragging an ROI of an imported file moves the
  whole file, since all its ROIs share one alignment. A drawn ROI moves on its own.
  Ctrl+wheel scales the imported file being aligned.
* rect, ellipse: drag a box (Shift: square / circle).
* polygon: click the corners; double-click, Enter or a click on the first corner
  closes it. Backspace removes the last corner, and Esc cancels.
* freehand: draw a closed outline with the mouse held down.
* line: a freehand stroke, `line_width` camera px wide, stored as its outline.
"""
from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import (QBrush, QColor, QFont, QPainterPath, QPainterPathStroker, QPen,
                         QPixmap, QPolygonF, QTransform)
from PyQt5.QtWidgets import (QGraphicsItem, QGraphicsPathItem, QGraphicsPolygonItem,
                             QGraphicsSimpleTextItem)

from ..roi import ellipse_poly, rect_poly, simplify_path
from .calibration_panel import ImageView

HELP = {
    "select": "Click selects · drag moves (an imported file moves as a whole, a drawn ROI "
              "on its own) · Ctrl+wheel scales the file being aligned · arrow keys nudge",
    "rect": "Drag a rectangle · Shift: square",
    "ellipse": "Drag an ellipse · Shift: circle",
    "polygon": "Click the corners · right-click, double-click, Enter or a click on the first "
               "corner closes it · Backspace undoes a corner · Esc cancels",
    "freehand": "Hold the button and draw the outline; it closes when you let go "
                "(or right-click)",
    "line": "Hold the button and draw along the structure; the line gets the set width",
}
COMMON_HELP = ("wheel zooms · Shift+wheel or PgUp/PgDn changes the plane · right-drag pans · "
               "right-click finishes the ROI being drawn")


def stroke_outline(pts: np.ndarray, width: float) -> np.ndarray:
    """Outline polygon of a polyline drawn `width` wide (round caps and joins)."""
    path = QPainterPath(QPointF(*pts[0]))
    for x, y in pts[1:]:
        path.lineTo(x, y)
    st = QPainterPathStroker()
    st.setWidth(max(0.5, width))
    st.setCapStyle(Qt.RoundCap)
    st.setJoinStyle(Qt.RoundJoin)
    outline = st.createStroke(path).simplified()
    polys = outline.toFillPolygons()
    if not polys:
        return np.zeros((0, 2))
    best = max(polys, key=lambda p: p.boundingRect().width() * p.boundingRect().height())
    out = np.array([[p.x(), p.y()] for p in best])
    if len(out) > 1 and np.allclose(out[0], out[-1]):
        out = out[:-1]
    return out


class RoiAlignView(ImageView):
    """Moves/scales/drawings are reported, not applied: the owner updates the ROIs and
    calls set_rois again."""
    moved = pyqtSignal(list, float, float)           # ROI names, dx, dy (camera px)
    scaled = pyqtSignal(float, float, float)         # factor, about x, y (camera px)
    picked = pyqtSignal(str, bool)                   # ROI name ("" = none), ctrl held
    drawn = pyqtSignal(str, object)                  # shape, (N, 2) camera points
    z_step = pyqtSignal(int)                         # +1 / -1 plane
    tool_finished = pyqtSignal()                     # Esc with nothing being drawn

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self._polys: dict[str, QGraphicsPolygonItem] = {}
        self._active: set[str] = set()
        self._single: set[str] = set()              # drawn ROIs: move one by one
        self._selected: set[str] = set()
        self._drag = None                           # (start scene pos, names)
        self._img_rect = QRectF()
        self.locked = False
        self.tool = "select"
        self.line_width = 3.0
        self._draft = None                          # list of QPointF being drawn
        self._draft_item = None
        self._hover = None
        self._update_help()

    # -------------------------------------------------------------- content
    def set_image(self, qimg, keep_view=False, frame=(1.0, 0.0, 0.0)):
        """frame = (k, ox, oy): image pixels -> scene (calibration camera pixels),
        scene = image * k + (ox, oy). Set from the two images' binning and crop."""
        sc = self.scene()
        if self._pix is not None:
            sc.removeItem(self._pix)
            self._pix = None
        old = QRectF(self._img_rect)
        self._img_rect = QRectF()
        if qimg is not None:
            k, ox, oy = frame
            self._pix = sc.addPixmap(QPixmap.fromImage(qimg))
            self._pix.setZValue(-1)
            self._pix.setTransform(QTransform(k, 0, 0, k, ox, oy))
            self._img_rect = QRectF(ox, oy, qimg.width() * k, qimg.height() * k)
        self._update_rect()
        if not (keep_view and old == self._img_rect):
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
            if n in self._polys:
                r = r.united(self._polys[n].sceneBoundingRect())
        if r.isEmpty():
            r = self.scene().sceneRect()
        self.fitInView(r, Qt.KeepAspectRatio)

    def set_rois(self, rois, active, selected=(), single=()):
        """rois: list of (name, (N,2) camera points, QColor, checked).
        active: names of the imported file being aligned (bright, move together).
        single: names of drawn ROIs (bright, move one by one)."""
        sc = self.scene()
        for it in self._polys.values():
            sc.removeItem(it)
        self._polys = {}
        self._active, self._single, self._selected = set(active), set(single), set(selected)
        f = QFont()
        f.setBold(True)
        for name, pts, color, checked in rois:
            act = name in self._active or name in self._single
            sel = name in self._selected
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
            if act or sel:
                t = QGraphicsSimpleTextItem(name, it)
                t.setBrush(QBrush(QColor("white") if sel else c))
                t.setFont(f)
                t.setFlag(QGraphicsItem.ItemIgnoresTransformations)
                t.setPos(float(pts[:, 0].max()), float(pts[:, 1].min()))
            sc.addItem(it)
            self._polys[name] = it
        self._update_rect()

    # -------------------------------------------------------------- tools
    def set_tool(self, tool):
        self._cancel_draft()
        self.tool = tool
        self.setCursor(Qt.ArrowCursor if tool == "select" else Qt.CrossCursor)
        self._update_help()

    def _update_help(self):
        self.setToolTip(f"{HELP[self.tool]}\n{COMMON_HELP}")

    def _cancel_draft(self):
        if self._draft_item is not None:
            self.scene().removeItem(self._draft_item)
        self._draft, self._draft_item = None, None

    def _draw_draft(self, extra=None):
        pts = list(self._draft or [])
        if extra is not None:
            pts.append(extra)
        if self._draft_item is None:
            self._draft_item = QGraphicsPathItem()
            self._draft_item.setZValue(10)
            self.scene().addItem(self._draft_item)
        path = QPainterPath()
        shape = self._draft_shape(pts)
        if shape is not None and len(shape):
            path.addPolygon(QPolygonF([QPointF(x, y) for x, y in shape]))
            if self.tool not in ("polygon", "line"):
                path.closeSubpath()
        pen = QPen(QColor("#f1c40f"), 2, Qt.DashLine)
        pen.setCosmetic(True)
        self._draft_item.setPen(pen)
        fill = QColor("#f1c40f")
        fill.setAlpha(40 if self.tool in ("rect", "ellipse", "freehand") else 0)
        self._draft_item.setBrush(QBrush(fill))
        self._draft_item.setPath(path)

    def _box(self, pts, square):
        (x0, y0), (x1, y1) = (pts[0].x(), pts[0].y()), (pts[-1].x(), pts[-1].y())
        if square:
            d = max(abs(x1 - x0), abs(y1 - y0))
            x1, y1 = x0 + np.copysign(d, x1 - x0 or 1), y0 + np.copysign(d, y1 - y0 or 1)
        return x0, y0, x1, y1

    def _draft_shape(self, pts, square=None):
        if not pts:
            return None
        if square is None:
            from PyQt5.QtWidgets import QApplication
            square = bool(QApplication.keyboardModifiers() & Qt.ShiftModifier)
        if self.tool == "rect":
            return rect_poly(*self._box(pts, square)) if len(pts) > 1 else None
        if self.tool == "ellipse":
            return ellipse_poly(*self._box(pts, square)) if len(pts) > 1 else None
        if self.tool == "line" and len(pts) > 1:
            return stroke_outline(np.array([[p.x(), p.y()] for p in pts]), self.line_width)
        return np.array([[p.x(), p.y()] for p in pts])

    def _finish(self, square=False):
        pts = self._draft or []
        shape = self._draft_shape(pts, square)
        tool = self.tool
        self._cancel_draft()
        if shape is None:
            return
        if tool in ("freehand",):
            shape = simplify_path(shape)
        x, y = shape[:, 0], shape[:, 1]
        big = len(shape) >= 3 and (x.max() - x.min()) * (y.max() - y.min()) >= 1.0
        if big:
            self.drawn.emit({"rect": "rectangle", "line": "line"}.get(tool, tool), shape)

    def _near_first(self, pos):
        if not self._draft:
            return False
        p = self.mapFromScene(self._draft[0])
        return (p - pos).manhattanLength() <= 10

    # -------------------------------------------------------------- mouse / keys
    def _roi_at(self, pos):
        hits = []
        for it in self.items(pos):
            while it.parentItem() is not None:
                it = it.parentItem()
            name = it.data(0)
            if name in self._polys:
                hits.append(name)
        mine = [n for n in hits if n in self._active or n in self._single]
        return (mine or hits or [None])[0]

    def _move_names(self, name):
        if name in self._single:
            if name in self._selected:
                return [n for n in self._selected if n in self._single]
            return [name]
        if name in self._active:
            return list(self._active)
        return []

    def mousePressEvent(self, ev):
        if ev.button() == Qt.RightButton:
            self._rclick = ev.pos()               # a click (not a drag) finishes the ROI
        if ev.button() != Qt.LeftButton:
            return super().mousePressEvent(ev)
        self.setFocus()
        p = self.mapToScene(ev.pos())
        if self.tool == "select":
            name = self._roi_at(ev.pos())
            self.picked.emit(name or "", bool(ev.modifiers() & Qt.ControlModifier))
            names = self._move_names(name) if name else []
            if names and not self.locked:
                self._drag = (p, names)
                self.setCursor(Qt.ClosedHandCursor)
            return
        if self.locked:
            return
        if self.tool == "polygon":
            if self._draft and len(self._draft) >= 3 and self._near_first(ev.pos()):
                self._finish()
                return
            self._draft = (self._draft or []) + [p]
            self._draw_draft()
            return
        self._draft = [p]                          # rect / ellipse / freehand / line
        self._draw_draft()

    def mouseDoubleClickEvent(self, ev):
        if self.tool == "polygon" and self._draft:
            if len(self._draft) >= 2 and (self._draft[-1] - self._draft[-2]).manhattanLength() < 1e-6:
                self._draft.pop()                  # the double-click's second press
            if len(self._draft) >= 3:
                self._finish()
            return
        super().mouseDoubleClickEvent(ev)

    def mouseMoveEvent(self, ev):
        p = self.mapToScene(ev.pos())
        if self._drag is not None:
            d = p - self._drag[0]
            for n in self._drag[1]:
                if n in self._polys:
                    self._polys[n].setPos(d)
            return
        if self._draft is not None and self._pan is None:
            if self.tool == "polygon":
                self._draw_draft(extra=p)
            elif ev.buttons() & Qt.LeftButton:
                if self.tool in ("freehand", "line"):
                    self._draft.append(p)
                    self._draw_draft()
                else:
                    self._draw_draft(extra=p)
            return
        if self._pan is None and self.tool == "select":
            name = self._roi_at(ev.pos())
            if name and self._move_names(name) and not self.locked:
                self.setCursor(Qt.OpenHandCursor)
            else:
                self.setCursor(Qt.ArrowCursor)
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.RightButton:
            start, self._rclick = getattr(self, "_rclick", None), None
            super().mouseReleaseEvent(ev)          # ends a pan
            if start is not None and (ev.pos() - start).manhattanLength() <= 4:
                self._right_click()
            return
        if ev.button() == Qt.LeftButton and self._drag is not None:
            start, names = self._drag
            self._drag = None
            self.setCursor(Qt.ArrowCursor)
            d = self.mapToScene(ev.pos()) - start
            dx, dy = round(d.x(), 1), round(d.y(), 1)
            if dx or dy:
                self.moved.emit(names, dx, dy)     # owner rebuilds the items
            else:
                for it in self._polys.values():
                    it.setPos(0, 0)
            return
        if ev.button() == Qt.LeftButton and self._draft is not None \
                and self.tool in ("rect", "ellipse", "freehand", "line"):
            if self.tool in ("rect", "ellipse"):
                self._draft.append(self.mapToScene(ev.pos()))
            self._finish(square=bool(ev.modifiers() & Qt.ShiftModifier))
            return
        super().mouseReleaseEvent(ev)

    def _right_click(self):
        """Finish the ROI being drawn."""
        if self._draft is None or self.locked:
            return
        if self.tool == "polygon":
            if len(self._draft) >= 3:
                self._finish()
        elif self.tool in ("freehand", "line") and len(self._draft) >= 2:
            self._finish()

    def wheelEvent(self, ev):
        # Shift+wheel arrives as horizontal scrolling on some systems: use either axis
        delta = ev.angleDelta().y() or ev.angleDelta().x()
        if ev.modifiers() & Qt.ControlModifier:
            if not self.locked and self._active and self.tool == "select":
                p = self.mapToScene(ev.pos())
                k = 1.01 if delta > 0 else 1 / 1.01
                if ev.modifiers() & Qt.ShiftModifier:
                    k = k ** 0.2                    # fine
                self.scaled.emit(k, p.x(), p.y())
            return
        if ev.modifiers() & Qt.ShiftModifier:
            if delta:
                self.z_step.emit(-1 if delta > 0 else 1)
            return
        super().wheelEvent(ev)

    def keyPressEvent(self, ev):
        key = ev.key()
        if key in (Qt.Key_PageUp, Qt.Key_PageDown):
            self.z_step.emit(-1 if key == Qt.Key_PageUp else 1)
            return
        if self._draft is not None and self.tool == "polygon":
            if key in (Qt.Key_Return, Qt.Key_Enter):
                if len(self._draft) >= 3:
                    self._finish()
                return
            if key == Qt.Key_Backspace:
                self._draft.pop()
                if self._draft:
                    self._draw_draft()
                else:
                    self._cancel_draft()
                return
        if key == Qt.Key_Escape:
            if self._draft is not None:
                self._cancel_draft()
            else:
                self.tool_finished.emit()
            return
        if self.locked or self.tool != "select":
            return super().keyPressEvent(ev)
        step = 10.0 if ev.modifiers() & Qt.ShiftModifier else 1.0
        d = {Qt.Key_Left: (-step, 0), Qt.Key_Right: (step, 0),
             Qt.Key_Up: (0, -step), Qt.Key_Down: (0, step)}.get(key)
        if d is not None:
            sel = [n for n in self._selected if n in self._single]
            names = sel or list(self._active)
            if names:
                self.moved.emit(names, *d)
            return
        k = {Qt.Key_Plus: 1.005, Qt.Key_Equal: 1.005, Qt.Key_Minus: 1 / 1.005}.get(key)
        if k is not None:
            r = self._names_rect(self._active)
            if r is not None:
                self.scaled.emit(k, r.center().x(), r.center().y())
            return
        super().keyPressEvent(ev)

    def _names_rect(self, names):
        r = None
        for n in names:
            if n in self._polys:
                b = self._polys[n].sceneBoundingRect()
                r = b if r is None else r.united(b)
        return r
