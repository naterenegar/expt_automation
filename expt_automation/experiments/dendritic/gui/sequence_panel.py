"""Sequences tab: edit when each ROI is exposed, as digital waveforms.

Mouse (waveform area):
  * drag a pulse or track: moves the track's pulses in time; Shift/Ctrl+click selects
    several tracks, which then move together
  * drag a pulse edge: changes that edge (the cursor turns into ↔)
  * a dark stretch of a track shows + under the mouse: click to add a pulse there
    (Shift/Ctrl+click selects the track instead)
  * right-click: menu (constrain an edge, delete a pulse / track, ...)
  * wheel: zoom time · Shift+wheel: scroll time · right/middle-drag: pan
Edges either coincide or are at least the minimum dT apart; stretches shorter than
that (from constraints or sweeps) are shaded red and block a run.
"""
from __future__ import annotations

import json
import math

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QKeySequence, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog,
                             QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog,
                             QLabel, QMenu, QMessageBox, QPushButton, QShortcut, QSplitter,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from expt_automation.hardware.mosaic import FRAME_MEMORY_LIMIT, SequenceEvent
from expt_automation.roi import format_roi_set, parse_roi_set
from ..sequence import (FALL, RISE, ConstraintError, Sequence, compile_sequences,
                        legal_shift)
from expt_automation.gui.common import dspin
from expt_automation.gui.dmd_panel import roi_color

LABEL_W, RULER_H, ROW_H, PAD = 130, 26, 38, 8
EDGE_PX = 5          # how close to an edge counts as "on the edge"
MAGNET_PX = 7        # edges snap to other edges this close
DMD_FLOOR_MS = 0.1   # minimum dT is at least this


def nice_step(raw: float) -> float:
    """1, 2 or 5 × 10^n, at least raw."""
    if raw <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if m * e >= raw:
            return m * e
    return 10 * e


class WaveformView(QWidget):
    edited = pyqtSignal(dict)            # emitted after an edit, with the state *before* it
    selection_changed = pyqtSignal()
    status = pyqtSignal(str)
    constrain_requested = pyqtSignal(object, object)   # dst edge, src edge

    def __init__(self, parent=None):
        super().__init__(parent)
        self.seq: Sequence | None = None
        self.t0, self.k = -5.0, 8.0                  # ms at the left edge, px per ms
        self.selected: list[int] = []                # track ids
        self.sel_pulse: int | None = None
        self.min_dt = DMD_FLOOR_MS
        self.new_width = 10.0
        self.colors = lambda roi: QColor("#3498db")
        self.locked = False
        self._drag = None                            # dict describing the drag
        self._pan = None
        self._hover = None                           # (x, y)
        self._pick = None                            # edge waiting for its reference
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumHeight(RULER_H + 2 * ROW_H + 10)

    # ------------------------------------------------------------ geometry
    def x_of(self, t):
        return LABEL_W + (t - self.t0) * self.k

    def t_of(self, x):
        return self.t0 + (x - LABEL_W) / self.k

    def row_of(self, y):
        i = int((y - RULER_H) // ROW_H)
        return i if self.seq and 0 <= i < len(self.seq.tracks) and y >= RULER_H else None

    def row_top(self, i):
        return RULER_H + i * ROW_H

    def sizeHint(self):
        from PyQt5.QtCore import QSize
        n = len(self.seq.tracks) if self.seq else 2
        return QSize(700, RULER_H + max(n, 2) * ROW_H + 20)

    def set_sequence(self, seq, fit=True):
        self.seq = seq
        self.selected, self.sel_pulse, self._pick, self._drag = [], None, None, None
        self.updateGeometry()
        if fit:
            self.fit()
        self.update()
        self.selection_changed.emit()

    def fit(self):
        if self.seq is None:
            return
        a, b = self.seq.span()
        if b <= a:
            a, b = 0.0, max(50.0, 4 * self.new_width)
        w = max(50, self.width() - LABEL_W - 20)
        span = b - a
        self.k = w / (span * 1.2)
        self.t0 = a - 0.1 * span
        self.update()

    def snap_step(self):
        return max(0.01, nice_step(4 / self.k))

    def snap(self, t):
        st = self.snap_step()
        return round(round(t / st) * st, 6)

    # ------------------------------------------------------------ hit testing
    def hit(self, pos):
        """('label'|'edge'|'pulse'|'track', track, pulse, kind) or None."""
        if self.seq is None:
            return None
        i = self.row_of(pos.y())
        if i is None:
            return None
        tr = self.seq.tracks[i]
        if pos.x() < LABEL_W:
            return ("label", tr, None, None)
        best = None
        for p in tr.pulses:
            for kind, t in ((RISE, p.start), (FALL, p.end)):
                d = abs(self.x_of(t) - pos.x())
                if d <= EDGE_PX and (best is None or d < best[0]):
                    best = (d, p, kind)
        if best is not None:
            return ("edge", tr, best[1], best[2])
        t = self.t_of(pos.x())
        for p in tr.pulses:
            if p.start <= t <= p.end:
                return ("pulse", tr, p, None)
        return ("track", tr, None, None)

    # ------------------------------------------------------------ painting
    def paintEvent(self, _):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height()
        qp.fillRect(self.rect(), QColor("#1b1d21"))
        if self.seq is None:
            return
        tracks = self.seq.tracks
        # time grid and ruler
        step = nice_step(70 / self.k)
        t = math.floor(self.t_of(LABEL_W) / step) * step
        f = QFont()
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1))
        qp.setFont(f)
        while self.x_of(t) < W:
            x = self.x_of(t)
            if x >= LABEL_W:
                qp.setPen(QPen(QColor("#2c3038"), 1))
                qp.drawLine(int(x), RULER_H, int(x), H)
                qp.setPen(QColor("#aab"))
                qp.drawLine(int(x), RULER_H - 6, int(x), RULER_H)
                qp.drawText(int(x) + 3, RULER_H - 9, f"{t:g} ms")
            t += step
        # short stretches (below the minimum dT): red bands
        for a, b in self.seq.short_segments(self.min_dt):
            x0, x1 = self.x_of(a), self.x_of(b)
            qp.fillRect(QRectF(x0 - 1, RULER_H, max(2.0, x1 - x0) + 2, H - RULER_H),
                        QColor(231, 76, 60, 90))
        # rows
        for i, tr in enumerate(tracks):
            top = self.row_top(i)
            sel = tr.id in self.selected
            qp.fillRect(QRectF(0, top, W, ROW_H),
                        QColor("#262a31") if sel else QColor("#1f2227" if i % 2 else "#1b1d21"))
            col = QColor(self.colors(tr.roi))
            # label column
            qp.fillRect(QRectF(0, top, LABEL_W, ROW_H), QColor("#30343c" if sel else "#25282e"))
            qp.fillRect(QRectF(6, top + ROW_H / 2 - 5, 10, 10), col)
            fb = QFont(f)
            fb.setBold(sel)
            qp.setFont(fb)
            qp.setPen(QColor("white") if sel else QColor("#ccd"))
            qp.drawText(QRectF(22, top, LABEL_W - 26, ROW_H), Qt.AlignVCenter | Qt.AlignLeft,
                        f"ROI {tr.roi}")
            qp.setFont(f)
            # waveform
            hi, lo = top + PAD, top + ROW_H - PAD
            pts = [QPointF(LABEL_W, lo)]
            for p in sorted(tr.pulses, key=lambda q: q.start):
                xa, xb = self.x_of(p.start), self.x_of(p.end)
                pts += [QPointF(xa, lo), QPointF(xa, hi), QPointF(xb, hi), QPointF(xb, lo)]
                fill = QColor(col)
                fill.setAlpha(110 if p.id == self.sel_pulse else 55)
                qp.fillRect(QRectF(xa, hi, xb - xa, lo - hi), fill)
            pts.append(QPointF(W, lo))
            qp.setClipRect(QRectF(LABEL_W, top, W - LABEL_W, ROW_H))
            qp.setPen(QPen(col, 2.2 if sel else 1.6))
            qp.drawPolyline(QPolygonF(pts))
            for p in tr.pulses:                     # tied edges: small diamond marker
                for kind, t in ((RISE, p.start), (FALL, p.end)):
                    if self.seq.constraint_on((p.id, kind)):
                        x = self.x_of(t)
                        qp.setBrush(QBrush(QColor("#f1c40f")))
                        qp.setPen(Qt.NoPen)
                        qp.drawPolygon(QPolygonF([QPointF(x, hi - 5), QPointF(x + 4, hi - 1),
                                                  QPointF(x, hi + 3), QPointF(x - 4, hi - 1)]))
            # dark stretch under the mouse: "+" and a ghost of the new pulse
            slot = None
            if self._hover and self.row_of(self._hover[1]) == i and self._drag is None \
                    and self._hover[0] > LABEL_W and not self.locked \
                    and self._pick is None:
                h = self.hit(QPointF(*self._hover))
                if h and h[0] == "track":
                    slot = self.slot_for(tr, self.t_of(self._hover[0]))
            if slot is not None:
                xa = self.x_of(slot[0])
                ghost = QPen(col, 1.2, Qt.DashLine)
                qp.setPen(ghost)
                qp.setBrush(Qt.NoBrush)
                qp.drawRect(QRectF(xa, hi, slot[1] * self.k, lo - hi))
                qp.setPen(QPen(QColor("white"), 2))
                c = QPointF(self._hover[0], (hi + lo) / 2)
                qp.drawLine(c + QPointF(-5, 0), c + QPointF(5, 0))
                qp.drawLine(c + QPointF(0, -5), c + QPointF(0, 5))
            qp.setClipping(False)
        # constraints: dimension line on the dependent edge's row
        rows = {tr.id: i for i, tr in enumerate(tracks)}
        for c in self.seq.constraints:
            try:
                ti, si = rows[self.seq.track_of(c.dst[0]).id], rows[self.seq.track_of(c.src[0]).id]
            except KeyError:
                continue
            xd, xs = self.x_of(self.seq.edge_time(c.dst)), self.x_of(self.seq.edge_time(c.src))
            y = self.row_top(ti) + 4
            ys = self.row_top(si) + ROW_H / 2
            yel = QColor("#f1c40f")
            qp.setPen(QPen(yel, 1, Qt.DotLine))
            qp.drawLine(QPointF(xs, ys), QPointF(xs, y))
            qp.setPen(QPen(yel, 1.3))
            qp.drawLine(QPointF(xs, y), QPointF(xd, y))
            d = 1 if xd >= xs else -1
            qp.setBrush(QBrush(yel))
            qp.drawPolygon(QPolygonF([QPointF(xd, y), QPointF(xd - 6 * d, y - 3),
                                      QPointF(xd - 6 * d, y + 3)]))
            qp.setPen(yel)
            qp.drawText(QPointF(min(xs, xd) + 3, y + 12), f"{c.name} = {c.value:g} ms")
        # hover: time cursor; pick mode: highlight edges
        if self._hover and self._hover[0] > LABEL_W:
            x = self._hover[0]
            qp.setPen(QPen(QColor(255, 255, 255, 60), 1))
            qp.drawLine(int(x), RULER_H, int(x), H)
            label = f"{self.t_of(x):.2f} ms"
            r = QRectF(x + 2, 1, qp.fontMetrics().horizontalAdvance(label) + 6, RULER_H - 3)
            qp.fillRect(r, QColor("#3a3f48"))
            qp.setPen(QColor("white"))
            qp.drawText(r, Qt.AlignCenter, label)
        if self._pick is not None:
            qp.setPen(QPen(QColor("#f1c40f"), 2))
            for p in self.seq.pulses():
                for kind in (RISE, FALL):
                    if (p.id, kind) == tuple(self._pick):
                        continue
                    i = rows[self.seq.track_of(p.id).id]
                    x = self.x_of(self.seq.edge_time((p.id, kind)))
                    qp.drawEllipse(QPointF(x, self.row_top(i) + ROW_H / 2), 4, 4)
        if not tracks:
            qp.setPen(QColor("#889"))
            qp.drawText(QRectF(0, RULER_H, W, 2 * ROW_H), Qt.AlignCenter,
                        "Add ROI tracks with “Add track” above")

    # ------------------------------------------------------------ editing helpers
    def _begin(self):
        return self.seq.to_dict()

    def _commit(self, before):
        if before != self.seq.to_dict():
            self.edited.emit(before)
        self.update()

    def slot_for(self, tr, t):
        """(start, width) of a new pulse on track tr near time t, inside the dark stretch
        under t and at least min dT from the track's other pulses; None if it can't fit."""
        md = self.min_dt
        lo, hi = -math.inf, math.inf
        for p in tr.pulses:
            if p.start - 1e-9 <= t <= p.end + 1e-9:
                return None
            if p.end < t:
                lo = max(lo, p.end + md)
            else:
                hi = min(hi, p.start - md)
        if hi - lo < md - 1e-9:
            return None
        w = min(max(self.new_width, md), hi - lo)
        start = min(max(self.snap(t), lo), hi - w)
        shifted = start + legal_shift([start, start + w], self.seq.edge_times(), 0.0, md)
        if lo - 1e-9 <= shifted and shifted + w <= hi + 1e-9:
            start = shifted
        return start, w

    def add_pulse_at(self, tr, t):
        slot = self.slot_for(tr, t)
        if slot is None:
            return
        before = self._begin()
        p = self.seq.add_pulse(tr.id, *slot)
        self.sel_pulse = p.id
        self.selected = [tr.id]
        self._commit(before)
        self.selection_changed.emit()

    def _edge_drag_to(self, d, x):
        self.seq.restore(d["before"])
        edge = d["edge"]
        t0 = self.seq.edge_time(edge)
        t = self.t_of(x)
        others = self.seq.edge_times(exclude=[edge])
        near = [o for o in others if abs(self.x_of(o) - x) <= MAGNET_PX]
        t = min(near, key=lambda o: abs(o - t)) if near else self.snap(t)
        t = t0 + legal_shift([t0], others, t - t0, self.min_dt)
        # the pulse's own other edge: keep the width at least min dT
        p = self.seq.pulse(edge[0])
        if edge[1] == RISE:
            t = min(t, p.end - self.min_dt)
        else:
            t = max(t, p.start + self.min_dt)
        self.seq.drag_edge(edge, t)
        self.status.emit(f"{self.seq.edge_label(edge)} at {t:g} ms")

    def _move_to(self, d, x):
        self.seq.restore(d["before"])
        ids = [p.id for tid in d["tracks"] for p in self.seq.track(tid).pulses]
        moving = [self.seq.edge_time((pid, k)) for pid in ids for k in (RISE, FALL)]
        fixed = self.seq.edge_times(exclude=[(pid, k) for pid in ids for k in (RISE, FALL)])
        dt = self.t_of(x) - d["t"]
        near = None                                   # magnet: an edge onto another edge
        for m in moving:
            for f in fixed:
                gap = (f - (m + dt)) * self.k
                if abs(gap) <= MAGNET_PX and (near is None or abs(gap) < abs(near[0])):
                    near = (gap, f - m)
        dt = near[1] if near else self.snap(dt)
        dt = legal_shift(moving, fixed, dt, self.min_dt)
        self.seq.move_tracks(d["tracks"], dt)
        self.status.emit(f"moved {dt:+g} ms")

    # ------------------------------------------------------------ mouse
    def mousePressEvent(self, ev):
        self.setFocus()
        if self.seq is None:
            return
        if ev.button() in (Qt.RightButton, Qt.MiddleButton):
            self._pan = (ev.pos(), self.t0, ev.button(), False)
            return
        if ev.button() != Qt.LeftButton:
            return
        h = self.hit(ev.pos())
        if self._pick is not None:
            if h and h[0] == "edge" and (h[2].id, h[3]) != tuple(self._pick):
                self.constrain_requested.emit(self._pick, (h[2].id, h[3]))
            self._pick = None
            self.status.emit("")
            self.update()
            return
        if h is None:
            return
        kind, tr, p, edge = h
        mods = ev.modifiers()
        multi = bool(mods & (Qt.ShiftModifier | Qt.ControlModifier))
        add = kind == "track" and not multi and not self.locked \
            and self.slot_for(tr, self.t_of(ev.x())) is not None
        if kind == "label" or kind == "pulse" or kind == "track" and not add:
            if multi:
                if tr.id in self.selected:
                    self.selected.remove(tr.id)
                else:
                    self.selected.append(tr.id)
            elif tr.id not in self.selected:
                self.selected = [tr.id]
            self.sel_pulse = p.id if p else (self.sel_pulse if multi else None)
            self.selection_changed.emit()
            if not self.locked and kind != "label" and tr.id in self.selected:
                self._drag = {"kind": "move", "before": self._begin(),
                              "tracks": list(self.selected), "t": self.t_of(ev.x()),
                              "x": ev.x()}
                self.setCursor(Qt.ClosedHandCursor)
            self.update()
            return
        if self.locked:
            return
        if kind == "edge":
            self.sel_pulse = p.id
            if not multi:
                self.selected = [tr.id]
            self.selection_changed.emit()
            self._drag = {"kind": "edge", "before": self._begin(), "edge": (p.id, edge),
                          "x": ev.x()}
            return
        if add:                                     # the "+" on a dark stretch
            self.add_pulse_at(tr, self.t_of(ev.x()))

    def mouseMoveEvent(self, ev):
        self._hover = (ev.x(), ev.y())
        if self._pan is not None:
            start, t0, button, _ = self._pan
            dx = ev.x() - start.x()
            if abs(dx) > 3 or self._pan[3]:
                self._pan = (start, t0, button, True)
                self.t0 = t0 - dx / self.k
            self.update()
            return
        d = self._drag
        if d is not None:
            if abs(ev.x() - d["x"]) < 2 and not d.get("moved"):
                return
            d["moved"] = True
            (self._edge_drag_to if d["kind"] == "edge" else self._move_to)(d, ev.x())
            self.selection_changed.emit()
            self.update()
            return
        h = self.hit(ev.pos())
        if self._pick is not None:
            self.setCursor(Qt.PointingHandCursor if h and h[0] == "edge" else Qt.ArrowCursor)
        elif h and h[0] == "edge" and not self.locked:
            self.setCursor(Qt.SizeHorCursor)
        elif h and h[0] == "pulse" and not self.locked:
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
        self.update()

    def leaveEvent(self, _):
        self._hover = None
        self.update()

    def mouseReleaseEvent(self, ev):
        if self._pan is not None and ev.button() in (Qt.RightButton, Qt.MiddleButton):
            moved = self._pan[3]
            self._pan = None
            if not moved and ev.button() == Qt.RightButton:
                self._context_menu(ev.pos())
            return
        d, self._drag = self._drag, None
        self.setCursor(Qt.ArrowCursor)
        if d is not None and d.get("moved"):
            self._commit(d["before"])
            self.selection_changed.emit()

    def wheelEvent(self, ev):
        delta = ev.angleDelta().y() or ev.angleDelta().x()
        if not delta:
            return
        if ev.modifiers() & Qt.ShiftModifier:            # scroll in time
            self.t0 -= (delta / 120) * 60 / self.k
        else:                                            # zoom about the cursor
            t = self.t_of(ev.x())
            self.k = min(2000.0, max(0.002, self.k * (1.25 if delta > 0 else 0.8)))
            self.t0 = t - (ev.x() - LABEL_W) / self.k
        self.update()

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Escape and self._pick is not None:
            self._pick = None
            self.status.emit("")
            self.update()
            return
        if ev.key() in (Qt.Key_Delete, Qt.Key_Backspace) and not self.locked:
            if self.sel_pulse is not None:
                before = self._begin()
                self.seq.remove_pulse(self.sel_pulse)
                self.sel_pulse = None
                self._commit(before)
                self.selection_changed.emit()
            return
        super().keyPressEvent(ev)

    # ------------------------------------------------------------ menu
    def start_pick(self, edge):
        self._pick = tuple(edge)
        self.status.emit(f"Click the reference edge for {self.seq.edge_label(edge)} "
                         "(Esc cancels)")
        self.update()

    def _context_menu(self, pos):
        h = self.hit(pos)
        if h is None or self.locked:
            return
        kind, tr, p, edge = h
        m = QMenu(self)
        if kind == "edge":
            e = (p.id, edge)
            m.addAction(f"Constrain {self.seq.edge_label(e)} to another edge…",
                        lambda: self.start_pick(e))
            c = self.seq.constraint_on(e)
            if c is not None:
                m.addAction(f"Remove constraint {c.name}", lambda: self._remove_c(c.name))
            m.addSeparator()
        if p is not None:
            m.addAction("Constrain rising edge to…", lambda: self.start_pick((p.id, RISE)))
            m.addAction("Constrain falling edge to…", lambda: self.start_pick((p.id, FALL)))
            m.addAction("Delete pulse", lambda: self._delete_pulse(p.id))
            m.addSeparator()
        if kind in ("track", "label") and p is None:
            t = self.t_of(pos.x())
            if kind == "track":
                m.addAction("Add pulse here", lambda: self.add_pulse_at(tr, t))
        m.addAction(f"Remove track ROI {tr.roi}", lambda: self._remove_track(tr.id))
        m.exec_(self.mapToGlobal(pos))

    def _remove_c(self, name):
        before = self._begin()
        self.seq.remove_constraint(name)
        self._commit(before)
        self.selection_changed.emit()

    def _delete_pulse(self, pid):
        before = self._begin()
        self.seq.remove_pulse(pid)
        if self.sel_pulse == pid:
            self.sel_pulse = None
        self._commit(before)
        self.selection_changed.emit()

    def _remove_track(self, tid):
        before = self._begin()
        self.seq.remove_track(tid)
        self.selected = [t for t in self.selected if t != tid]
        self.sel_pulse = None
        self._commit(before)
        self.updateGeometry()
        self.selection_changed.emit()


class SequencePanel(QWidget):
    sequences_changed = pyqtSignal()

    def __init__(self, settings, manager, roi_provider, parent=None):
        super().__init__(parent)
        self.s, self.mgr, self.rp = settings, manager, roi_provider
        self.sequences: dict[str, Sequence] = {}
        for name, d in (settings.sequences or {}).items():
            try:
                self.sequences[name] = Sequence.from_dict({**d, "name": name})
            except Exception:
                pass
        if not self.sequences:
            self.sequences["seq1"] = Sequence("seq1")
        self._undo: list[tuple[str, dict]] = []
        self.locked = False             # the shown sequence is used by the running experiment
        self._running = False
        self._run_seqs: set = set()     # sequences the running experiment plays
        self._build()
        self._fill_combo(next(iter(self.sequences)))
        self.mgr.state_changed.connect(lambda n: n == "dmd" and self._update_min_dt())
        self._update_min_dt()

    # ------------------------------------------------------------ UI
    def _build(self):
        root = QVBoxLayout(self)
        h = QHBoxLayout()
        h.addWidget(QLabel("Sequence"))
        self.combo = QComboBox()
        self.combo.setMinimumContentsLength(12)
        self.combo.currentTextChanged.connect(self._select)
        h.addWidget(self.combo, 1)
        self.lock_btns = []
        for text, fn in (("New", self.new_seq), ("Duplicate", self.dup_seq),
                         ("Rename", self.rename_seq), ("Delete", self.delete_seq),
                         ("Import…", self.import_seq), ("Export…", self.export_seq)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            h.addWidget(b)
            if text in ("Rename", "Delete"):
                self.lock_btns.append(b)
        root.addLayout(h)

        g = QGridLayout()
        self.track_roi = QComboBox()
        self.track_roi.setEditable(True)
        self.track_roi.setMinimumContentsLength(8)
        self.track_roi.setToolTip("An ROI, or an ROI set (3-5,7) shown together on one track")
        add = self.add_btn = QPushButton("Add track")
        add.clicked.connect(self.add_track)
        self.track_roi.lineEdit().returnPressed.connect(self.add_track)
        rm = self.rm_btn = QPushButton("Remove tracks")
        rm.setToolTip("Remove the selected tracks")
        rm.clicked.connect(self.remove_tracks)
        fit = QPushButton("Fit")
        fit.clicked.connect(lambda: self.view.fit())
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.clicked.connect(self.undo)
        QShortcut(QKeySequence.Undo, self, self.undo, context=Qt.WidgetWithChildrenShortcut)
        self.width_spin = dspin(self.s.seq_pulse_ms, 0.01, 1e5, 2, 1, "ms")
        self.width_spin.setToolTip("Width of new pulses")
        self.width_spin.valueChanged.connect(self._width_changed)
        self.min_spin = dspin(self.s.seq_min_dt_ms, DMD_FLOOR_MS, 1e3, 2, 0.1, "ms")
        self.min_spin.setToolTip("Edges are either at the same time or at least this far "
                                 "apart (at least 0.1 ms and the DMD's shortest exposure)")
        self.min_spin.valueChanged.connect(self._min_changed)
        self.overlap_chk = QCheckBox("Overlap mode")
        self.overlap_chk.setChecked(bool(self.s.seq_overlap))
        self.overlap_chk.setToolTip(
            "DMD OverlapMode: no mirrors-off time between frames. One frame per combination "
            "of ROIs that are on, including 'all off' for the dark stretches.\n"
            "Off: dark stretches become the DMD's gap time (mirrors off between frames).")
        self.overlap_chk.toggled.connect(self._overlap_changed)
        self.play_btn = QPushButton("Play on DMD")
        self.play_btn.setToolTip("Upload this sequence and play it once (the LED is not "
                                 "switched: turn it on yourself to see it)")
        self.play_btn.clicked.connect(self.play)
        row = [QLabel("ROI"), self.track_roi, add, rm, fit, self.undo_btn]
        for j, w in enumerate(row):
            g.addWidget(w, 0, j)
        row2 = [QLabel("New pulse"), self.width_spin, QLabel("Min dT"), self.min_spin,
                self.overlap_chk, self.play_btn]
        for j, w in enumerate(row2):
            g.addWidget(w, 1, j)
        g.setColumnStretch(1, 1)
        root.addLayout(g)

        split = QSplitter(Qt.Vertical)
        self.view = WaveformView()
        self.view.colors = self._color
        self.view.new_width = self.width_spin.value()
        self.view.edited.connect(self._edited)
        self.view.selection_changed.connect(self._show_selection)
        self.view.status.connect(lambda m: self.hint.setText(m or self._default_hint()))
        self.view.constrain_requested.connect(self._constrain)
        split.addWidget(self.view)

        bottom = QWidget()
        bh = QHBoxLayout(bottom)
        bh.setContentsMargins(0, 0, 0, 0)
        pg = QGroupBox("Selected pulse")
        pf = QGridLayout(pg)
        self.p_lbl = QLabel("—")
        self.p_start = dspin(0, -1e6, 1e6, 2, 0.1, "ms")
        self.p_width = dspin(1, 0.01, 1e6, 2, 0.1, "ms")
        self.p_start.valueChanged.connect(self._pulse_spins)
        self.p_width.valueChanged.connect(self._pulse_spins)
        pf.addWidget(self.p_lbl, 0, 0, 1, 2)
        pf.addWidget(QLabel("Start"), 1, 0)
        pf.addWidget(self.p_start, 1, 1)
        pf.addWidget(QLabel("Width"), 2, 0)
        pf.addWidget(self.p_width, 2, 1)
        pf.setRowStretch(3, 1)
        bh.addWidget(pg)
        cg = QGroupBox("Constraints  (edge = reference + value)")
        cv = QVBoxLayout(cg)
        self.ctable = QTableWidget(0, 4)
        self.ctable.setHorizontalHeaderLabels(["Name", "Edge", "Reference", "Value (ms)"])
        self.ctable.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.ctable.verticalHeader().setVisible(False)
        self.ctable.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.ctable.itemChanged.connect(self._ctable_edited)
        cv.addWidget(self.ctable)
        h = QHBoxLayout()
        b = QPushButton("Remove constraint")
        b.clicked.connect(self._remove_selected_constraint)
        h.addWidget(b)
        h.addWidget(QLabel("Right-click an edge to constrain it; double-click a name or "
                           "value to edit. Experiments can sweep a constraint by name."), 1)
        cv.addLayout(h)
        bh.addWidget(cg, 1)
        split.addWidget(bottom)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        root.addWidget(split, 1)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        root.addWidget(self.hint)
        self.info = QLabel()
        self.info.setWordWrap(True)
        root.addWidget(self.info)

    def _default_hint(self):
        return ("Drag a pulse to move its track (Shift/Ctrl+click: several tracks) · drag an "
                "edge to change it · click + on any dark stretch of a track to add a pulse · "
                "right-click for constraints · wheel zooms, Shift+wheel scrolls")

    # ------------------------------------------------------------ helpers
    @property
    def seq(self) -> Sequence:
        return self.sequences[self.combo.currentText()]

    def _color(self, roi):
        names = list(self.rp.rois)
        try:
            first = parse_roi_set(roi, names)[0]
            return roi_color(names.index(first))
        except (ValueError, IndexError):
            return QColor("#888")

    def min_dt(self) -> float:
        return self.min_spin.value()

    def dmd_min_ms(self):
        d = self.mgr.dev("dmd")
        try:
            v = d.min_sequence_exposure_ms() if d is not None else None
        except Exception:
            v = None
        return v

    def _update_min_dt(self):
        floor = max(DMD_FLOOR_MS, self.dmd_min_ms() or 0)
        self.min_spin.setMinimum(floor)
        self.min_spin.setToolTip(
            "Edges are either at the same time or at least this far apart.\n"
            f"Lowest allowed: {floor:g} ms (0.1 ms"
            + (f", DMD minimum exposure {self.dmd_min_ms():g} ms" if self.dmd_min_ms() else
               "; the DMD's own minimum is read when it is connected") + ")")
        self.view.min_dt = self.min_spin.value()
        self._refresh()

    def _fill_combo(self, current):
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItems(list(self.sequences))
        self.combo.setCurrentText(current)
        self.combo.blockSignals(False)
        self._select(current)

    def _select(self, name):
        if name in self.sequences:
            self.view.set_sequence(self.sequences[name])
            self._apply_lock()

    def rois_updated(self):
        cur = self.track_roi.currentText()
        self.track_roi.clear()
        self.track_roi.addItems(list(self.rp.rois))
        self.track_roi.setCurrentText(cur)
        self._refresh()

    def _save(self):
        self.s.sequences = {n: q.to_dict() for n, q in self.sequences.items()}
        self.s.save()
        self.sequences_changed.emit()

    def _edited(self, before):
        self._undo.append((self.seq.name, before))
        del self._undo[:-200]
        self._save()
        self._refresh()

    def _refresh(self):
        if not hasattr(self, "info"):
            return
        self.view.updateGeometry()
        self.view.update()
        self._show_selection()
        self._fill_ctable()
        self.undo_btn.setEnabled(bool(self._undo) and not self.locked)
        sq = self.seq
        a, b = sq.span()
        nframes = len({tuple(on) for _, _, on in sq.segments()
                       if on or self.overlap_chk.isChecked()})
        problem = sq.check(self.min_dt()) if sq.pulses() else ""
        unknown = []
        for t in sq.tracks:
            try:
                parse_roi_set(t.roi, list(self.rp.rois))
            except ValueError:
                unknown.append(t.roi)
        text = (f"Length {b - a:g} ms · {len(sq.tracks)} track(s), {len(sq.pulses())} "
                f"pulse(s) · {nframes} DMD pattern(s), {len(sq.segments())} segment(s)")
        warn = []
        if problem:
            warn.append(problem)
        if unknown:
            warn.append("ROIs not loaded: " + ", ".join(unknown))
        self.info.setText(text + "".join(f"<br><span style='color:#c0392b'>{w}</span>"
                                         for w in warn))
        if not self.hint.text():
            self.hint.setText(self._default_hint())

    def _show_selection(self):
        sq, pid = self.seq, self.view.sel_pulse
        p = None
        if pid is not None:
            try:
                p = sq.pulse(pid)
            except KeyError:
                self.view.sel_pulse = None
        for w in (self.p_start, self.p_width):
            w.blockSignals(True)
            w.setEnabled(p is not None and not self.locked)
        if p is not None:
            self.p_lbl.setText(f"ROI {sq.track_of(p.id).roi}: {p.start:g} – {p.end:g} ms")
            self.p_start.setValue(p.start)
            self.p_width.setMinimum(self.min_dt())
            self.p_width.setValue(p.width)
        else:
            self.p_lbl.setText("Click a pulse to edit its timing")
        for w in (self.p_start, self.p_width):
            w.blockSignals(False)

    def _pulse_spins(self):
        pid = self.view.sel_pulse
        if pid is None:
            return
        before = self.seq.to_dict()
        self.seq.set_pulse(pid, self.p_start.value(), max(self.min_dt(), self.p_width.value()))
        self.view._commit(before)
        self._refresh()

    def _fill_ctable(self):
        t = self.ctable
        t.blockSignals(True)
        cons = self.seq.constraints
        t.setRowCount(len(cons))
        for i, c in enumerate(cons):
            cells = [c.name, self.seq.edge_label(c.dst), self.seq.edge_label(c.src),
                     f"{c.value:g}"]
            for j, text in enumerate(cells):
                it = QTableWidgetItem(text)
                it.setData(Qt.UserRole, c.name)
                if j in (1, 2) or self.locked:
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                t.setItem(i, j, it)
        t.blockSignals(False)

    def _ctable_edited(self, it):
        name, col = it.data(Qt.UserRole), it.column()
        before = self.seq.to_dict()
        try:
            if col == 0:
                self.seq.rename_constraint(name, it.text())
            elif col == 3:
                self.seq.set_value(name, float(it.text()))
        except (ValueError, ConstraintError) as exc:
            QMessageBox.warning(self, "Constraint", str(exc))
        self.view._commit(before)
        self._refresh()

    def _constrain(self, dst, src):
        before = self.seq.to_dict()
        try:
            c = self.seq.add_constraint(dst, src)
        except ConstraintError as exc:
            QMessageBox.warning(self, "Constraint", str(exc))
            return
        self.view._commit(before)
        self.hint.setText(f"{c.name}: {self.seq.edge_label(c.dst)} = "
                          f"{self.seq.edge_label(c.src)} + {c.value:g} ms (rename or change "
                          "the value in the table)")
        self._refresh()

    def _remove_selected_constraint(self):
        rows = sorted({i.row() for i in self.ctable.selectedIndexes()})
        if not rows or self.locked:
            return
        before = self.seq.to_dict()
        for r in rows:
            self.seq.remove_constraint(self.ctable.item(r, 0).data(Qt.UserRole))
        self.view._commit(before)
        self._refresh()

    # ------------------------------------------------------------ actions
    def same_track(self, spec):
        """The track that already shows exactly these ROIs, or None. Sets that only
        partly overlap are fine."""
        names = list(self.rp.rois)

        def members(s):
            try:
                return frozenset(parse_roi_set(s, names))
            except ValueError:
                return frozenset([s.strip()])
        want = members(spec)
        return next((t for t in self.seq.tracks if members(t.roi) == want), None)

    def add_track(self):
        spec = self.track_roi.currentText().strip()
        if not spec or self.locked:
            return
        try:
            spec = format_roi_set(parse_roi_set(spec, list(self.rp.rois)))
        except ValueError as exc:
            if QMessageBox.question(self, "Add track", f"{exc}.\nAdd it anyway?") \
                    != QMessageBox.Yes:
                return
        twin = self.same_track(spec)
        if twin is not None:
            QMessageBox.information(
                self, "Add track", f"ROI {spec} already has a track (ROI {twin.roi}). Add "
                "more pulses to it instead: click + on a dark stretch of that track.")
            return
        before = self.seq.to_dict()
        self.seq.add_track(spec)
        self.view._commit(before)
        self.view.updateGeometry()
        self._refresh()

    def remove_tracks(self):
        if not self.view.selected or self.locked:
            return
        before = self.seq.to_dict()
        for tid in list(self.view.selected):
            self.seq.remove_track(tid)
        self.view.selected, self.view.sel_pulse = [], None
        self.view._commit(before)
        self._refresh()

    def undo(self):
        if not self._undo or self.locked or self._undo[-1][0] in self._locked_names():
            return
        name, d = self._undo.pop()
        if name in self.sequences:
            self.sequences[name].restore(d)
            if self.combo.currentText() != name:
                self.combo.setCurrentText(name)
            self.view.set_sequence(self.sequences[name], fit=False)
        self._save()
        self._refresh()

    def _width_changed(self, v):
        self.view.new_width = v
        self.s.seq_pulse_ms = v
        self.s.save()

    def _min_changed(self, v):
        self.view.min_dt = v
        self.s.seq_min_dt_ms = v
        self.s.save()
        self._refresh()

    def _overlap_changed(self, on):
        self.s.seq_overlap = bool(on)
        self.s.save()
        self._refresh()
        self.sequences_changed.emit()

    @property
    def overlap(self) -> bool:
        return self.overlap_chk.isChecked()

    def _ask_name(self, title, start):
        name, ok = QInputDialog.getText(self, title, "Name:", text=start)
        name = name.strip()
        if not ok or not name:
            return None
        if name in self.sequences:
            QMessageBox.warning(self, title, f"There is already a sequence named {name}.")
            return None
        return name

    def _free(self, base):
        k = 1
        while f"{base}{k}" in self.sequences:
            k += 1
        return f"{base}{k}"

    def new_seq(self):
        name = self._ask_name("New sequence", self._free("seq"))
        if name:
            self.sequences[name] = Sequence(name)
            self._save()
            self._fill_combo(name)

    def dup_seq(self):
        name = self._ask_name("Duplicate sequence", self._free(self.seq.name + "_"))
        if name:
            q = self.seq.copy()
            q.name = name
            self.sequences[name] = q
            self._save()
            self._fill_combo(name)

    def rename_seq(self):
        if self.locked:
            return
        old = self.seq.name
        name = self._ask_name("Rename sequence", old)
        if name:
            self.sequences[old].name = name
            self.sequences = {(name if n == old else n): v for n, v in self.sequences.items()}
            self._undo = [(name if n == old else n, d) for n, d in self._undo]
            self._save()
            self._fill_combo(name)

    def delete_seq(self):
        if self.locked:
            return
        if QMessageBox.question(self, "Delete", f"Delete sequence {self.seq.name}?") \
                != QMessageBox.Yes:
            return
        del self.sequences[self.seq.name]
        if not self.sequences:
            self.sequences["seq1"] = Sequence("seq1")
        self._save()
        self._fill_combo(next(iter(self.sequences)))

    def export_seq(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export sequence", f"{self.seq.name}.json",
                                              "Sequence (*.json)")
        if path:
            with open(path, "w") as f:
                json.dump({"format": "dendritic_stim sequence v1", **self.seq.to_dict()}, f,
                          indent=1)

    def import_seq(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import sequence", "", "Sequence (*.json)")
        if not path:
            return
        try:
            with open(path) as f:
                q = Sequence.from_dict(json.load(f))
        except Exception as exc:
            QMessageBox.warning(self, "Import", f"{path}: {exc}")
            return
        name = q.name if q.name not in self.sequences else self._free(q.name + "_")
        q.name = name
        self.sequences[name] = q
        self._save()
        self._fill_combo(name)

    def set_locked(self, running, names=()):
        """During a run, the sequences it plays (names) can't be edited; the others can.
        The DMD and the run's settings (Play, overlap, minimum dT) are locked throughout."""
        self._running, self._run_seqs = bool(running), set(names) if running else set()
        for w in (self.play_btn, self.overlap_chk, self.min_spin):
            w.setEnabled(not running)
        self._apply_lock()

    def _locked_names(self):
        return self._run_seqs if self._running else set()

    def _apply_lock(self):
        locked = self.seq is not None and self.seq.name in self._locked_names()
        self.locked = self.view.locked = locked
        for w in [self.add_btn, self.rm_btn] + self.lock_btns:
            w.setEnabled(not locked)
        self._refresh()

    # ------------------------------------------------------------ DMD
    def compile_for_dmd(self, seq, width, height):
        names = list(self.rp.rois)

        def mask_for(on, sq):
            members: list = []
            for t in sq.tracks:
                if t.id in on:
                    members += [n for n in parse_roi_set(t.roi, names) if n not in members]
            if not members:
                return "", np.zeros((height, width), np.uint8)
            return format_roi_set(members), self.rp.mask_for(members)
        return compile_sequences([("play", seq)], mask_for, FRAME_MEMORY_LIMIT,
                                 self.overlap)

    def play(self):
        dmd = self.mgr.dev("dmd")
        if dmd is None:
            QMessageBox.information(self, "Play", "Connect (or simulate) the DMD first.")
            return
        problem = self.seq.check(self.min_dt())
        if problem:
            QMessageBox.warning(self, "Play", problem)
            return
        try:
            masks, events, _, _ = self.compile_for_dmd(self.seq, dmd.width, dmd.height)
        except (ValueError, ConstraintError) as exc:
            QMessageBox.warning(self, "Play", str(exc))
            return
        overlap = self.overlap

        def job(d):
            d.upload_frames(masks)
            d.upload_sequence([SequenceEvent(f, exposure_s=e / 1000, gap_s=g / 1000)
                               for f, e, g in events], overlap=overlap)
            d.run_sequence(0, len(events), 1, wait=False, overlap=overlap)
        self.mgr.submit("dmd", job,
                        lambda _: self.hint.setText(
                            f"Playing {self.seq.name}: {len(masks)} pattern(s), "
                            f"{len(events)} event(s), overlap {'on' if overlap else 'off'}"),
                        lambda msg: QMessageBox.warning(self, "Play", msg))
