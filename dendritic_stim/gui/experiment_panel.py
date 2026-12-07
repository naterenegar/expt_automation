from __future__ import annotations

import random
import time
from dataclasses import replace

from PyQt5.QtCore import QAbstractTableModel, QModelIndex, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog,
                             QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView,
                             QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar,
                             QPushButton, QSplitter, QStyledItemDelegate, QTableView,
                             QVBoxLayout, QWidget)

from ..experiment import (Condition, ExperimentRunner, TimingParams, condition_duration,
                          estimate_runtime, fmt_duration, generate_conditions,
                          load_conditions, parse_power_list, save_conditions)
from ..devices import LABELS
from ..hardware.coolled import lines_by_wavelength
from ..recording import RecordingControl
from ..roi import format_roi_set, parse_roi_set, to_dmd
from .common import dspin, ispin, start_worker

COLS = ["#", "ROI", "Wavelength", "Power (%)", "Trials", "Duration", "Status"]


class ConditionModel(QAbstractTableModel):
    changed = pyqtSignal()

    def __init__(self, timing_fn, roi_names_fn=lambda: []):
        super().__init__()
        self.conds: list[Condition] = []
        self.timing_fn = timing_fn
        self.roi_names_fn = roi_names_fn
        self.current = -1
        self.locked = False

    def rowCount(self, parent=QModelIndex()):
        return len(self.conds)

    def columnCount(self, parent=QModelIndex()):
        return len(COLS)

    def headerData(self, sec, orient, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orient == Qt.Horizontal:
            return COLS[sec]
        return None

    def data(self, idx, role=Qt.DisplayRole):
        c = self.conds[idx.row()]
        col = idx.column()
        if role in (Qt.DisplayRole, Qt.EditRole):
            if col == 0:
                return idx.row() + 1
            if col == 1:
                return c.label() if (c.seq and role == Qt.DisplayRole) else c.roi
            if col == 2:
                return c.wavelength if role == Qt.EditRole else f"{c.wavelength} nm"
            if col == 3:
                return c.power if role == Qt.EditRole else f"{c.power:g}"
            if col == 4:
                return c.ntrials
            if col == 5:
                return fmt_duration(condition_duration(c, self.timing_fn()))
            if col == 6:
                return "running…" if idx.row() == self.current else ("done" if c.done else "")
        if role == Qt.ForegroundRole and c.done:
            return QBrush(QColor("#999"))
        if role == Qt.ToolTipRole and col == 1 and c.seq:
            return f"Sequence {c.seq}, ROIs {c.roi}" + (f", {c.span_ms:g} ms" if c.span_ms
                                                        else "")
        if role == Qt.ToolTipRole and col == 1:
            try:
                n = parse_roi_set(c.roi, self.roi_names_fn())
                return f"{len(n)} ROI(s): {', '.join(n)}" if len(n) > 1 else None
            except ValueError as exc:
                return str(exc)
        if role == Qt.ForegroundRole and col == 1:
            try:
                parse_roi_set(c.roi, self.roi_names_fn())
            except ValueError:
                return QBrush(QColor("#c0392b"))
        if role == Qt.BackgroundRole:
            if idx.row() == self.current:
                return QBrush(QColor("#fff3b0"))
            if c.done:
                return QBrush(QColor("#eee"))
        if role == Qt.FontRole and idx.row() == self.current:
            f = QFont()
            f.setBold(True)
            return f
        return None

    def flags(self, idx):
        f = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        seq = self.conds[idx.row()].seq if idx.row() < len(self.conds) else ""
        if not self.locked and idx.column() in (2, 3, 4) or (
                not self.locked and idx.column() == 1 and not seq):
            f |= Qt.ItemIsEditable
        return f

    def setData(self, idx, val, role=Qt.EditRole):
        if role != Qt.EditRole:
            return False
        c = self.conds[idx.row()]
        try:
            if idx.column() == 1:
                text = str(val).strip()
                if not text:
                    return False
                try:            # "3,4,5" -> "3-5"; unknown ROIs are kept (RUN reports them)
                    text = format_roi_set(parse_roi_set(text, self.roi_names_fn()))
                except ValueError:
                    pass
                c.roi = text
            elif idx.column() == 2:
                c.wavelength = int(val)
            elif idx.column() == 3:
                c.power = max(0.0, min(100.0, round(float(val), 1)))
            elif idx.column() == 4:
                c.ntrials = max(1, int(val))
        except (TypeError, ValueError):
            return False
        self.dataChanged.emit(self.index(idx.row(), 0), self.index(idx.row(), len(COLS) - 1))
        self.changed.emit()
        return True

    # helpers
    def set_conditions(self, conds):
        self.beginResetModel()
        self.conds = list(conds)
        self.current = -1
        self.endResetModel()
        self.changed.emit()

    def refresh_row(self, r):
        if 0 <= r < len(self.conds):
            self.dataChanged.emit(self.index(r, 0), self.index(r, len(COLS) - 1))

    def refresh_all(self):
        if self.conds:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self.conds) - 1, len(COLS) - 1))


class ComboDelegate(QStyledItemDelegate):
    def __init__(self, options_fn, parent=None):
        super().__init__(parent)
        self.options_fn = options_fn

    def createEditor(self, parent, option, index):
        cb = QComboBox(parent)
        for text, data in self.options_fn():
            cb.addItem(text, data)
        return cb

    def setEditorData(self, editor, index):
        i = editor.findData(index.data(Qt.EditRole))
        editor.setCurrentIndex(max(i, 0))

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentData())


class RoiSetDelegate(ComboDelegate):
    """ROI cell: pick an ROI or type a set like 3-5,7-9."""

    def createEditor(self, parent, option, index):
        cb = super().createEditor(parent, option, index)
        cb.setEditable(True)
        cb.setInsertPolicy(QComboBox.NoInsert)
        cb.setToolTip("An ROI, or several stimulated together: 3-5,7-9")
        return cb

    def setEditorData(self, editor, index):
        editor.setEditText(str(index.data(Qt.EditRole)))

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentText())


class ExperimentPanel(QWidget):
    run_state_changed = pyqtSignal(bool)   # True while running
    status_changed = pyqtSignal(str)       # one-paragraph summary for the status column
    # DMD preview during a run: ROI outlines [(name, DMD vertices)] or None, and the
    # ROIs the current condition stimulates
    run_rois = pyqtSignal(object)
    active_rois = pyqtSignal(object)

    def __init__(self, settings, manager, roi_provider, recording=None, parent=None):
        super().__init__(parent)
        self.s = settings
        self.mgr = manager
        self.roi_provider = roi_provider   # the DmdPanel (rois, checked_names())
        self.recording = recording or RecordingControl()
        self.wavelengths = dict(settings.led_wavelengths)   # channel -> nm (internal)
        self.runner = None
        self._t_start = None
        self._trials_total = 0
        self._build()
        self.mgr.state_changed.connect(self._state_changed)
        self._state_changed("led")

    def _state_changed(self, name):
        if name != "led":
            return
        led = self.mgr.dev("led")
        if led is not None:
            wl = dict(getattr(led, "wavelengths", {}))
            if wl != self.wavelengths:
                self.wavelengths = wl
                self.s.led_wavelengths = wl     # remember for planning with the LED off
                self.s.save()
        self._rebuild_led_rows()
        self.model.refresh_all()

    def available_nm(self) -> list[int]:
        return sorted({nm for nm, _ch in lines_by_wavelength(self.wavelengths)})

    def _rebuild_led_rows(self):
        """One row per LED wavelength, ascending. Typed powers are kept per wavelength."""
        nms = self.available_nm()
        if nms == getattr(self, "_rows_nm", None):
            return
        self._rows_nm = nms
        self._store_gen_powers()
        grid = self.led_grid
        while grid.count():
            item = grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.led_use, self.led_powers = {}, {}
        grid.addWidget(QLabel("Use"), 0, 0)
        grid.addWidget(QLabel("Wavelength"), 0, 1)
        grid.addWidget(QLabel("Powers (%)  e.g. 1,3,5,10,20,40  or  5:5:40"), 0, 2)
        if not nms:
            grid.addWidget(QLabel("Connect the LED once (or simulate it) to list its "
                                  "wavelengths."), 1, 0, 1, 3)
        for r, nm in enumerate(nms, 1):
            text = self.s.gen_powers.get(str(nm), "")
            use, edit = QCheckBox(), QLineEdit(text)
            use.setChecked(bool(text))
            edit.textEdited.connect(lambda t, u=use: u.setChecked(bool(t.strip())))
            grid.addWidget(use, r, 0)
            grid.addWidget(QLabel(f"{nm} nm"), r, 1)
            grid.addWidget(edit, r, 2)
            self.led_use[nm], self.led_powers[nm] = use, edit

    def _store_gen_powers(self):
        for nm, edit in self.led_powers.items():
            text = edit.text().strip()
            if self.led_use[nm].isChecked() and text:
                self.s.gen_powers[str(nm)] = text
            else:
                self.s.gen_powers.pop(str(nm), None)
        self.s.save()

    # ---------- UI ----------
    def _build(self):
        root = QVBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        self.responsive = split          # stacks vertically in a narrow window
        root.addWidget(split, 1)

        # left: generation + timing
        left = QWidget()
        lv = QVBoxLayout(left)
        g = QGroupBox("Generate conditions")
        grid = QGridLayout(g)
        self.led_grid = QGridLayout()
        self.led_use, self.led_powers = {}, {}
        grid.addLayout(self.led_grid, 0, 0, 1, 3)
        r = 1
        self.gen_trials = ispin(10, 1, 100000)
        self.gen_order = QComboBox()
        self.gen_order.addItems(["Group by ROI (all powers per ROI)",
                                 "Group by power (all ROIs per power)", "Random"])
        self.gen_order.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLength)
        self.gen_order.setMinimumContentsLength(14)
        self.gen_roi_lbl = QLabel()
        self.gen_groups = QLineEdit(self.s.gen_roi_groups)
        self.gen_groups.setPlaceholderText("e.g. 3-5,7-9; 12; 1-2")
        self.gen_groups.setToolTip(
            "ROI sets, separated by ';'. Each set is one condition's ROI: its ROIs are "
            "stimulated together (masks OR'ed).\nWithin a set: names or ranges, separated "
            "by commas: 3-5,7-9 = ROIs 3, 4, 5, 7, 8, 9.\n"
            "Numbers find prefixed names too: 3-5 = D3, D4, D5.\n"
            "Empty: every checked ROI on its own.")
        self.gen_groups.textChanged.connect(self.rois_updated)
        self.gen_mode = QComboBox()
        self.gen_mode.addItems(["ROI sets (one DMD pulse per trial)",
                                "Sequence (Sequences tab, played once per trial)"])
        self.gen_mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLength)
        self.gen_mode.setMinimumContentsLength(14)
        self.gen_mode.currentIndexChanged.connect(self._mode_changed)
        self.gen_singles = QCheckBox("+ single ROIs")
        self.gen_singles.setChecked(self.s.gen_singles)
        self.gen_singles.setToolTip("Also make one condition for each ROI checked in the "
                                    "ROIs/DMD tab on its own, before the stimuli above")
        self.gen_singles.toggled.connect(self.rois_updated)
        mh = QHBoxLayout()
        mh.addWidget(self.gen_mode, 1)
        mh.addWidget(self.gen_singles)
        grid.addWidget(QLabel("Stimulus"), r, 0, 1, 2)
        grid.addLayout(mh, r, 2)
        r += 1
        self.groups_lbl = QLabel("ROI sets")
        grid.addWidget(self.groups_lbl, r, 0, 1, 2)
        grid.addWidget(self.gen_groups, r, 2)
        r += 1
        self.seq_row = QWidget()
        sh = QGridLayout(self.seq_row)
        sh.setContentsMargins(0, 0, 0, 0)
        self.gen_seq = QComboBox()
        self.gen_seq.currentTextChanged.connect(self._fill_sweep)
        self.gen_sweep = QComboBox()
        self.gen_sweep.setToolTip("Constraint to sweep (Sequences tab), or none")
        self.gen_sweep_vals = QLineEdit()
        self.gen_sweep_vals.setPlaceholderText("values in ms, e.g. 0,5,10,20 or 0:5:50")
        self.gen_sweep_vals.textChanged.connect(self.rois_updated)
        self.gen_sweep.currentIndexChanged.connect(self.rois_updated)
        sh.addWidget(QLabel("Sequence"), 0, 0)
        sh.addWidget(self.gen_seq, 0, 1)
        sh.addWidget(QLabel("Sweep"), 1, 0)
        sh.addWidget(self.gen_sweep, 1, 1)
        sh.addWidget(self.gen_sweep_vals, 2, 0, 1, 2)
        sh.setColumnStretch(1, 1)
        grid.addWidget(self.seq_row, r, 0, 1, 3)
        self.seq_row.setVisible(False)
        r += 1
        grid.addWidget(QLabel("Trials"), r, 0, 1, 2)
        grid.addWidget(self.gen_trials, r, 2)
        grid.addWidget(QLabel("Order"), r + 1, 0, 1, 2)
        grid.addWidget(self.gen_order, r + 1, 2)
        grid.addWidget(self.gen_roi_lbl, r + 2, 0, 1, 3)
        h = QHBoxLayout()
        b1, b2 = QPushButton("Generate (replace list)"), QPushButton("Append")
        b1.clicked.connect(lambda: self.generate(replace=True))
        b2.clicked.connect(lambda: self.generate(replace=False))
        h.addWidget(b1)
        h.addWidget(b2)
        grid.addLayout(h, r + 3, 0, 1, 3)
        lv.addWidget(g)
        self.gen_box = g

        g = QGroupBox("Trial timing")
        f = QFormLayout(g)
        s = self.s
        self.t_pulse = dspin(s.pulse_ms, 0.1, 60000, 1, 1, "ms")
        self.t_iti = dspin(s.iti_s, 0, 3600, 2, 0.5, "s")
        self.t_inter = dspin(s.inter_condition_s, 0, 3600, 2, 1, "s")
        self.t_settle = dspin(s.led_settle_s, 0, 60, 2, 0.1, "s")
        self.t_gate = QCheckBox("Switch LED on/off around every pulse")
        self.t_gate.setChecked(True)
        self.t_gate.setToolTip("Off: LED stays on for the whole condition and only the DMD "
                               "gates light (faster, but stray light from 'off' mirrors).")
        f.addRow("DMD pulse width", self.t_pulse)
        f.addRow("Inter-trial interval", self.t_iti)
        f.addRow("Pause between conditions", self.t_inter)
        f.addRow("LED settle time", self.t_settle)
        self.t_dmd = QCheckBox("Time trials on the DMD (one sequence per condition)")
        self.t_dmd.setChecked(s.dmd_timed)
        self.t_dmd.setToolTip(
            "On: each condition is uploaded as one DMD sequence (stimulus, then the "
            "inter-trial interval dark, looped once per trial), so the DMD's clock times "
            "every trial.\nThe LED is switched on once for the condition: no light reaches "
            "the sample while the DMD isn't exposing.\nOff: the PC starts each trial "
            "(a few ms of jitter, and a slow command can delay a trial).")
        f.addRow(self.t_dmd)
        f.addRow(self.t_gate)
        self.t_dmd.toggled.connect(lambda on: self.t_gate.setEnabled(not on))
        self.t_gate.setEnabled(not s.dmd_timed)
        self.t_dmd.toggled.connect(self._timing_changed)
        for w in (self.t_pulse, self.t_iti, self.t_inter, self.t_settle):
            w.valueChanged.connect(self._timing_changed)
        self.t_gate.toggled.connect(self._timing_changed)
        lv.addWidget(g)
        self.timing_box = g
        lv.addStretch()
        split.addWidget(left)

        # right: condition list
        right = QWidget()
        rv = QVBoxLayout(right)
        self.model = ConditionModel(self.timing, lambda: list(self.roi_provider.rois))
        self.model.changed.connect(self._update_estimate)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setItemDelegateForColumn(1, RoiSetDelegate(
            lambda: [(n, n) for n in self.roi_provider.rois], self.table))
        self.table.setItemDelegateForColumn(2, ComboDelegate(
            lambda: [(f"{nm} nm", nm) for nm in self.available_nm()],
            self.table))
        rv.addWidget(self.table, 1)

        h = QGridLayout()                 # two rows of buttons: fits narrow windows
        self.edit_btns = []
        for text, fn in (("Add", self.add_row), ("Duplicate", self.dup_rows),
                         ("Delete", self.del_rows), ("▲ Up", lambda: self.move_rows(-1)),
                         ("▼ Down", lambda: self.move_rows(1)), ("Shuffle", self.shuffle),
                         ("Reset 'done'", self.reset_done), ("Save…", self.save),
                         ("Load…", self.load)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            h.addWidget(b, len(self.edit_btns) // 5, len(self.edit_btns) % 5)
            self.edit_btns.append(b)
        rv.addLayout(h)
        self.estimate_lbl = QLabel()
        self.estimate_lbl.setStyleSheet("font-weight:bold;")
        rv.addWidget(self.estimate_lbl)
        split.addWidget(right)
        split.setSizes([420, 800])

        # bottom: run controls
        bottom = QHBoxLayout()
        self.run_btn = QPushButton("▶  RUN")
        self.run_btn.setStyleSheet("background:#27ae60;color:white;font-weight:bold;padding:8px;")
        self.run_btn.clicked.connect(self.run)
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.setEnabled(False)
        self.pause_btn.toggled.connect(self._pause)
        self.abort_btn = QPushButton("■  Abort")
        self.abort_btn.setStyleSheet("background:#c0392b;color:white;font-weight:bold;padding:8px;")
        self.abort_btn.setEnabled(False)
        self.abort_btn.clicked.connect(self.abort)
        self.progress = QProgressBar()
        self.progress.setFormat("%v / %m trials (%p%)")
        self.eta_lbl = QLabel("")
        bottom.addWidget(self.run_btn)
        bottom.addWidget(self.pause_btn)
        bottom.addWidget(self.abort_btn)
        bottom.addWidget(self.progress, 1)
        bottom.addWidget(self.eta_lbl)
        root.addLayout(bottom)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(130)
        root.addWidget(self.log_box)
        self._update_estimate()

    # ---------- planning ----------
    def timing(self) -> TimingParams:
        return TimingParams(self.t_pulse.value(), self.t_iti.value(), self.t_inter.value(),
                            self.t_settle.value(), self.t_gate.isChecked(),
                            self.recording.overhead_s, self.t_dmd.isChecked())

    def _timing_changed(self):
        s = self.s
        s.pulse_ms, s.iti_s = self.t_pulse.value(), self.t_iti.value()
        s.inter_condition_s, s.led_settle_s = self.t_inter.value(), self.t_settle.value()
        s.dmd_timed = self.t_dmd.isChecked()
        s.save()
        self.model.refresh_all()
        self._update_estimate()

    # ---------- sequences ----------
    def set_sequences(self, provider):
        """provider: the SequencePanel (.sequences, .overlap, .min_dt(), sequences_changed)"""
        self.seq_provider = provider
        provider.sequences_changed.connect(self._sequences_changed)
        self._sequences_changed()
        self._mode_changed()

    def _sequences_changed(self):
        p = getattr(self, "seq_provider", None)
        if p is None:
            return
        cur = self.gen_seq.currentText()
        self.gen_seq.blockSignals(True)
        self.gen_seq.clear()
        self.gen_seq.addItems(list(p.sequences))
        if cur in p.sequences:
            self.gen_seq.setCurrentText(cur)
        self.gen_seq.blockSignals(False)
        self._fill_sweep()
        for c in self.model.conds:                  # run-time estimates follow edits
            if c.seq in p.sequences:
                try:
                    c.span_ms = p.sequences[c.seq].with_values(c.sweep).duration_ms()
                except ValueError:
                    pass
        self.model.refresh_all()
        self._update_estimate()

    def _fill_sweep(self, *_):
        p = getattr(self, "seq_provider", None)
        cur = self.gen_sweep.currentData()
        self.gen_sweep.blockSignals(True)
        self.gen_sweep.clear()
        self.gen_sweep.addItem("(none: the sequence as drawn)", "")
        sq = p.sequences.get(self.gen_seq.currentText()) if p else None
        for c in (sq.constraints if sq else []):
            self.gen_sweep.addItem(f"{c.name}  ({sq.edge_label(c.dst)}, now {c.value:g} ms)",
                                   c.name)
        i = self.gen_sweep.findData(cur)
        self.gen_sweep.setCurrentIndex(max(i, 0))
        self.gen_sweep.blockSignals(False)
        self.rois_updated()

    def _mode_changed(self, *_):
        seq = self.gen_mode.currentIndex() == 1
        self.seq_row.setVisible(seq)
        self.gen_groups.setVisible(not seq)
        self.groups_lbl.setVisible(not seq)
        self.rois_updated()

    def sequence_stimuli(self) -> list[Condition]:
        """Templates for sequence conditions: one per sweep value. Raises ValueError."""
        p = getattr(self, "seq_provider", None)
        name = self.gen_seq.currentText()
        if p is None or name not in p.sequences:
            raise ValueError("Make a sequence in the Sequences tab first")
        sq = p.sequences[name]
        names = list(self.roi_provider.rois)
        union = sq.roi_union(lambda spec: parse_roi_set(spec, names))
        if not union:
            raise ValueError(f"Sequence {name} has no pulses")
        cname = self.gen_sweep.currentData()
        values = [None]
        if cname:
            values = parse_power_list(self.gen_sweep_vals.text())
            if not values:
                raise ValueError(f"Enter the values to sweep {cname} over")
        out = []
        for v in values:
            sweep = {} if v is None else {cname: v}
            resolved = sq.with_values(sweep)
            problem = resolved.check(p.min_dt())
            if problem:
                raise ValueError(problem + (f" with {cname} = {v:g} ms" if sweep else ""))
            out.append(Condition(format_roi_set(union), 0, 0, 0, seq=name, sweep=sweep,
                                 span_ms=resolved.duration_ms()))
        return out

    def roi_sets(self) -> list[str]:
        """The ROI field of generated conditions: the typed sets (canonical), or every
        checked ROI on its own. Raises ValueError for a bad set."""
        text = self.gen_groups.text().strip()
        if not text:
            return self.roi_provider.checked_names()
        names = list(self.roi_provider.rois)
        out = []
        for part in text.replace("\n", ";").split(";"):
            if part.strip():
                try:
                    out.append(format_roi_set(parse_roi_set(part, names)))
                except ValueError as exc:
                    raise ValueError(f"ROI set '{part.strip()}': {exc}") from None
        return out

    def stimuli(self) -> list:
        """Everything to generate conditions for: the single checked ROIs (if the box is
        ticked) and then the selected stimulus. Raises ValueError."""
        main = (self.sequence_stimuli() if self.gen_mode.currentIndex() == 1
                else self.roi_sets())
        if not self.gen_singles.isChecked():
            return main
        singles = [n for n in self.roi_provider.checked_names() if n not in main]
        return singles + main

    def _singles_note(self) -> str:
        if not self.gen_singles.isChecked():
            return ""
        return f" + {len(self.roi_provider.checked_names())} single ROI(s)"

    def rois_updated(self):
        if not hasattr(self, "gen_mode"):
            return
        if self.gen_mode.currentIndex() == 1:
            try:
                st = self.sequence_stimuli()
                self.gen_roi_lbl.setStyleSheet("")
                self.gen_roi_lbl.setText(f"{len(st)} stimulus/stimuli: "
                                         + "; ".join(c.label() for c in st[:6])
                                         + ("…" if len(st) > 6 else "")
                                         + self._singles_note())
            except ValueError as exc:
                self.gen_roi_lbl.setStyleSheet("color:#c0392b")
                self.gen_roi_lbl.setText(str(exc))
            self.model.refresh_all()
            return
        if not self.gen_groups.text().strip():
            n = len(self.roi_provider.checked_names())
            self.gen_roi_lbl.setStyleSheet("")
            self.gen_roi_lbl.setText(f"{n} checked ROI(s) in the ROIs/DMD tab, one per "
                                     "condition")
        else:
            try:
                sets = self.roi_sets()
                self.gen_roi_lbl.setStyleSheet("")
                self.gen_roi_lbl.setText(f"{len(sets)} ROI set(s): " + "; ".join(sets)
                                         + self._singles_note())
            except ValueError as exc:
                self.gen_roi_lbl.setStyleSheet("color:#c0392b")
                self.gen_roi_lbl.setText(str(exc))
        self.model.refresh_all()

    def _update_estimate(self):
        t = self.timing()
        conds = self.model.conds
        total = estimate_runtime(conds, t)
        remaining = estimate_runtime(conds, t, only_remaining=True)
        ntr = sum(c.ntrials for c in conds)
        self.estimate_lbl.setText(
            f"{len(conds)} conditions · {ntr} trials · estimated run time {fmt_duration(total)}"
            + (f" (remaining {fmt_duration(remaining)})" if remaining != total else ""))
        if getattr(self, "runner", None) is None:
            last = getattr(self, "_last_result", "")
            self.status_changed.emit(
                f"<b>Idle</b> · {len(conds)} conditions planned"
                + (f", ~{fmt_duration(remaining)} to run" if conds else "")
                + (f"<br>Last run: {last}" if last else ""))

    def generate(self, replace=True):
        try:
            rois = self.stimuli()
        except ValueError as exc:
            QMessageBox.warning(self, "Generate", str(exc))
            return
        if not rois:
            QMessageBox.information(self, "Generate", "Load and check ROIs in the ROIs/DMD "
                                    "tab, or type ROI sets.")
            return
        self.s.gen_roi_groups = self.gen_groups.text().strip()
        self.s.gen_singles = self.gen_singles.isChecked()
        powers = {}
        for nm in self.available_nm():
            if self.led_use[nm].isChecked():
                try:
                    p = parse_power_list(self.led_powers[nm].text())
                except ValueError:
                    QMessageBox.warning(self, "Generate", f"Can't parse the powers for {nm} nm")
                    return
                if p:
                    powers[nm] = [max(0.0, min(100.0, v)) for v in p]
        self._store_gen_powers()
        if not powers:
            QMessageBox.information(self, "Generate", "Enable at least one wavelength with "
                                    "powers.")
            return
        order = ["roi", "power", "random"][self.gen_order.currentIndex()]
        new = generate_conditions(rois, powers, self.gen_trials.value(), order)
        self.model.set_conditions(new if replace else self.model.conds + new)

    def _sel_rows(self):
        return sorted({i.row() for i in self.table.selectionModel().selectedRows()})

    def add_row(self):
        names = list(self.roi_provider.rois) or ["ROI"]
        nms = self.available_nm()
        if not nms:
            QMessageBox.information(self, "Add", "The LED's wavelengths are not known yet: "
                                    "connect (or simulate) the LED once.")
            return
        c = Condition(names[0], nms[0], 10.0, self.gen_trials.value())
        self.model.set_conditions(self.model.conds + [c])
        self.table.selectRow(len(self.model.conds) - 1)

    def dup_rows(self):
        rows = self._sel_rows()
        conds = list(self.model.conds)
        for r in reversed(rows):
            c = conds[r]
            conds.insert(r + 1, replace(c, done=False, sweep=dict(c.sweep)))
        self.model.set_conditions(conds)

    def del_rows(self):
        rows = set(self._sel_rows())
        self.model.set_conditions([c for i, c in enumerate(self.model.conds) if i not in rows])

    def move_rows(self, d):
        rows = self._sel_rows()
        conds = list(self.model.conds)
        if not rows or (d < 0 and rows[0] == 0) or (d > 0 and rows[-1] == len(conds) - 1):
            return
        for r in (rows if d < 0 else reversed(rows)):
            conds[r], conds[r + d] = conds[r + d], conds[r]
        self.model.set_conditions(conds)
        sm = self.table.selectionModel()
        for r in rows:
            sm.select(self.model.index(r + d, 0),
                      sm.Select | sm.Rows)

    def shuffle(self):
        conds = list(self.model.conds)
        rows = self._sel_rows()
        if len(rows) > 1:     # shuffle only the selected block
            sub = [conds[r] for r in rows]
            random.shuffle(sub)
            for r, c in zip(rows, sub):
                conds[r] = c
        else:
            random.shuffle(conds)
        self.model.set_conditions(conds)

    def reset_done(self):
        for c in self.model.conds:
            c.done = False
        self.model.refresh_all()
        self._update_estimate()

    def save(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save conditions", "conditions.csv", "CSV (*.csv)")
        if p:
            save_conditions(p, self.model.conds)

    def load(self):
        p, _ = QFileDialog.getOpenFileName(self, "Load conditions", "", "CSV (*.csv)")
        if p:
            try:
                self.model.set_conditions(load_conditions(p))
            except Exception as exc:
                QMessageBox.warning(self, "Load", str(exc))

    # ---------- running ----------
    def log(self, msg):
        self.log_box.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def run(self):
        led, dmd = self.mgr.dev("led"), self.mgr.dev("dmd")
        missing = [LABELS[n] for n, d in (("led", led), ("dmd", dmd)) if d is None]
        if missing:
            QMessageBox.critical(self, "Run", f"Not connected: {', '.join(missing)}")
            return
        if self.mgr.worker("dmd").pending() or self.mgr.worker("led").pending():
            QMessageBox.information(self, "Run", "LED/DMD commands are still in progress; "
                                    "try again in a moment.")
            return
        todo = [c for c in self.model.conds if not c.done]
        if not todo:
            QMessageBox.information(self, "Run", "No pending conditions (use \"Reset 'done'\").")
            return
        names, used, bad = list(self.roi_provider.rois), [], []
        for spec in dict.fromkeys(c.roi for c in todo):
            try:
                used += [n for n in parse_roi_set(spec, names) if n not in used]
            except ValueError as exc:
                bad.append(f"{spec}: {exc}")
        sp = getattr(self, "seq_provider", None)
        for key in dict.fromkeys(c.stim_key() for c in todo if c.seq):
            c = next(x for x in todo if x.seq and x.stim_key() == key)
            if sp is None or c.seq not in sp.sequences:
                bad.append(f"{c.seq}: no such sequence (Sequences tab)")
                continue
            try:
                problem = sp.sequences[c.seq].with_values(c.sweep).check(sp.min_dt())
            except ValueError as exc:
                problem = str(exc)
            if problem:
                bad.append(f"{c.label()}: {problem}")
        if bad:
            QMessageBox.critical(self, "Run", "These conditions can't run:\n"
                                 + "\n".join(bad))
            return
        sim = [LABELS[n] for n in ("led", "dmd") if self.mgr.worker(n).simulated]
        if sim and QMessageBox.question(
                self, "Simulated devices", f"These devices are SIMULATED: {', '.join(sim)}.\n"
                "Run anyway?") != QMessageBox.Yes:
            return
        transform = self.roi_provider.transform()
        if transform is None and QMessageBox.warning(
                self, "DMD calibration", "No camera → DMD calibration is saved, so camera "
                "pixels will be used directly as DMD mirrors.\n\nRun anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        for line in self.roi_provider.alignment_summary(used):
            self.log(line)
        loose = self.roi_provider.unaligned_files(used)
        if loose and QMessageBox.warning(
                self, "ROI alignment", "These ROI files are not marked as aligned to the "
                f"camera image (ROIs & DMD tab):\n\n{chr(10).join(loose)}\n\nTheir ROIs may "
                "land in the wrong place. Run anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        ok, msg = self.recording.check_ready()
        if not ok and getattr(self.recording, "hard_error", False):
            QMessageBox.critical(self, "Recording", msg)
            return
        if not ok and QMessageBox.warning(
                self, "Recording", f"{msg}\n\nRun anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.log(msg)

        self._trials_total = sum(c.ntrials for c in todo)
        self.progress.setRange(0, self._trials_total)
        self.progress.setValue(0)
        self._t_start = time.monotonic()
        self._est_total = estimate_runtime(todo, self.timing())
        sp = getattr(self, "seq_provider", None)
        self.runner = ExperimentRunner(
            led, dmd, self.model.conds, dict(self.roi_provider.rois), self.timing(),
            self.recording, transform,
            sequences={n: q.copy() for n, q in (sp.sequences if sp else {}).items()},
            overlap=sp.overlap if sp else True, min_dt_ms=sp.min_dt() if sp else 0.1)
        self._run_rois = dict(self.roi_provider.rois)
        self._run_seqs = {n: q.copy() for n, q in (sp.sequences if sp else {}).items()}
        self.run_rois.emit([(n, to_dmd(r.vertices, transform))
                            for n, r in self._run_rois.items()])
        self.runner.log.connect(self.log)
        self.runner.condition_started.connect(self._cond_started)
        self.runner.condition_finished.connect(self._cond_finished)
        self.runner.trial_done.connect(self._trial_done)
        self.runner.finished.connect(self._finished)
        self._set_running(True)
        self._cond_text = self._trial_text = ""
        self._emit_run_status("Starting…")
        start_worker(self, self.runner)

    def _set_running(self, running):
        self.model.locked = running
        self.run_btn.setEnabled(not running)
        self.pause_btn.setEnabled(running)
        self.abort_btn.setEnabled(running)
        for w in self.edit_btns + [self.gen_box, self.timing_box]:
            w.setEnabled(not running)
        if not running:
            self.pause_btn.setChecked(False)
        self.run_state_changed.emit(running)

    def _pause(self, on):
        if self.runner:
            self.runner.set_paused(on)
            self.pause_btn.setText("Resume" if on else "Pause")
            self._emit_run_status()

    def _emit_run_status(self, trial_text=""):
        if trial_text:
            self._trial_text = trial_text
        paused = self.pause_btn.isChecked()
        state = "<b style='color:#d35400'>PAUSED</b>" if paused else \
            "<b style='color:#27ae60'>Running</b>"
        self.status_changed.emit("<br>".join(t for t in (
            state, getattr(self, "_cond_text", ""), getattr(self, "_trial_text", "")) if t))

    def abort(self):
        if self.runner and QMessageBox.question(self, "Abort", "Abort the experiment?") \
                == QMessageBox.Yes:
            self.runner.abort()

    def condition_rois(self, c) -> list[str]:
        """ROIs a condition stimulates: its ROI set, or every ROI in its sequence."""
        rois = getattr(self, "_run_rois", None) or self.roi_provider.rois
        try:
            if c.seq:
                seqs = getattr(self, "_run_seqs", None) or {}
                sq = seqs.get(c.seq)
                return sq.roi_union(lambda spec: parse_roi_set(spec, rois)) if sq else []
            return parse_roi_set(c.roi, rois)
        except ValueError:
            return []

    def _cond_started(self, i):
        self.active_rois.emit(self.condition_rois(self.model.conds[i]))
        prev = self.model.current
        self.model.current = i
        self.model.refresh_row(prev)
        self.model.refresh_row(i)
        self.table.scrollTo(self.model.index(i, 0))
        c = self.model.conds[i]
        self._cond_text = (f"Condition {i + 1}/{len(self.model.conds)}: ROI {c.roi}, "
                           f"{c.wavelength} nm, {c.power:g} %")
        self._emit_run_status(f"Trial 0/{c.ntrials}")

    def _cond_finished(self, i):
        self.active_rois.emit([])
        self.model.current = -1
        self.model.refresh_row(i)
        self._update_estimate()

    def _trial_done(self, i, k, total_done):
        self.progress.setValue(total_done)
        elapsed = time.monotonic() - self._t_start
        remaining = estimate_runtime(self.model.conds, self.timing(), only_remaining=True)
        c = self.model.conds[i]
        remaining -= condition_duration(c, self.timing()) * k / max(c.ntrials, 1)
        self.eta_lbl.setText(f"elapsed {fmt_duration(elapsed)} · "
                             f"remaining ~{fmt_duration(max(0, remaining))}")
        self._emit_run_status(f"Trial {k}/{c.ntrials} · {total_done}/{self._trials_total} "
                              f"overall<br>elapsed {fmt_duration(elapsed)} · remaining "
                              f"~{fmt_duration(max(0, remaining))}")

    def _finished(self, ok, msg):
        self.run_rois.emit(None)
        self.model.current = -1
        self.model.refresh_all()
        self._set_running(False)
        self.log(msg)
        self.runner = None
        self._last_result = msg
        self._cond_text = self._trial_text = ""
        self._update_estimate()
        if not ok:
            QMessageBox.warning(self, "Experiment", msg)
