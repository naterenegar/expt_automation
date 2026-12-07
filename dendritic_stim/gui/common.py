from __future__ import annotations

import traceback

from PyQt5.QtCore import QThread
from PyQt5.QtWidgets import QDoubleSpinBox, QLabel, QMessageBox, QSpinBox, QWidget


class Lamp(QLabel):
    """Small round status indicator."""

    COLORS = {True: "#2ecc40", False: "#555", None: "#e67e22", "error": "#e74c3c"}

    def __init__(self, state=False, parent=None):
        super().__init__(parent)
        self.setFixedSize(14, 14)
        self.set(state)

    def set(self, state):
        self.setStyleSheet(f"background:{self.COLORS.get(state, '#555')};border-radius:7px;"
                           "border:1px solid #222;")


def dspin(val=0.0, lo=-1e6, hi=1e6, dec=2, step=1.0, suffix="") -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setSingleStep(step)
    w.setValue(val)
    if suffix:
        w.setSuffix(" " + suffix)
    w.setKeyboardTracking(False)
    return w


def ispin(val=0, lo=0, hi=1_000_000, suffix="") -> QSpinBox:
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setValue(val)
    if suffix:
        w.setSuffix(" " + suffix)
    return w


def guarded(parent: QWidget, fn, *args, **kwargs):
    """Call a device function and show errors in a dialog instead of crashing."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        traceback.print_exc()
        QMessageBox.warning(parent, "Device error", f"{type(exc).__name__}: {exc}")
        return None


def start_worker(owner, worker):
    """Move a QObject worker with a run() slot into a new QThread and start it.
    Returns the thread; references are kept on `owner` to avoid GC."""
    thread = QThread(owner)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit)
    thread.finished.connect(thread.deleteLater)
    owner._worker, owner._thread = worker, thread
    thread.start()
    return thread
