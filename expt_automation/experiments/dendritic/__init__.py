"""Dendritic integration: optogenetic ROI stimulation.

Condition lists (ROI sets x wavelengths x powers, or ROI sequences with swept
constraints) are played on the DMD, one looped DMD sequence per condition, with one
ephys recording per condition.

Tabs: Experiment (generate / edit / run the condition list) and Sequences (ROI
waveforms). Settings: settings.DendriticSettings.
"""
from __future__ import annotations

from PyQt5.QtWidgets import QMessageBox

from ..base import ExperimentModule
from .naming import DendriticNaming
from .settings import DendriticSettings


class DendriticModule(ExperimentModule):
    name = "dendritic"
    title = "Dendritic integration"
    description = "ROI-set and ROI-sequence stimulation with one recording per condition."
    settings_cls = DendriticSettings

    def __init__(self, rig):
        super().__init__(rig)
        from .gui.experiment_panel import ExperimentPanel
        from .gui.sequence_panel import SequencePanel
        self.naming = DendriticNaming(self.s)
        self.exp_panel = ExperimentPanel(self.s, rig.mgr, rig.rois, rig.recording)
        self.seq_panel = SequencePanel(self.s, rig.mgr, rig.rois)
        self.exp_panel.set_sequences(self.seq_panel)
        self.exp_panel.dmd_busy = rig.dmd_busy

        self.link(rig.rois.rois_changed, self.exp_panel.rois_updated)
        self.link(rig.rois.rois_changed, self.seq_panel.rois_updated)
        # the recording's before/after time is part of the run-time estimate
        self.link(rig.mgr.state_changed, self._device_changed)
        for w in (rig.hardware.eph_pre, rig.hardware.eph_post):
            self.link(w.valueChanged, self._estimate)

        p = self.exp_panel
        p.run_state_changed.connect(self._running)
        p.status_changed.connect(self.status_changed)
        p.run_rois.connect(self.preview_rois)
        p.active_rois.connect(self.preview_active)
        p.rois_updated()
        self.seq_panel.rois_updated()
        p._update_estimate()

    def tabs(self):
        return [(self.exp_panel, "Experiment"), (self.seq_panel, "Sequences")]

    def _device_changed(self, name):
        if name == "ephys":
            self._estimate()

    def _estimate(self, *_):
        self.exp_panel._update_estimate()

    def _running(self, running):
        # sequences the run plays can't be edited meanwhile; the others can
        self.seq_panel.set_locked(running, {c.seq for c in self.exp_panel.model.conds
                                            if c.seq})
        self.running.emit(running)

    def is_running(self):
        return self.exp_panel.runner is not None

    def abort(self):
        if self.exp_panel.runner is not None:
            self.exp_panel.runner.abort()

    def can_close(self, parent=None):
        if not self.is_running():
            return True
        if QMessageBox.question(parent, "Experiment", "An experiment is running. "
                                "Abort it?") != QMessageBox.Yes:
            return False
        self.abort()
        thread = getattr(self.exp_panel, "_thread", None)
        if thread is not None:
            thread.wait(5000)
        return True


MODULE = DendriticModule
