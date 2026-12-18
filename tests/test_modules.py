"""Experiment modules: discovery, per-module settings, migration of an old settings file,
and switching modules in the main window."""
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from expt_automation import config  # noqa: E402
from expt_automation import experiments  # noqa: E402
from expt_automation.config import Settings  # noqa: E402
from expt_automation.experiments.base import ScopedSettings, load_module_settings  # noqa: E402


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """Settings files in tmp_path instead of the home directory."""
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "new" / "settings.json")
    monkeypatch.setattr(config, "OLD_CONFIG_PATH", tmp_path / "old" / "settings.json")
    return tmp_path


def test_discovery():
    mods = experiments.available()
    assert list(mods)[0] == experiments.DEFAULT == "dendritic"
    assert "control_only" in mods
    assert all(cls.title for cls in mods.values())


@dataclass
class _Mine:
    a: int = 1
    ephys_filename: str = "x"


def test_scoped_settings(cfg):
    core = Settings()
    s = ScopedSettings(core, "mine", load_module_settings(core, "mine", _Mine))
    assert s.a == 1 and s.dmd_index == core.dmd_index          # own field, core field
    s.a, s.dmd_index = 5, 2
    assert s.module.a == 5 and core.dmd_index == 2 and not hasattr(core, "a")
    s.save()
    raw = json.loads(config.CONFIG_PATH.read_text())
    assert raw["modules"]["mine"] == {"a": 5, "ephys_filename": "x"} and raw["dmd_index"] == 2
    again = Settings.load()
    assert load_module_settings(again, "mine", _Mine).a == 5


def test_old_settings_file_is_migrated(cfg):
    """A settings file from before the split: core keys stay core, the experiment's
    keys go to the dendritic module (and an old default file name is upgraded)."""
    from expt_automation.experiments.dendritic.settings import DEFAULT_FILENAME, DendriticSettings
    old = config.OLD_CONFIG_PATH
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps({
        "dmd_index": 1, "iti_s": 7.5, "gen_roi_groups": "3-5; 7",
        "ephys_filename": "{date}_{time}_c{index:03d}_roi-{roi}_{nm}nm_{power}pct_{trials}x",
        "sequences": {"s": {"tracks": []}}}))
    core = Settings.load()
    assert core.dmd_index == 1 and core.experiment == "dendritic"
    d = load_module_settings(core, "dendritic", DendriticSettings)
    assert d.iti_s == 7.5 and d.gen_roi_groups == "3-5; 7" and "s" in d.sequences
    assert d.ephys_filename == DEFAULT_FILENAME
    # saved in the new place, under the module
    ScopedSettings(core, "dendritic", d).save()
    raw = json.loads(config.CONFIG_PATH.read_text())
    assert raw["modules"]["dendritic"]["iti_s"] == 7.5
    assert "iti_s" not in {k for k in raw if k != "legacy"}
    # stored module settings win over the leftovers of the old file
    core2 = Settings.load()
    core2.modules["dendritic"]["iti_s"] = 3.0
    assert load_module_settings(core2, "dendritic", DendriticSettings).iti_s == 3.0


def test_switch_modules(cfg):
    from PyQt5.QtWidgets import QApplication
    from expt_automation.gui.main_window import MainWindow
    from expt_automation.recording import Naming
    app = QApplication.instance() or QApplication([])  # noqa: F841
    s = Settings()
    s.sim = {n: True for n in s.sim} if s.sim else {}
    win = MainWindow(s, autoconnect=False)

    def titles():
        return [win.tabs.tabText(i) for i in range(win.tabs.count())]

    core = ["ROIs && DMD", "DMD calibration", "Stage && Z-stack", "Hardware"]
    assert win.module.name == "dendritic"
    assert titles() == ["Experiment", "Sequences"] + core
    assert "Dendritic integration" in win.windowTitle()
    assert win.recording.naming is win.module.naming
    assert win.hw_panel.eph_name.isEnabled() and "{roi}" in win.hw_panel.eph_name.toolTip()

    assert win.switch_module("control_only")
    assert titles() == core and win.module.name == "control_only"
    assert type(win.recording.naming) is Naming and not win.hw_panel.eph_name.isEnabled()
    assert json.loads(config.CONFIG_PATH.read_text())["experiment"] == "control_only"
    # the old module's panels no longer follow the core's signals
    win.dmd_panel.rois_changed.emit()

    assert win.switch_module("dendritic")
    assert titles() == ["Experiment", "Sequences"] + core
    # a running module is not switched away from
    win.module.is_running = lambda: True
    from PyQt5.QtWidgets import QMessageBox
    orig = QMessageBox.information
    QMessageBox.information = staticmethod(lambda *a, **k: None)
    try:
        assert not win.switch_module("control_only")
    finally:
        QMessageBox.information = orig
    assert win.module.name == "dendritic"
    win.module.is_running = lambda: False
    win.close()
