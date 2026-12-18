"""What an experiment module is, and what the core gives it.

The core program (everything outside experiments/) connects and controls the devices:
stage, LED, DMD, ephys rig, ROIs, DMD calibration, Z-stacks and the status column. An
experiment module adds the experiment itself: its own tabs (e.g. a condition list and a
runner), its own settings and how its recordings are named.

Writing a module
----------------
Make a package experiments/<name>/ whose __init__.py defines MODULE, a subclass of
ExperimentModule. It is found automatically and listed in the Experiment menu.

    class MyModule(ExperimentModule):
        name = "my_expt"                    # saved in the settings, never change it
        title = "My experiment"             # shown in the menu and the window title
        settings_cls = MySettings           # a @dataclass of the module's settings

        def __init__(self, rig):
            super().__init__(rig)
            self.panel = MyPanel(self.s, rig)       # self.s: module + core settings

        def tabs(self):
            return [(self.panel, "My experiment")]

While the module drives the devices it emits running(True), and running(False) when it
is done: the core then locks its own tabs (ROIs, calibration, Z-stack, hardware) so
nothing else uses the DMD meanwhile. abort() must stop a run (emergency stop).
"""
from __future__ import annotations

from dataclasses import asdict, fields, is_dataclass

from PyQt5.QtCore import QObject, pyqtSignal


class Rig:
    """The core, as an experiment module sees it.

    settings   core Settings (devices, calibration, ...)
    mgr        DeviceManager: mgr.dev("led" | "dmd" | "stage" | "ephys"), mgr.submit(...)
    recording  RecordingControl: one ephys recording per condition (see recording.py)
    rois       the ROIs & DMD tab: .rois {name: ROI}, .checked_names(), .transform(),
               .rois_changed signal, .alignment_summary(), .unaligned_files()
    status     the status column (status.preview shows the DMD)
    dmd_busy() why the DMD can't be used right now ('' if it can), e.g. a Z-stack
    hardware   the Hardware tab (its ephys pre/post fields change run-time estimates)
    """

    def __init__(self, settings, mgr, recording, rois, status, hardware, dmd_busy):
        self.settings, self.mgr, self.recording = settings, mgr, recording
        self.rois, self.status, self.hardware = rois, status, hardware
        self.dmd_busy = dmd_busy


class ScopedSettings:
    """A module's settings and the core's as one object: the module's own fields are
    read and written in its dataclass, anything else in the core Settings. save()
    stores both. Modules hand this to their panels as `settings`."""

    def __init__(self, core, name: str, data):
        object.__setattr__(self, "_core", core)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_own", {f.name for f in fields(data)} if data else set())

    @property
    def module(self):
        """The module's own settings dataclass."""
        return self._data

    @property
    def core(self):
        return self._core

    def __getattr__(self, key):
        if key in self._own:
            return getattr(self._data, key)
        return getattr(self._core, key)

    def __setattr__(self, key, value):
        setattr(self._data if key in self._own else self._core, key, value)

    def save(self):
        if self._data is not None:
            self._core.modules[self._name] = asdict(self._data)
        self._core.save()


def load_module_settings(core, name: str, cls):
    """The module's settings dataclass, from Settings.modules[name]; the first time,
    from the matching keys of an older settings file (Settings.legacy)."""
    if cls is None:
        return None
    assert is_dataclass(cls)
    stored = core.modules.get(name)
    src = stored if stored is not None else (core.legacy or {})
    known = {f.name for f in fields(cls)}
    obj = cls(**{k: v for k, v in src.items() if k in known})
    migrate = getattr(obj, "migrate", None)
    if callable(migrate):
        migrate(src)
    return obj


class ExperimentModule(QObject):
    name = ""
    title = ""
    description = ""
    settings_cls = None

    running = pyqtSignal(bool)          # True while the module drives the devices
    status_changed = pyqtSignal(str)    # one paragraph (HTML) for the status column
    # DMD preview during a run: ROI outlines [(name, Nx2 DMD vertices)] or None, and the
    # names to highlight
    preview_rois = pyqtSignal(object)
    preview_active = pyqtSignal(object)

    def __init__(self, rig: Rig):
        super().__init__()
        self.rig = rig
        self.s = ScopedSettings(rig.settings, self.name,
                                load_module_settings(rig.settings, self.name,
                                                     self.settings_cls))
        self._links: list = []

    # ---------------------------------------------------------------- for subclasses
    def tabs(self) -> list:
        """[(widget, title)]: the module's tabs, shown before the core's."""
        return []

    naming = None        # a recording.Naming, or None (recordings get the core default)

    def is_running(self) -> bool:
        return False

    def abort(self) -> None:
        """Stop a run now (emergency stop, quitting)."""

    def can_close(self, parent=None) -> bool:
        """Asked before switching to another module or quitting; False keeps it."""
        return True

    def close(self) -> None:
        """Called once, when the module is unloaded. Disconnects link()ed signals."""
        for signal, slot in self._links:
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._links.clear()

    def link(self, signal, slot):
        """signal.connect(slot), undone when the module is unloaded (use it for core
        signals, e.g. rig.rois.rois_changed)."""
        signal.connect(slot)
        self._links.append((signal, slot))
