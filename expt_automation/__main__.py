"""Entry point:

    python -m expt_automation                 use the per-device settings from last time
    python -m expt_automation --simulate      simulate every device
    python -m expt_automation --hardware      real hardware for every device
    python -m expt_automation --simulate dmd led   simulate just these (others real)
    python -m expt_automation --no-connect    start without connecting anything
    python -m expt_automation --experiment control_only   start with this experiment
                                              module (default: the one used last time;
                                              --experiment list prints them)
"""
from __future__ import annotations

import sys

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QGuiApplication
from PyQt5.QtWidgets import QApplication

from .config import Settings
from .devices import DEVICE_NAMES
from .gui.main_window import MainWindow


def enable_high_dpi():
    """Scale the whole UI with the Windows display scaling (125 %, 150 %, ...).
    Without this, Qt 5 enlarges the fonts but not the widgets, so text gets clipped.
    Must run before the QApplication is created."""
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    if hasattr(QGuiApplication, "setHighDpiScaleFactorRoundingPolicy"):   # Qt >= 5.14
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)   # 150 % stays 1.5, not 2


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    settings = Settings.load()
    args = argv[1:]
    if "--hardware" in args:
        settings.sim = {n: False for n in DEVICE_NAMES}
    if "--simulate" in args:
        i = args.index("--simulate")
        names = [a for a in args[i + 1:] if a in DEVICE_NAMES]
        for n in names or DEVICE_NAMES:
            settings.sim[n] = True
        if names:                      # only the listed ones are simulated
            for n in DEVICE_NAMES:
                settings.sim.setdefault(n, False)
                if n not in names:
                    settings.sim[n] = False
    if "--experiment" in args:
        i = args.index("--experiment")
        name = args[i + 1] if i + 1 < len(args) else "list"
        from . import experiments
        mods = experiments.available()
        if name not in mods:
            if name != "list":
                print(f"Unknown experiment module {name!r}.")
            for n, cls in mods.items():
                print(f"  {n:16s} {cls.title}")
            return 0 if name == "list" else 2
        settings.experiment = name
    enable_high_dpi()
    app = QApplication(argv)
    app.setApplicationName("Experiment Automation")
    win = MainWindow(settings, autoconnect="--no-connect" not in args)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
