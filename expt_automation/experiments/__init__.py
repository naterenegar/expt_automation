"""Experiment modules. Each sub-package defines MODULE (an ExperimentModule subclass);
see base.py for how to write one."""
from __future__ import annotations

import importlib
import pkgutil
import traceback

from .base import ExperimentModule, Rig  # noqa: F401

DEFAULT = "dendritic"


def available() -> dict:
    """{name: module class}, in the menu's order (the default first, then by title).
    A module that fails to import is skipped, with its error printed."""
    found = {}
    for info in pkgutil.iter_modules(__path__):
        if not info.ispkg:
            continue
        try:
            pkg = importlib.import_module(f"{__name__}.{info.name}")
        except Exception:
            traceback.print_exc()
            continue
        cls = getattr(pkg, "MODULE", None)
        if isinstance(cls, type) and issubclass(cls, ExperimentModule) and cls.name:
            found[cls.name] = cls
    return dict(sorted(found.items(), key=lambda kv: (kv[0] != DEFAULT, kv[1].title)))
