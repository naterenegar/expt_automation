"""No experiment: just the core tabs (devices, ROIs & DMD, calibration, stage &
Z-stack). Also the smallest example of a module."""
from ..base import ExperimentModule


class ControlOnly(ExperimentModule):
    name = "control_only"
    title = "Device control only"
    description = "No experiment tabs: the devices, ROIs, calibration and Z-stacks."


MODULE = ControlOnly
