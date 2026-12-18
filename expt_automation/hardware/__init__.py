"""Device drivers. Each has a Sim* counterpart for running without hardware.
Connection management and threading live in ..devices."""
from .serial_port import DeviceError  # noqa: F401
