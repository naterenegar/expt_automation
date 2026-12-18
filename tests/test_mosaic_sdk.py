"""MosaicDMD (real ctypes driver) against a compiled fake atcore (tests/fake_atcore.c).
Skipped if no C compiler is available."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expt_automation.hardware.mosaic import MosaicDMD  # noqa: E402
from expt_automation.hardware.serial_port import DeviceError  # noqa: E402

if os.name == "nt" or not shutil.which("gcc"):
    pytest.skip("needs gcc (Linux/macOS)", allow_module_level=True)


@pytest.fixture(scope="module")
def libpath(tmp_path_factory):
    out = tmp_path_factory.mktemp("atcore") / "libfake_atcore.so"
    src = Path(__file__).with_name("fake_atcore.c")
    subprocess.run(["gcc", "-shared", "-fPIC", "-o", str(out), str(src)], check=True)
    return str(out)


def test_no_devices_gives_actionable_error(libpath, monkeypatch):
    monkeypatch.setenv("FAKE_ATCORE_DEVICES", "")
    with pytest.raises(DeviceError, match="found no devices"):
        MosaicDMD(libpath)


def test_auto_selects_mosaic_and_runs(libpath, monkeypatch):
    monkeypatch.setenv("FAKE_ATCORE_DEVICES", "SimCam,Mosaic3")
    d = MosaicDMD(libpath)                       # auto: skips the camera at index 0
    assert "Mosaic3" in d.description and "#1" in d.description
    assert (d.width, d.height) == (1280, 800)
    masks = [np.zeros((800, 1280), np.uint8) for _ in range(3)]
    d.upload_frames(masks)
    assert d.get_int("FrameMemoryCount") == 3
    d.prepare_frames(0.01)
    for i in range(3):
        d.fire_frame(i)
    assert d.get_int("FakeExposeCount") == 3
    with pytest.raises(DeviceError, match=r"SetInt\(FrameIndex\) failed: AT_ERR_NOTWRITABLE"):
        d.fire_frame(5)                          # error names the feature, not a pointer
    d.close()


def test_explicit_index_out_of_range(libpath, monkeypatch):
    monkeypatch.setenv("FAKE_ATCORE_DEVICES", "Mosaic3")
    with pytest.raises(DeviceError, match="only 1 device"):
        MosaicDMD(libpath, device_index=2)


def test_no_mosaic_lists_what_was_found(libpath, monkeypatch):
    monkeypatch.setenv("FAKE_ATCORE_DEVICES", "Zyla,SimCam")
    with pytest.raises(DeviceError, match="#0: Zyla; #1: SimCam"):
        MosaicDMD(libpath)
