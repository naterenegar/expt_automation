"""Image sequences (folders), camera metadata (binning / crop) and the ROI view."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from expt_automation.calibration import (ImageSequence, display_range, load_stack,  # noqa
                                        max_projection, sequence_files)
from expt_automation.imgmeta import frame_map, parse_description, read_camera_frame  # noqa

tifffile = pytest.importorskip("tifffile")


def desc(binning, x0=0, y0=0, w=2048, h=2048, t="00:00:01.250000"):
    return "\r\n\r\n".join([
        "[CAPTURE SETTINGS]\r\nExposure1 = 0.050000 s\r\neOffset1 = 100.0",
        f"[CAPTURE TIME]\r\nTime_From_Start = {t}\r\nTime_From_Last = 00:00:00.05",
        f"[CAPTURE DEVICE]\r\nCamera Name = C13440-20C\r\nBinning = {binning}\r\n"
        f"Capture Region = (X0={x0}, Y0={y0}, Width={w}, Height={h})",
    ])


def test_parse_description():
    d = parse_description(desc(4, 256, 128))
    assert d["binning"] == 4 and (d["x0"], d["y0"]) == (256, 128)
    assert d["camera"] == "C13440-20C" and d["exposure_s"] == 0.05 and d["offset"] == 100
    assert d["t_from_start_s"] == pytest.approx(1.25)
    assert parse_description("ImageJ=1.54f\nimages=3") == {}


def test_frame_map():
    assert frame_map({"binning": 4}, {"binning": 2}) == (2.0, 0.0, 0.0)
    assert frame_map({"binning": 1}, {"binning": 2}) == (0.5, 0.0, 0.0)
    assert frame_map({}, {"binning": 2}) == (1.0, 0.0, 0.0)      # unknown: assume equal
    k, ox, oy = frame_map({"binning": 2, "x0": 512, "y0": 0},
                          {"binning": 1, "x0": 0, "y0": 256})
    assert (k, ox, oy) == (2.0, 512.0, -256.0)
    # a sensor point seen in both images lands on the same calibration pixel
    sensor = np.array([1000.0, 900.0])
    img = (sensor - [512, 0]) / 2
    assert np.allclose(img * k + (ox, oy), sensor - [0, 256])


def _write_sequence(folder, n=12, binning=2):
    folder.mkdir()
    planes = []
    for z in range(n):
        a = np.full((6, 8), z * 10, np.uint16)
        a[z % 6, z % 8] = 1000 + z
        planes.append(a)
        tifffile.imwrite(folder / f"img_{z}.tif", a, description=desc(binning))
    (folder / "notes.txt").write_text("x")
    (folder / "overview.png").write_bytes(b"")          # stray other type: ignored
    return planes


def test_folder_sequence(tmp_path):
    planes = _write_sequence(tmp_path / "seq")
    files = sequence_files(tmp_path / "seq")
    assert [f.name for f in files][:3] == ["img_0.tif", "img_1.tif", "img_2.tif"]
    assert files[-1].name == "img_11.tif"                # natural, not img_10 < img_2
    st = load_stack(tmp_path / "seq")
    assert isinstance(st, ImageSequence) and st.shape == (12, 6, 8) and st.dtype == np.uint16
    assert np.array_equal(st[10], planes[10]) and np.array_equal(st[-1], planes[11])
    assert st[::4, ::2, ::2].shape == (3, 3, 4)
    assert np.array_equal(max_projection(st), np.max(planes, axis=0))
    assert np.array_equal(np.asarray(st), np.stack(planes))
    lo, hi = display_range(st)
    assert hi > lo
    assert read_camera_frame(tmp_path / "seq")["binning"] == 2


def test_folder_size_mismatch(tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    tifffile.imwrite(d / "a1.tif", np.zeros((4, 4), np.uint16))
    tifffile.imwrite(d / "a2.tif", np.zeros((5, 4), np.uint16))
    with pytest.raises(ValueError, match="others"):
        load_stack(d)[1]


def _panel(tmp_path, cal_binning):
    from PyQt5.QtWidgets import QApplication
    from expt_automation.config import Settings
    from expt_automation.devices import DeviceManager
    from expt_automation.gui.dmd_panel import DmdPanel
    global _APP
    _APP = QApplication.instance() or QApplication([])
    s = Settings()
    s.save = lambda: None
    s.dmd_calibration = {"matrix": np.eye(3).tolist(), "rms": 0.1,
                         "camera_frame": {"binning": cal_binning, "x0": 0, "y0": 0}}
    return DmdPanel(s, DeviceManager(s))


def test_binned_stack_is_scaled_onto_calibration_pixels(tmp_path):
    _write_sequence(tmp_path / "seq", binning=2)
    p = _panel(tmp_path, cal_binning=1)
    p.set_image(str(tmp_path / "seq"))
    assert p.image_to_camera() == (2.0, 0.0, 0.0)
    r = p.align._img_rect                               # 8x6 image, binning 2 -> 16x12
    assert (r.width(), r.height()) == (16, 12)
    # a rectangle drawn in the view is in scene = calibration pixels
    p._drawn("rectangle", np.array([[2, 2], [10, 2], [10, 8], [2, 8]], float))
    assert np.allclose(p.rois["1"].vertices.max(axis=0), [10, 8])
    # binning set by hand wins
    p.bin_spin.setValue(4)
    assert p.image_to_camera() == (4.0, 0.0, 0.0)
    # saved drawn ROIs are converted when the calibration's binning changes
    from expt_automation.roi import load_rois, save_camera_rois
    f = tmp_path / "d.json"
    save_camera_rois(p.camera_rois(), f, "", p.cal_frame())
    q = _panel(tmp_path, cal_binning=2)
    q.add_file(str(f), load_rois(f))
    assert np.allclose(q.rois["1"].vertices.max(axis=0), [5, 4])


def test_right_click_finishes_polygon(tmp_path):
    from PyQt5.QtCore import QPoint, Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication
    from expt_automation.gui.roi_align import RoiAlignView
    global _APP
    _APP = QApplication.instance() or QApplication([])
    v = RoiAlignView()
    v.resize(300, 300)
    v.show()
    got = []
    v.drawn.connect(lambda shape, pts: got.append((shape, pts)))
    v.set_tool("polygon")
    for x, y in ((50, 50), (200, 60), (150, 200)):
        QTest.mouseClick(v.viewport(), Qt.LeftButton, pos=QPoint(x, y))
    QTest.mouseClick(v.viewport(), Qt.RightButton, pos=QPoint(120, 120))
    assert len(got) == 1 and got[0][0] == "polygon" and len(got[0][1]) == 3
    assert v._draft is None
