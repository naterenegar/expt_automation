import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from expt_automation.experiments.dendritic.experiment import (Condition, TimingParams, estimate_runtime,  # noqa: E402
                                       generate_conditions, parse_power_list)
from expt_automation.hardware.coolled import parse_csx  # noqa: E402
from expt_automation.hardware.prior import Frame, PriorStage  # noqa: E402
from expt_automation.roi import load_rois, parse_rgn, rasterize, roi_mask  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_parse_csx_doc_example():
    p = parse_csx("CSXASF0254DXF0000CSN0500HSN1000")
    assert p["A"] == (True, False, 25.4)
    assert p["D"] == (False, False, 0.0)
    assert p["C"] == (True, True, 50.0)
    assert p["H"] == (True, True, 100.0)
    # replies with an explicit decimal point (the "1/10th" bug on the real pE-800)
    p = parse_csx("CSXASN012.5BXF000.0CSF100.0")
    assert p["A"] == (True, True, 12.5) and p["B"] == (False, False, 0.0)
    assert p["C"] == (True, False, 100.0)


class FakePort:
    def __init__(self, replies):
        self.replies, self.sent = replies, []

    def _r(self, cmd):
        self.sent.append(cmd)
        r = self.replies.get(cmd, ["0"])
        return list(r) if isinstance(r, list) else [r]

    query = lambda self, cmd, n_lines=1: self._r(cmd)[:n_lines]   # noqa: E731
    query_drain = lambda self, cmd, settle=0.15: self._r(cmd)     # noqa: E731

    def close(self):
        pass


def test_prior_commands():
    st = PriorStage.__new__(PriorStage)
    st.port = FakePort({"P": "100,-200,30", "$": "0", "G,5,-6": "R", "V,7": "R"})
    assert st.position() == (100.0, -200.0, 30.0)
    st.move_xy(5.2, -6.4)
    st.move_z(7)
    assert not st.is_moving()
    assert st.port.sent[-3:] == ["G,5,-6", "V,7", "$"]


def test_frame_roundtrip_and_angle():
    f = Frame(100, 200, 50, 12.5, 1.0, 0.1)
    for u, v, w in [(0, 0, 0), (10, -3, 2), (-250, 400, -7.5)]:
        assert np.allclose(f.to_user(*f.to_stage(u, v, w)), (u, v, w))
    # two points on a chip row, stage rotated 10 degrees
    a = math.radians(10)
    p1, p2 = (0, 0), (1000 * math.cos(a), 1000 * math.sin(a))
    assert Frame.angle_from_points(p1, p2, "x") == pytest.approx(10)
    assert Frame.angle_from_points(p2, p1, "x") == pytest.approx(10)
    f = Frame(*p1, 0, 10)
    u, v, _ = f.to_user(*p2, 0)
    assert v == pytest.approx(0, abs=1e-9) and u == pytest.approx(1000)


def test_rasterize_square():
    m = rasterize(np.array([[10, 10], [20, 10], [20, 20], [10, 20]], float), 40, 30)
    assert m.sum() == 100 and m[10, 10] == 1 and m[20, 20] == 0


def test_rgn_parsing_real_file():
    rois = load_rois(EXAMPLES / "dends-v2.rgn")
    assert [r.name for r in rois] == [str(i) for i in range(1, 20)]   # sorted by label
    by = {r.name: r for r in rois}
    # Region1 in the file is Label=19, type 5, 6 points
    assert by["19"].meta["shape"] == "polygon"
    assert by["19"].vertices.tolist()[0] == [350, 324] and len(by["19"].vertices) == 6
    assert len(by["5"].vertices) == 17 and len(by["4"].vertices) == 4
    assert by["1"].meta["overlay_type"] == 4 and by["1"].meta["shape"] == "ellipse"
    xs = np.concatenate([r.vertices for r in rois])
    assert xs.min() >= 0 and xs[:, 0].max() < 1280 and xs[:, 1].max() < 800
    for r in rois:
        assert roi_mask(r, 1280, 800).sum() > 50


def test_rgn_class_filter_and_shapes():
    txt = """[Region List 4.0]
Number Of Regions=3
Region1 Label=1
Region1 Class Name=_FRAPPA
Region1 Overlay Type=5
Region1 Number Of Points=3
Region1 Region Points=0,0;10,0;0,10;
Region2 Label=2
Region2 Class Name=_Imaging
Region2 Overlay Type=5
Region2 Number Of Points=3
Region2 Region Points=0,0;10,0;0,10;
Region3 Label=3
Region3 Class Name=_FRAPPA
Region3 Overlay Type=3
Region3 Number Of Points=2
Region3 Region Points=10,10;20,30;
"""
    rois = parse_rgn(txt)
    assert [r.name for r in rois] == ["1", "3"]
    assert rois[1].meta["shape"] == "rectangle" and len(rois[1].vertices) == 4
    assert len(parse_rgn(txt, class_name=None)) == 3


def test_generation_and_estimate():
    conds = generate_conditions(["r1", "r2"], {470: [5, 1], 365: [10]}, 3, "roi")
    assert [(c.roi, c.wavelength, c.power) for c in conds[:3]] == \
        [("r1", 365, 10), ("r1", 470, 1), ("r1", 470, 5)]
    assert len(generate_conditions(["r1", "r2"], {470: [5, 1]}, 3, "random", seed=1)) == 4
    assert parse_power_list("5:5:20") == [5, 10, 15, 20]
    t = TimingParams(pulse_ms=10, iti_s=1, inter_condition_s=2, led_settle_s=0)
    est = estimate_runtime([Condition("r", 470, 1, 10)], t)
    assert 12.0 < est < 12.5


def test_full_simulated_run():
    from PyQt5.QtCore import QEventLoop, QTimer
    from PyQt5.QtWidgets import QApplication

    from expt_automation.experiments.dendritic.experiment import ExperimentRunner
    from expt_automation.hardware.coolled import SimCoolLED
    from expt_automation.hardware.mosaic import SimMosaicDMD
    from expt_automation.recording import RecordingControl

    class Rec(RecordingControl):
        def __init__(self):
            self.calls = []
        def start_run(self, run_id, conds, info=None): self.calls.append("start_run")  # noqa
        def start_condition(self, i, c, info=None): self.calls.append(("start", i))    # noqa
        def end_condition(self, i, c, info=None): self.calls.append(("end", i))        # noqa
        def end_run(self, completed): self.calls.append(("end_run", completed))     # noqa

    app = QApplication.instance() or QApplication([])  # noqa: F841
    led, dmd, rec = SimCoolLED(), SimMosaicDMD(), Rec()
    rois = {r.name: r for r in load_rois(EXAMPLES / "dends-v2.rgn")}
    conds = generate_conditions(list(rois)[:2], {470: [1, 5]}, 3)
    t = TimingParams(pulse_ms=5, iti_s=0.05, inter_condition_s=0.01, led_settle_s=0)
    runner = ExperimentRunner(led, dmd, conds, rois, t, rec)
    sent = []
    orig = led.set_intensity
    led.set_intensity = lambda ch, p: (sent.append((ch, p)), orig(ch, p))
    events, result = [], {}
    runner.trial_done.connect(lambda *a: events.append(a))
    loop = QEventLoop()
    runner.finished.connect(lambda ok, msg: (result.update(ok=ok, msg=msg), loop.quit()))
    t0 = time.monotonic()
    QTimer.singleShot(0, runner.run)
    QTimer.singleShot(10000, loop.quit)
    loop.exec_()
    elapsed = time.monotonic() - t0
    assert result.get("ok"), result
    assert len(events) == 12 and all(c.done for c in conds)
    assert rec.calls[0] == "start_run" and rec.calls[-1] == ("end_run", True)
    assert rec.calls.count(("start", 0)) == 1 and len(rec.calls) == 2 + 2 * 4
    assert not any(s.on for s in led.status())
    # 470 nm lives on internal channel A in the (scrambled) simulator
    assert {ch for ch, _ in sent} == {"A"}
    from expt_automation.experiments.dendritic.experiment import LOG_DIR
    log = sorted(LOG_DIR.glob("run_*.csv"))[-1].read_text().splitlines()
    assert log[0].split(",")[5] == "wavelength_nm" and ",470," in log[1]
    # trials are scheduled start-to-start: 4 conds x 2 gaps x 55 ms + small overhead
    assert elapsed < 0.44 + 0.04 + 0.5


def test_wavelength_helpers_and_condition_csv(tmp_path):
    from expt_automation.experiments.dendritic.experiment import load_conditions, save_conditions
    from expt_automation.hardware.coolled import (channel_for, lines_by_wavelength,
                                                 wavelength_nm)
    wl = {"A": "470", "B": "365nm", "C": "?", "D": "LED635"}
    assert wavelength_nm("365nm") == 365 and wavelength_nm("none") is None
    assert lines_by_wavelength(wl) == [(365, "B"), (470, "A"), (635, "D")]
    assert channel_for(wl, 635) == "D" and channel_for(wl, 500) is None
    conds = [Condition("3", 470, 2.5, 4), Condition("1", 365, 10, 2, done=True)]
    p = tmp_path / "c.csv"
    save_conditions(p, conds)
    assert p.read_text().splitlines()[0] == "roi,wavelength_nm,power,ntrials,done,sequence,sweep"
    assert load_conditions(p) == conds


def test_roi_alignment_file_to_camera():
    from expt_automation.roi import Alignment
    roi = load_rois(EXAMPLES / "dends-v2.rgn")[1]
    raw = roi.raw.copy()
    a = Alignment().scaled_about(0, 0, 1.6, 1.6).moved(40, -30)
    roi.set_alignment(a)
    assert np.allclose(roi.vertices, raw * 1.6 + [40, -30])
    assert np.allclose(roi.raw, raw)                       # file coordinates kept
    # scaling about a point keeps that point fixed
    p = np.array([[123.0, 45.0]])
    b = a.scaled_about(*p[0], 0.8, 0.8)
    q = (p - [a.tx, a.ty]) / [a.sx, a.sy]                  # file coords of p under a
    assert np.allclose(b.apply(q), p)
    roi.set_alignment(Alignment())
    assert np.allclose(roi.vertices, raw)


def test_load_stack_and_display_range(tmp_path):
    from expt_automation.calibration import display_range, load_stack
    a = (np.arange(5 * 30 * 40).reshape(5, 30, 40) % 1000).astype(np.uint16)
    np.save(tmp_path / "s.npy", a)
    st = load_stack(tmp_path / "s.npy")
    assert st.shape == (5, 30, 40) and st.dtype == np.uint16
    lo, hi = display_range(st)
    assert 0 <= lo < hi <= 999
    try:
        import tifffile
    except ImportError:
        return
    tifffile.imwrite(tmp_path / "s.tif", a, imagej=True)
    assert np.array_equal(np.asarray(load_stack(tmp_path / "s.tif")), a)
    tifffile.imwrite(tmp_path / "one.tif", a[0])
    assert load_stack(tmp_path / "one.tif").shape == (1, 30, 40)


def test_drawn_roi_shapes_and_camera_json(tmp_path):
    from expt_automation.roi import (ROI, ellipse_poly, load_rois, rect_poly,
                                    save_camera_rois)
    r = rect_poly(30, 20, 10, 5)                       # corners in any order
    assert np.allclose(r.min(axis=0), [10, 5]) and np.allclose(r.max(axis=0), [30, 20])
    assert roi_mask(ROI("r", r), 64, 64).sum() == 20 * 15
    e = ellipse_poly(0, 0, 40, 40)
    m = roi_mask(ROI("e", e), 64, 64).sum()
    assert abs(m - np.pi * 20 ** 2) < 0.03 * np.pi * 20 ** 2
    rois = [ROI("D1", r, meta={"shape": "rectangle", "z": 3, "space": "camera"}),
            ROI("D2", e, meta={"shape": "ellipse", "z": None, "space": "camera"})]
    save_camera_rois(rois, tmp_path / "d.json", image="C:/img.tif")
    back = load_rois(tmp_path / "d.json")
    assert [(b.name, b.meta["shape"], b.meta["z"], b.meta["space"]) for b in back] == \
        [("D1", "rectangle", 3, "camera"), ("D2", "ellipse", None, "camera")]
    assert np.allclose(back[1].vertices, e, atol=1e-3)


def test_line_roi_outline():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(["test"])  # noqa: F841
    from expt_automation.gui.roi_align import stroke_outline
    from expt_automation.roi import ROI
    pts = np.array([[10.0, 10], [60, 10], [60, 40]])       # 50 + 30 px long, bent
    out = stroke_outline(pts, 6)
    area = roi_mask(ROI("l", out), 100, 100).sum()
    assert abs(area - (80 * 6 + np.pi * 9)) < 40          # length x width + round caps


def test_roi_sets():
    from expt_automation.roi import format_roi_set, parse_roi_set
    names = [str(i) for i in range(1, 13)] + ["D1", "D2", "D3", "D4", "x", "5b"]
    assert parse_roi_set("3-5,7-9", names) == ["3", "4", "5", "7", "8", "9"]
    assert parse_roi_set(" 7 , 3-4,4 ", names) == ["7", "3", "4"]      # no repeats
    assert parse_roi_set("D2-D4", names) == parse_roi_set("D2-4", names) == ["D2", "D3", "D4"]
    assert parse_roi_set("x,5b", names) == ["x", "5b"]
    for bad in ("3-15", "9-3", "nope", "", "D1-x3"):
        with pytest.raises(ValueError):
            parse_roi_set(bad, names)
    assert format_roi_set(["9", "3", "4", "5", "7", "8"]) == "3-5,7-9"
    assert format_roi_set(["3", "5"]) == "3,5"
    assert format_roi_set(["D1", "D2", "x", "4"]) == "D1-2,x,4"
    assert format_roi_set(["12"]) == "12"
    for spec in ("3-5,7-9", "1,3,12", "D1-3,x"):
        assert format_roi_set(parse_roi_set(spec, names)) == spec
    # bare numbers find prefixed names (exact names win; ambiguity is an error)
    d = [f"D{i}" for i in range(1, 12)]
    assert parse_roi_set("3-5,7,11", d) == ["D3", "D4", "D5", "D7", "D11"]
    assert parse_roi_set("3", d + ["3"]) == ["3"]
    for bad in ("3", "12-13"):
        with pytest.raises(ValueError):
            parse_roi_set(bad, d + ["A3", "A12"])
