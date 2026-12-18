"""ROI sequences: constraints, edits, sweeps and compilation to DMD events."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from expt_automation.experiments.dendritic.sequence import (FALL, RISE, ConstraintError, Sequence,  # noqa: E402
                                     compile_sequences, sweep_label)


def two_pulse():
    s = Sequence("pair")
    a, b = s.add_track("1"), s.add_track("2")
    pa = s.add_pulse(a.id, 0, 10)
    pb = s.add_pulse(b.id, 15, 10)
    return s, a, b, pa, pb


def test_constraint_follows_reference():
    s, a, b, pa, pb = two_pulse()
    c = s.add_constraint((pb.id, RISE), (pa.id, FALL))      # b starts 5 ms after a ends
    assert c.name == "c1" and c.value == 5
    s.move_tracks([a.id], 20)                               # moving a drags b along
    assert (pa.start, pb.start, pb.width) == (20, 35, 10)
    s.drag_edge((pa.id, FALL), 40)                          # a longer: b follows its end
    assert pa.end == 40 and pb.start == 45
    s.move_tracks([b.id], 3)                                # moving b changes the value
    assert c.value == 8 and pb.start == 48
    s.move_tracks([a.id, b.id], -10)                        # both together: value kept
    assert c.value == 8 and pb.start - pa.end == 8
    s.set_value("c1", 2)
    assert pb.start == pa.end + 2


def test_falling_edge_constraint_and_chain():
    s, a, b, pa, pb = two_pulse()
    s.add_constraint((pb.id, FALL), (pa.id, RISE), name="len", value=30)
    assert pb.end == 30 and pb.start == 15                  # width changed, start kept
    c = s.add_track("3")
    pc = s.add_pulse(c.id, 0, 5)
    s.add_constraint((pc.id, RISE), (pb.id, FALL), value=1)
    s.move_tracks([a.id], 10)                               # a -> b's end -> c
    assert pb.end == 40 and pc.start == 41


def test_loops_names_and_replace():
    s, a, b, pa, pb = two_pulse()
    s.add_constraint((pb.id, RISE), (pa.id, FALL))
    with pytest.raises(ConstraintError, match="loop"):
        s.add_constraint((pa.id, RISE), (pb.id, FALL))
    with pytest.raises(ConstraintError):
        s.add_constraint((pa.id, RISE), (pa.id, FALL))      # own falling edge
    with pytest.raises(ConstraintError, match="already"):
        s.add_constraint((pa.id, FALL), (pb.id, FALL), name="c1")  # name clash... loop-free
    s.add_constraint((pb.id, RISE), (pa.id, RISE), name="dt")  # replaces c1 on that edge
    assert [c.name for c in s.constraints] == ["dt"] and s.constraint("dt").value == 15
    s.rename_constraint("dt", "delay")
    s.remove_pulse(pa.id)
    assert s.constraints == []


def test_sweep_copy_and_roundtrip():
    s, a, b, pa, pb = two_pulse()
    s.add_constraint((pb.id, RISE), (pa.id, RISE), name="dt")
    t = s.with_values({"dt": 40})
    assert t.pulse(pb.id).start == 40 and s.pulse(pb.id).start == 15   # original kept
    with pytest.raises(ConstraintError):
        s.with_values({"nope": 1})
    u = Sequence.from_dict(s.to_dict())
    assert u.to_dict() == s.to_dict()
    u.add_track("9")                                         # ids keep going up
    assert len({t.id for t in u.tracks}) == 3
    assert sweep_label({"dt": 2.5}) == "dt-2p5ms" and sweep_label({"d": -5}) == "d-m5ms"


def test_segments_and_compile():
    s, a, b, pa, pb = two_pulse()
    s.drag_edge((pa.id, FALL), 20)                           # a 0-20, b 15-25: overlap
    segs = s.segments()
    assert segs == [(0, 15, (a.id,)), (15, 20, (a.id, b.id)), (20, 25, (b.id,))]
    s.move_tracks([b.id], 15)                                # b 30-40: dark 20-30
    names = {a.id: "1", b.id: "2"}

    def mask_for(on, seq):
        key = ",".join(names[i] for i in on)
        return key, np.full((2, 2), len(on), np.uint8)

    masks, events, ranges, _ = compile_sequences([("k", s)], mask_for, limit=10, overlap=True)
    # one frame per ON combination, the all-off one included
    assert len(masks) == 3 and events == [(0, 20, 0.0), (1, 10, 0.0), (2, 10, 0.0)]
    masks, events, _, _ = compile_sequences([("k", s)], mask_for, limit=10, overlap=False)
    assert len(masks) == 2 and events == [(0, 20, 10), (1, 10, 0.0)]
    with pytest.raises(ConstraintError, match="frame memory"):
        compile_sequences([("k", s)], mask_for, limit=2, overlap=True)
    # two sweep values share frames, events are back to back
    t = s.with_values({})
    _, events, ranges, _ = compile_sequences([("x", s), ("y", t)], mask_for, 10)
    assert ranges == {"x": (0, 3), "y": (3, 3)}


def test_sim_dmd_plays_sequence_frames():
    import time
    from expt_automation.hardware.mosaic import SequenceEvent, SimMosaicDMD
    d = SimMosaicDMD()
    m = [np.full((800, 1280), i, np.uint8) for i in range(3)]
    d.upload_frames(m)
    d.upload_sequence([SequenceEvent(1, exposure_s=0.15), SequenceEvent(2, exposure_s=0.15)])
    d.run_sequence(0, 2, overlap=True)
    assert d.overlap and d.displayed()[0, 0] == 1
    time.sleep(0.2)
    assert d.displayed()[0, 0] == 2
    time.sleep(0.15)
    assert d.displayed() is None


def test_min_dt():
    from expt_automation.experiments.dendritic.sequence import legal_shift
    s, a, b, pa, pb = two_pulse()                     # edges 0, 10, 15, 25
    assert s.short_segments(0.1) == [] and s.check(0.1) == ""
    s.drag_edge((pa.id, FALL), 14.95)                 # 0.05 ms before b rises
    assert s.short_segments(0.1) == [(14.95, 15)] and "shorter" in s.check(0.1)
    # dragging a falling edge to 14.97: snaps onto 15 (closer than half of min dT)
    assert legal_shift([10], [0, 15, 25], 4.97, 0.1) == pytest.approx(5.0)
    # to 14.93: pushed out to 14.9
    assert legal_shift([10], [0, 15, 25], 4.93, 0.1) == pytest.approx(4.9)
    assert legal_shift([10], [0, 15, 25], 2.0, 0.1) == 2.0


def test_runner_plays_sequence_conditions(tmp_path):
    """Sequence conditions: patterns + events uploaded once, overlap mode, sweep values."""
    from PyQt5.QtCore import QEventLoop, QTimer
    from PyQt5.QtWidgets import QApplication
    from expt_automation.experiments.dendritic.experiment import Condition, ExperimentRunner, TimingParams
    from expt_automation.hardware.coolled import SimCoolLED
    from expt_automation.hardware.mosaic import SimMosaicDMD
    from expt_automation.recording import RecordingControl
    from expt_automation.roi import load_rois

    global _APP
    _APP = QApplication.instance() or QApplication([])
    rois = {r.name: r for r in load_rois(Path(__file__).resolve().parents[1]
                                         / "examples" / "dends-v2.rgn")}
    s = Sequence("pair")
    a, b = s.add_track("1"), s.add_track("2-3")
    pa = s.add_pulse(a.id, 0, 5)
    pb = s.add_pulse(b.id, 8, 5)
    s.add_constraint((pb.id, RISE), (pa.id, FALL), name="gap")

    class Rec(RecordingControl):
        infos = []

        def start_condition(self, i, c, info=None):
            self.infos.append(info)

    dmd, rec = SimMosaicDMD(), Rec()
    calls = []
    orig = dmd.run_sequence
    dmd.run_sequence = lambda *a, **k: (calls.append((a, k)), orig(*a, **k))
    conds = [Condition("1-3", 470, 5, 2, seq="pair", sweep={"gap": g}) for g in (0, 10)]
    conds.append(Condition("1", 470, 5, 1))              # an ordinary pulse condition too
    r = ExperimentRunner(SimCoolLED(), dmd, conds, rois,
                         TimingParams(pulse_ms=5, iti_s=0.01, led_settle_s=0), rec,
                         sequences={"pair": s}, overlap=True, min_dt_ms=0.1)
    result, loop = {}, QEventLoop()
    r.finished.connect(lambda ok, msg: (result.update(ok=ok, msg=msg), loop.quit()))
    QTimer.singleShot(0, r.run)
    QTimer.singleShot(10000, loop.quit)
    loop.exec_()
    assert result.get("ok"), result
    # gap 0: [1][2-3][iti]; gap 10: [1][dark][2-3][iti]; the pulse: [1][iti].
    # Frames: "1", "2-3", "" (dark). One call per condition, looped once per trial.
    assert len(dmd.frames) == 3 and len(dmd.events) == 3 + 4 + 2
    assert [c[1]["overlap"] for c in calls] == [True] * 3 and dmd.overlap
    assert [c[0][:3] for c in calls] == [(0, 3, 2), (3, 4, 2), (7, 2, 1)]
    assert rec.infos[1]["sequence"]["constraints"]["gap"]["value_ms"] == 10
    assert rec.infos[1]["sequence"]["tracks"][1]["pulses_ms"] == [[15.0, 20.0]]
    assert conds[1].span_ms == 20 and all(c.done for c in conds)
    # too-short stretches are refused before anything runs
    conds = [Condition("1-3", 470, 5, 1, seq="pair", sweep={"gap": 0.05})]
    r = ExperimentRunner(SimCoolLED(), SimMosaicDMD(), conds, rois, TimingParams(), None,
                         sequences={"pair": s}, min_dt_ms=0.1)
    result, loop = {}, QEventLoop()
    r.finished.connect(lambda ok, msg: (result.update(ok=ok, msg=msg), loop.quit()))
    QTimer.singleShot(0, r.run)
    loop.exec_()
    assert not result["ok"] and "shorter than the minimum" in result["msg"]


@pytest.mark.parametrize("overlap", [True, False])
def test_dmd_timed_conditions(overlap):
    """Each condition is one DMD sequence: stimulus + dark ITI, looped once per trial.
    The LED is switched once per condition, never during the trials."""
    from PyQt5.QtCore import QEventLoop, QTimer
    from PyQt5.QtWidgets import QApplication
    from expt_automation.experiments.dendritic.experiment import Condition, ExperimentRunner, TimingParams
    from expt_automation.hardware.coolled import SimCoolLED
    from expt_automation.hardware.mosaic import SimMosaicDMD
    from expt_automation.roi import ROI
    global _APP
    _APP = QApplication.instance() or QApplication([])
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    rois = {n: ROI(n, sq + 20 * k) for k, n in enumerate("123")}
    s = Sequence("pair")
    a, b = s.add_track("1"), s.add_track("2-3")
    s.add_pulse(a.id, 0, 5)
    s.add_pulse(b.id, 8, 5)
    dmd, led = SimMosaicDMD(), SimCoolLED()
    calls, led_on = [], []
    orig = dmd.run_sequence
    dmd.run_sequence = lambda *a, **k: (calls.append((a, k)), orig(*a, **k))
    orig_on = led.set_on
    led.set_on = lambda ch, on: (led_on.append(on), orig_on(ch, on))
    conds = [Condition("1-3", 470, 5, 3, seq="pair"), Condition("1", 470, 5, 4)]
    t = TimingParams(pulse_ms=5, iti_s=0.05, led_settle_s=0, inter_condition_s=0)
    r = ExperimentRunner(led, dmd, conds, rois, t, None, sequences={"pair": s},
                         overlap=overlap, min_dt_ms=0.1)
    rows = []
    r.trial_done.connect(lambda i, k, n: rows.append((i, k)))
    result, loop = {}, QEventLoop()
    r.finished.connect(lambda ok, msg: (result.update(ok=ok, msg=msg), loop.quit()))
    QTimer.singleShot(0, r.run)
    QTimer.singleShot(10000, loop.quit)
    loop.exec_()
    assert result.get("ok"), result
    # one run_sequence per condition, looped ntrials times
    assert [c[0][2] for c in calls] == [3, 4]
    # LED: on once per condition (plus the offs), nothing per trial
    assert led_on.count(True) == 2
    assert rows == [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (1, 4)]
    # every condition's events end with the ITI dark on the all-off frame
    off = next(j for j, m in enumerate(dmd.frames) if not m.any())
    for (start, n, _), _k in calls:
        evs = dmd.events[start:start + n]
        assert evs[-1].frame_index == off
        total = sum(e.cycle_count * (e.exposure_s + e.gap_s) for e in evs)
        stim = 0.013 if n > 2 else 0.005
        assert total == pytest.approx(stim + 0.05, abs=1e-9)


def test_fit_events_splits_long_dark():
    from expt_automation.hardware.mosaic import SequenceEvent, fit_events
    ev = [SequenceEvent(0, exposure_s=0.01), SequenceEvent(1, exposure_s=25.0)]
    for overlap in (True, False):
        out = fit_events(ev, overlap, (1e-4, 10.0), (2e-5, 10.0))
        assert out[1].cycle_count == 3
        assert sum(e.cycle_count * (e.exposure_s + (0 if overlap else e.gap_s))
                   for e in out) == pytest.approx(25.01)


class _StrictAtcore:
    """Fake atcore with a real device's habit: SequenceGapTime must be >= a minimum
    above 0 (also in overlap mode, where the device ignores it)."""
    RANGES = {"SequenceExposureTime": (1e-4, 100.0), "SequenceGapTime": (2e-5, 100.0)}

    def __init__(self):
        self.uploaded, self.cur, self.overlap = [], {}, None

    def __getattr__(self, name):
        return lambda *a: 0

    def AT_SetFloat(self, h, feat, val):
        lo, hi = self.RANGES.get(feat, (-1e9, 1e9))
        if not lo <= val <= hi:
            return 6
        self.cur[feat] = val
        return 0

    def AT_GetFloatMin(self, h, feat, ref):
        ref._obj.value = self.RANGES[feat][0]
        return 0

    def AT_GetFloatMax(self, h, feat, ref):
        ref._obj.value = self.RANGES[feat][1]
        return 0

    def AT_SetBool(self, h, feat, val):
        self.overlap = bool(val)
        return 0

    def AT_Command(self, h, cmd):
        if cmd == "UploadSequenceEvent":
            self.uploaded.append((self.cur["SequenceExposureTime"], self.cur["SequenceGapTime"]))
        return 0


@pytest.mark.parametrize("overlap", [True, False])
def test_swept_pair_uploads_within_dmd_limits(overlap):
    """Two 10 ms pulses, rising-edge constraint swept -10:2.5:10 ms (the reported case:
    a gap of 0 was refused with AT_ERR_OUTOFRANGE)."""
    import threading
    from expt_automation.experiments.dendritic.experiment import parse_power_list
    from expt_automation.hardware.mosaic import MosaicDMD, SequenceEvent
    s = Sequence("pair")
    a, b = s.add_track("1"), s.add_track("2")
    pa = s.add_pulse(a.id, 0, 10)
    pb = s.add_pulse(b.id, 5, 10)
    s.add_constraint((pb.id, RISE), (pa.id, RISE), name="dt")
    values = parse_power_list("-10:2.5:10")
    assert values == [-10, -7.5, -5, -2.5, 0, 2.5, 5, 7.5, 10]
    items = [(v, s.with_values({"dt": v})) for v in values]
    def mask_for(on, seq):
        return on, np.full((2, 2), len(on), np.uint8)
    _, events, ranges, _ = compile_sequences(items, mask_for, 100, overlap=overlap)

    d = object.__new__(MosaicDMD)
    d.lib, d.handle, d.lock, d.overlap = _StrictAtcore(), 1, threading.Lock(), False
    d.abort = lambda: None
    d.upload_sequence([SequenceEvent(f, exposure_s=e / 1000, gap_s=g / 1000)
                       for f, e, g in events], overlap=overlap)
    assert d.lib.overlap is overlap and len(d.lib.uploaded) == len(events)
    for v in values:                     # each sequence still lasts what was drawn
        first, n = ranges[v]
        span = sum(e + g for e, g in d.lib.uploaded[first:first + n])
        if overlap:
            span = sum(e for e, _ in d.lib.uploaded[first:first + n])   # gaps ignored
        assert span * 1000 == pytest.approx(10 + abs(v), abs=1e-6)
    played = sum(e.exposure_s + e.gap_s for e in d.events)
    assert played * 1000 == pytest.approx(sum(10 + abs(v) for v in values), abs=1e-6)


def test_fit_events_errors():
    from expt_automation.hardware.mosaic import DeviceError, SequenceEvent, fit_events
    ev = [SequenceEvent(0, exposure_s=1e-4, gap_s=0.0)]
    assert fit_events(ev, True, (1e-4, 1), (2e-5, 1))[0].gap_s == 2e-5
    with pytest.raises(DeviceError, match="overlap"):        # no room for the gap
        fit_events(ev, False, (1e-4, 1), (2e-5, 1))
