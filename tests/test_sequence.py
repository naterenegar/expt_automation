"""ROI sequences: constraints, edits, sweeps and compilation to DMD events."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dendritic_stim.sequence import (FALL, RISE, ConstraintError, Sequence,  # noqa: E402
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
    from dendritic_stim.hardware.mosaic import SequenceEvent, SimMosaicDMD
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
    from dendritic_stim.sequence import legal_shift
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
    from dendritic_stim.experiment import Condition, ExperimentRunner, TimingParams
    from dendritic_stim.hardware.coolled import SimCoolLED
    from dendritic_stim.hardware.mosaic import SimMosaicDMD
    from dendritic_stim.recording import RecordingControl
    from dendritic_stim.roi import load_rois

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
    # gap 0: [1][2-3] back to back; gap 10: [1][dark][2-3]. Frames: "1", "2-3", "" (dark)
    assert len(dmd.frames) == 3 and len(dmd.events) == 2 + 3
    assert [c[1]["overlap"] for c in calls] == [True] * 4 and dmd.overlap
    assert calls[0][0][:2] == (0, 2) and calls[2][0][:2] == (2, 3)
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
