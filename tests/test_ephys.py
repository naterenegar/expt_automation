"""Ephys coordination: the SSH rig (with a fake `ssh` that runs the command locally),
file names, the metadata file, and the order recording / stimulation in a run."""
import json
import os
import shutil
import stat
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from expt_automation.config import Settings  # noqa: E402
from expt_automation.experiments.dendritic.experiment import Condition  # noqa: E402
from expt_automation.experiments.base import ScopedSettings  # noqa: E402
from expt_automation.experiments.dendritic.naming import (DendriticNaming,  # noqa: E402
                                                          filename_fields)
from expt_automation.experiments.dendritic.settings import DendriticSettings  # noqa: E402
from expt_automation.recording import SshRecording, check_template, make_filename  # noqa: E402

def _naming(template=None):
    """The dendritic module's recording names (template set without saving)."""
    s = ScopedSettings(Settings(), "dendritic", DendriticSettings())
    if template:
        s.module.ephys_filename = template
    return DendriticNaming(s)


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
needs_posix = pytest.mark.skipif(sys.platform == "win32" or not shutil.which("setsid"),
                                 reason="needs a POSIX shell and setsid")

FAKE_SSH = """#!{py}
import os, sys
args = sys.argv[1:]
while args and args[0].startswith("-"):
    args = args[2:] if args[0] in ("-o", "-p", "-i", "-l") else args[1:]
host, cmd = args[0], args[-1]
os.execvp("sh", ["sh", "-c", cmd])
"""

# a "recording script": records until Ctrl+C, then writes its file and exits 0
RECORDER = """import signal, sys, time
out, stop = sys.argv[1], []
signal.signal(signal.SIGINT, lambda *a: stop.append(1))
print("Recording started", out, flush=True)
while not stop:
    time.sleep(0.02)
open(out, "w").write("data")
print("saved", out, flush=True)
"""


@pytest.fixture
def rig_settings(tmp_path):
    ssh = tmp_path / "fake_ssh"
    ssh.write_text(FAKE_SSH.format(py=sys.executable))
    ssh.chmod(ssh.stat().st_mode | stat.S_IEXEC)
    (tmp_path / "rec.py").write_text(RECORDER)
    s = Settings()
    s.ephys_host, s.ephys_ssh = "ephys-pc", str(ssh)
    s.ephys_command = f"cd {tmp_path} && exec {sys.executable} rec.py {{filename}}.dat"
    s.ephys_ready_pattern = "Recording started"
    s.ephys_pre_s = s.ephys_post_s = 0.2
    s.ephys_stop_timeout_s = 5
    s.ephys_remote_meta_dir = str(tmp_path / "remote_meta")
    return s


def test_filename_template():
    c = Condition("12 a", 470, 2.5, 20)
    f = filename_fields("run_x", 3, c, "A", pulse_ms=10)
    assert make_filename("c{index:03d}_roi-{roi}_{nm}nm_{power}pct", f) == \
        "c003_roi-12-a_470nm_2p5pct"
    assert make_filename("a b/c;{trials}x", f) == "a-b/c-20x"
    # directories come through; '..' and empty parts are dropped
    assert make_filename("{date}/sub dir//c{index}", f).endswith("/sub-dir/c3")
    assert make_filename("/data/../x/{roi}", f) == "/data/x/12-a"
    assert make_filename("~/rec/{nm}", f) == "~/rec/470"
    assert "/" not in make_filename("{roi}", filename_fields("r", 1, Condition("a/b", 1, 1, 1)))
    # ROI sets: commas are written as "n"
    assert make_filename("{roi}", filename_fields("r", 1, Condition("3-5,7-9", 1, 1, 1))) == "3-5n7-9"
    for roi, want in (("D3-5,D7-9", "3-5n7-9"), ("D12", "12"), ("x,5b,D2", "xn5bn2")):
        assert make_filename("{roi}", filename_fields("r", 1, Condition(roi, 1, 1, 1))) == want
    from expt_automation.hardware.ephys import quote_path
    assert quote_path("~/rec/a b") == "~/'rec/a b'" and quote_path("/d/x") == "/d/x"
    n = _naming()
    assert check_template(n.template(), n) == \
        "20260101_120005_c003_roi-3-5n7-9_470nm_2p5pct_10ms_20x"
    assert make_filename("{pulse}_{pulse_ms}", filename_fields("r", 1, c, pulse_ms=2.5)) == \
        "2p5ms_2p5"
    from expt_automation.recording import repetition_suffix
    assert repetition_suffix("x", 2, 3) == "_2" and repetition_suffix("x", 1, 1) == ""
    assert repetition_suffix("x_r{rep}", 2, 3) == ""         # placed by the template
    with pytest.raises(ValueError):
        check_template("{nope}", n)
    with pytest.raises(ValueError):       # generic names don't know the module's fields
        check_template("{roi}")
    assert check_template("{date}_c{index:03d}") == "20260101_c003"


@needs_posix
def test_ssh_rig_start_stop(rig_settings, tmp_path):
    from expt_automation.hardware.ephys import EphysRig
    rig = EphysRig(rig_settings)
    assert rig.description.startswith("ephys-pc")
    (tmp_path / "day1").mkdir()
    rec2 = rig.start("day1/sub")
    assert rig.stop(rec2) == 0 and (tmp_path / "day1" / "sub.dat").exists()
    rec3 = rig.start(f"{tmp_path}/new/deeper/abs")         # absolute: dirs are created
    assert rig.stop(rec3) == 0 and (tmp_path / "new" / "deeper" / "abs.dat").exists()
    rec = rig.start("my file")
    assert rec.pgid and rec.running and rec.ready_unix
    time.sleep(0.2)
    assert not (tmp_path / "my file.dat").exists()      # still recording
    code = rig.stop(rec)
    assert code == 0 and (tmp_path / "my file.dat").read_text() == "data"
    assert "saved" in rec.output_tail()
    rig.write_file(str(tmp_path / "sub" / "m.json"), '{"a": 1}')
    assert json.loads((tmp_path / "sub" / "m.json").read_text()) == {"a": 1}


@needs_posix
def test_ssh_rig_start_failure(rig_settings):
    from expt_automation.hardware.ephys import EphysRig
    from expt_automation.hardware.serial_port import DeviceError
    rig_settings.ephys_command = "echo boom; exit 3 # {filename}"
    rig = EphysRig(rig_settings)
    with pytest.raises(DeviceError, match="boom"):
        rig.start("x")
    assert not rig.active


class _Worker:
    def __init__(self, dev, sim):
        self.dev, self.simulated = dev, sim


class _Mgr:
    def __init__(self, dev, sim=False):
        self.w = _Worker(dev, sim)

    def dev(self, name):
        return self.w.dev

    def worker(self, name):
        return self.w


def _run(runner):
    from PyQt5.QtCore import QEventLoop, QTimer
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841
    result, loop = {}, QEventLoop()
    runner.finished.connect(lambda ok, msg: (result.update(ok=ok, msg=msg), loop.quit()))
    QTimer.singleShot(0, runner.run)
    QTimer.singleShot(20000, loop.quit)
    loop.exec_()
    return result


@needs_posix
def test_run_records_each_condition(rig_settings, tmp_path):
    from expt_automation.experiments.dendritic.experiment import ExperimentRunner, TimingParams, generate_conditions
    from expt_automation.hardware.coolled import SimCoolLED
    from expt_automation.hardware.ephys import EphysRig
    from expt_automation.hardware.mosaic import SimMosaicDMD
    from expt_automation.roi import load_rois

    rig = EphysRig(rig_settings)
    rec = SshRecording(rig_settings, _Mgr(rig), lambda: {"stage_position_um": [1, 2, 3]},
                       log_dir=tmp_path / "logs", naming=_naming())
    led, dmd = SimCoolLED(), SimMosaicDMD()
    lit = []                       # (time, any LED on) to check light vs recording
    orig_on, orig_sel = led.set_on, led.select
    led.set_on = lambda ch, on: (lit.append((time.time(), "on", on)), orig_on(ch, on))
    led.select = lambda ch, on: (lit.append((time.time(), "sel", on)), orig_sel(ch, on))
    rois = {r.name: r for r in load_rois(EXAMPLES / "dends-v2.rgn")}
    conds = generate_conditions(list(rois)[:2], {470: [5]}, 3)
    t = TimingParams(pulse_ms=5, iti_s=0.05, inter_condition_s=0.01, led_settle_s=0,
                     extra_per_condition_s=rec.overhead_s)
    result = _run(ExperimentRunner(led, dmd, conds, rois, t, rec))
    assert result.get("ok"), result

    doc = json.loads(rec.meta_path.read_text())
    assert doc["completed"] and doc["run"]["stage_position_um"] == [1, 2, 3]
    names = list(doc["recordings"])
    assert len(names) == 2 and all(f"_c{i:03d}_" in n for i, n in zip((1, 2), names))
    assert all(n.endswith("_470nm_5pct_5ms_3x") for n in names)
    for n, e in doc["recordings"].items():
        assert e["status"] == "complete" and e["exit_code"] == 0
        assert (tmp_path / f"{n}.dat").exists()            # the script saved its file
        assert len(e["pulse_unix"]) == 3 and e["rois"][0]["vertices_camera"]
        # recording runs >= pre_s before the first light and >= post_s after the last
        light = [ts for ts, kind, on in lit if on and e["record_ready_unix"] <= ts
                 <= e["record_stop_unix"]]
        assert e["record_ready_unix"] + 0.2 <= min(light) + 0.01
        assert e["pulse_unix"][-1] + 0.2 <= e["record_stop_unix"]
    # no light outside a recording
    spans = [(e["record_ready_unix"], e["record_stop_unix"])
             for e in doc["recordings"].values()]
    for ts, kind, on in lit:
        if on:
            assert any(a <= ts <= b for a, b in spans), (ts, kind)
    remote = Path(rig_settings.ephys_remote_meta_dir) / rec.meta_path.name
    assert json.loads(remote.read_text())["recordings"].keys() == doc["recordings"].keys()


@needs_posix
def test_failed_recording_stops_run_before_light(rig_settings, tmp_path):
    from expt_automation.experiments.dendritic.experiment import ExperimentRunner, TimingParams, generate_conditions
    from expt_automation.hardware.coolled import SimCoolLED
    from expt_automation.hardware.ephys import EphysRig
    from expt_automation.hardware.mosaic import SimMosaicDMD
    from expt_automation.roi import load_rois

    rig = EphysRig(rig_settings)
    rig_settings.ephys_command = "echo no disk; exit 1 # {filename}"
    rec = SshRecording(rig_settings, _Mgr(rig), log_dir=tmp_path / "logs", naming=_naming())
    led, dmd = SimCoolLED(), SimMosaicDMD()
    fired = []
    orig = dmd.fire_frame
    dmd.fire_frame = lambda i: (fired.append(i), orig(i))
    rois = {r.name: r for r in load_rois(EXAMPLES / "dends-v2.rgn")}
    conds = generate_conditions(list(rois)[:1], {470: [5]}, 2)
    result = _run(ExperimentRunner(led, dmd, conds, rois, TimingParams(led_settle_s=0), rec))
    assert not result["ok"] and "no disk" in result["msg"]
    assert not fired and not conds[0].done
    doc = json.loads(rec.meta_path.read_text())
    (entry,) = doc["recordings"].values()
    assert entry["status"] == "failed_to_start" and doc["completed"] is False


def test_simulated_rig_writes_metadata(tmp_path):
    from expt_automation.hardware.ephys import SimEphysRig
    s = Settings()
    rec = SshRecording(s, _Mgr(SimEphysRig(s), sim=True), log_dir=tmp_path, naming=_naming())
    assert rec.check_ready()[0]
    rec.start_run("run_1", [])
    c = Condition("3", 555, 10, 5)
    rec.start_condition(0, c, {"led_channel": "E", "timing": {"pulse_ms": 10},
                               "pulse_unix": []})
    rec.end_condition(0, c, {"pulse_unix": [1.0, 2.0]})
    rec.end_run(True)
    doc = json.loads((tmp_path / "run_1_recordings.json").read_text())
    (name, e), = doc["recordings"].items()
    assert "_c001_roi-3_555nm_10pct_10ms_5x" in name and e["pulses_done"] == 2
    assert doc["ephys_host"] == "simulated"


@needs_posix
def test_roi_set_condition(rig_settings, tmp_path):
    """One condition stimulating ROIs 1-2 and 4 together: OR'ed mask, set in the name."""
    import numpy as np
    from expt_automation.experiments.dendritic.experiment import ExperimentRunner, TimingParams
    from expt_automation.hardware.coolled import SimCoolLED
    from expt_automation.hardware.ephys import EphysRig
    from expt_automation.hardware.mosaic import SimMosaicDMD
    from expt_automation.roi import load_rois, roi_mask

    rig = EphysRig(rig_settings)
    rec = SshRecording(rig_settings, _Mgr(rig), log_dir=tmp_path / "logs",
                       naming=_naming("c{index}_roi-{roi}"))
    led, dmd = SimCoolLED(), SimMosaicDMD()
    rois = {r.name: r for r in load_rois(EXAMPLES / "dends-v2.rgn")}
    names = list(rois)
    spec = f"{names[0]}-{names[1]},{names[3]}"          # e.g. "1-2,4"
    uploaded = []
    orig = dmd.upload_frames
    dmd.upload_frames = lambda frames: (uploaded.extend(frames), orig(frames))
    conds = [Condition(spec, 470, 5, 2)]
    result = _run(ExperimentRunner(led, dmd, conds, rois,
                                   TimingParams(pulse_ms=5, iti_s=0.02, led_settle_s=0), rec))
    assert result.get("ok"), result
    want = np.zeros_like(uploaded[0])
    for n in (names[0], names[1], names[3]):
        want |= roi_mask(rois[n], dmd.width, dmd.height)
    # the set's mask, and the all-off frame for the dark inter-trial interval
    assert len(uploaded) == 2 and np.array_equal(uploaded[0] > 0, want > 0)
    assert not uploaded[1].any()
    doc = json.loads(rec.meta_path.read_text())
    (name, e), = doc["recordings"].items()
    assert name == f"c1_roi-{spec.replace(',', 'n')}" and (tmp_path / f"{name}.dat").exists()
    assert e["roi_members"] == [names[0], names[1], names[3]] and len(e["rois"]) == 3
    assert e["roi"] == spec


def test_repetitions():
    from expt_automation.experiments.dendritic.experiment import repetitions
    a, b = Condition("3-5", 470, 5, 10), Condition("3-5", 470, 10, 10)
    conds = [a, b, Condition("3-5", 470, 5.0, 10), a, Condition("3-5", 470, 5, 20)]
    assert repetitions(conds) == [(1, 3), (1, 1), (2, 3), (3, 3), (1, 1)]


@needs_posix
def test_repeated_conditions_get_suffix(rig_settings, tmp_path):
    from expt_automation.experiments.dendritic.experiment import ExperimentRunner, TimingParams
    from expt_automation.hardware.coolled import SimCoolLED
    from expt_automation.hardware.ephys import EphysRig
    from expt_automation.hardware.mosaic import SimMosaicDMD
    from expt_automation.roi import load_rois

    rig = EphysRig(rig_settings)
    rec = SshRecording(rig_settings, _Mgr(rig), log_dir=tmp_path / "logs",
                       naming=_naming("roi-{roi}_{nm}nm_{power}pct_{pulse}"))
    rois = {r.name: r for r in load_rois(EXAMPLES / "dends-v2.rgn")}
    conds = [Condition("1", 470, 5, 1), Condition("2", 470, 5, 1),
             Condition("1", 470, 5, 1)]
    conds[0].done = True             # resumed run: numbering still counts the done one
    t = TimingParams(pulse_ms=10, iti_s=0.01, led_settle_s=0)
    result = _run(ExperimentRunner(SimCoolLED(), SimMosaicDMD(), conds, rois, t, rec))
    assert result.get("ok"), result
    doc = json.loads(rec.meta_path.read_text())
    assert list(doc["recordings"]) == ["roi-2_470nm_5pct_10ms", "roi-1_470nm_5pct_10ms_2"]
    e = doc["recordings"]["roi-1_470nm_5pct_10ms_2"]
    assert (e["repetition"], e["repetitions"]) == (2, 2)
