"""Experiment model (conditions), planning helpers and the threaded runner."""
from __future__ import annotations

import csv
import random
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import QObject, pyqtSignal

from .hardware.mosaic import FRAME_MEMORY_LIMIT
from .hardware.coolled import lines_by_wavelength
from .recording import RecordingControl
from .roi import ROI, parse_roi_set, set_mask

LOG_DIR = Path.home() / ".dendritic_stim" / "logs"


@dataclass
class Condition:
    roi: str          # an ROI name, or a set stimulated together: "3-5,7-9" (masks OR'ed)
    wavelength: int   # LED wavelength in nm (mapped to a pE-800 channel only at run time)
    power: float      # percent
    ntrials: int
    done: bool = False


@dataclass
class TimingParams:
    pulse_ms: float = 10.0
    iti_s: float = 2.0
    inter_condition_s: float = 5.0
    led_settle_s: float = 0.2
    led_per_trial: bool = True   # gate LED around each DMD pulse (less stray light)
    extra_per_condition_s: float = 0.0   # e.g. ephys recording before/after + ssh overhead


def generate_conditions(roi_names: list[str], powers: dict[int, list[float]], ntrials: int,
                        order: str = "roi", seed: int | None = None) -> list[Condition]:
    """powers: {wavelength_nm: [percent, ...]}
    order: 'roi'    -> for each ROI, all wavelengths (ascending) and powers (ascending)
              'power'  -> for each LED power, all ROIs
              'random' -> shuffled"""
    combos = [(nm, p) for nm in sorted(powers) for p in sorted(powers[nm])]
    if order == "power":
        conds = [Condition(r, nm, p, ntrials) for nm, p in combos for r in roi_names]
    else:
        conds = [Condition(r, nm, p, ntrials) for r in roi_names for nm, p in combos]
    if order == "random":
        random.Random(seed).shuffle(conds)
    return conds


def parse_power_list(text: str) -> list[float]:
    """'1,3,5,10' or '1 3 5' or '1:5:20' (start:step:stop inclusive)."""
    text = text.strip()
    if not text:
        return []
    if ":" in text and "," not in text:
        a, step, b = (float(t) for t in text.split(":"))
        n = int(round((b - a) / step)) + 1
        return [round(a + i * step, 1) for i in range(max(n, 0))]
    return [float(t) for t in text.replace(",", " ").split()]


# Measured-ish command overheads (serial round trips at 9600 baud, DMD USB calls).
LED_CMD_S = 0.01
DMD_TRIAL_OVERHEAD_S = 0.005


def condition_duration(c: Condition, t: TimingParams) -> float:
    # trials are scheduled start-to-start, so overhead only matters if it exceeds the ITI
    overhead = DMD_TRIAL_OVERHEAD_S + (2 * LED_CMD_S if t.led_per_trial else 0)
    per_trial = t.pulse_ms / 1000 + max(t.iti_s, overhead)
    setup = 3 * LED_CMD_S + t.led_settle_s
    return setup + c.ntrials * per_trial + t.inter_condition_s + t.extra_per_condition_s


def estimate_runtime(conds: list[Condition], t: TimingParams, only_remaining=False) -> float:
    return sum(condition_duration(c, t) for c in conds if not (only_remaining and c.done))


def repetitions(conds: list[Condition]) -> list[tuple[int, int]]:
    """(n, total) per condition: it is the n-th of `total` identical conditions (same ROI
    set, wavelength, power and trials) in the whole list. Counted over the full list,
    done ones included, so numbers stay the same when an aborted run is resumed."""
    key = lambda c: (c.roi, c.wavelength, float(c.power), c.ntrials)  # noqa: E731
    total: dict = {}
    for c in conds:
        total[key(c)] = total.get(key(c), 0) + 1
    seen: dict = {}
    out = []
    for c in conds:
        seen[key(c)] = seen.get(key(c), 0) + 1
        out.append((seen[key(c)], total[key(c)]))
    return out


def save_conditions(path: str | Path, conds: list[Condition]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["roi", "wavelength_nm", "power", "ntrials", "done"])
        w.writeheader()
        for c in conds:
            w.writerow({"roi": c.roi, "wavelength_nm": c.wavelength, "power": c.power,
                        "ntrials": c.ntrials, "done": c.done})


def load_conditions(path: str | Path) -> list[Condition]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and "wavelength_nm" not in rows[0]:
        raise ValueError("Not a condition list (expected a 'wavelength_nm' column)")
    return [Condition(r["roi"], int(float(r["wavelength_nm"])), float(r["power"]),
                      int(r["ntrials"]), str(r.get("done", "")).lower() == "true")
            for r in rows]


def fmt_duration(sec: float) -> str:
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


class ExperimentRunner(QObject):
    """Runs in a worker QThread. Talks to the devices directly; the GUI's polling
    is safe because each serial driver serialises access with a lock."""

    condition_started = pyqtSignal(int)
    condition_finished = pyqtSignal(int)
    trial_done = pyqtSignal(int, int, int)       # cond idx, trial #, total trials done
    log = pyqtSignal(str)
    finished = pyqtSignal(bool, str)             # completed?, message

    def __init__(self, led, dmd, conds: list[Condition], rois: dict[str, ROI],
                 timing: TimingParams, recording: RecordingControl | None = None,
                 transform=None):
        super().__init__()
        self.led, self.dmd, self.conds, self.rois = led, dmd, conds, rois
        self.transform = transform      # camera -> DMD calibration (3x3) or None
        self.t = timing
        self.rec = recording or RecordingControl()
        self._abort = threading.Event()
        self._pause = threading.Event()

    # --- control from GUI thread ---
    def abort(self):
        self._abort.set()

    def set_paused(self, paused: bool):
        (self._pause.set if paused else self._pause.clear)()

    # --- helpers ---
    def _sleep(self, sec: float):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            if self._abort.is_set():
                raise _Aborted
            time.sleep(min(0.01, max(0.0, end - time.monotonic())))

    def _wait_if_paused(self):
        if self._pause.is_set():
            self.log.emit("Paused (between trials)")
            while self._pause.is_set():
                if self._abort.is_set():
                    raise _Aborted
                time.sleep(0.05)
            self.log.emit("Resumed")

    def run(self):
        led, dmd = self.led, self.dmd
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        run_id = f"run_{datetime.now():%Y%m%d_%H%M%S}"
        log_path = LOG_DIR / f"{run_id}.csv"
        completed = False
        todo = [i for i, c in enumerate(self.conds) if not c.done]
        try:
            # each condition's ROI field is an ROI set ("3-5,7-9"): one mask = their OR
            members, bad = {}, []
            for spec in dict.fromkeys(self.conds[i].roi for i in todo):
                try:
                    members[spec] = parse_roi_set(spec, self.rois)
                except ValueError as exc:
                    bad.append(f"'{spec}': {exc}")
            if bad:
                raise RuntimeError("Conditions reference unknown ROIs: " + "; ".join(bad))
            needed = list(members)
            reps = repetitions(self.conds)
            chan = {nm: ch for nm, ch in reversed(lines_by_wavelength(led.wavelengths))}
            absent = sorted({self.conds[i].wavelength for i in todo} - set(chan))
            if absent:
                raise RuntimeError("The LED has no line at " +
                                   ", ".join(f"{nm} nm" for nm in absent))
            use_frame_memory = len(needed) <= FRAME_MEMORY_LIMIT
            masks = {r: set_mask([self.rois[n] for n in members[r]], dmd.width, dmd.height,
                                 self.transform) for r in needed}
            frame_idx = {}
            if use_frame_memory:
                self.log.emit(f"Uploading {len(needed)} mask(s) to DMD frame memory")
                dmd.upload_frames([masks[r] for r in needed])
                frame_idx = {r: i for i, r in enumerate(needed)}
            else:
                self.log.emit(f"{len(needed)} masks > {FRAME_MEMORY_LIMIT}: using DMD Live mode")
            if use_frame_memory:
                dmd.prepare_frames(self.t.pulse_ms / 1000.0)
            led.all_off()
            self.rec.set_logger(self.log.emit)
            self.rec.start_run(run_id, [self.conds[i] for i in todo], {
                "stim_log": str(log_path),
                "timing": self._timing_info(),
                "dmd": {"width": dmd.width, "height": dmd.height,
                        "frame_memory": use_frame_memory},
                "camera_to_dmd": (None if self.transform is None
                                  else [list(map(float, r)) for r in self.transform]),
            })

            total_trials = 0
            with open(log_path, "w", newline="") as fh:
                w = csv.writer(fh)
                # unix_time is wall clock, for aligning with recordings made on other PCs
                w.writerow(["time_iso", "unix_time", "event", "cond", "roi",
                            "wavelength_nm", "power", "trial"])
                fh.flush()
                for i in todo:
                    c = self.conds[i]
                    wl, ch = c.wavelength, chan[c.wavelength]
                    self._wait_if_paused()
                    if self._abort.is_set():
                        raise _Aborted
                    self.condition_started.emit(i)
                    self.log.emit(f"Condition {i + 1}: ROI {c.roi}, {wl} nm "
                                  f"{c.power:g}% x{c.ntrials}")
                    info = self._condition_info(run_id, i, ch,
                                                [self.rois[n] for n in members[c.roi]],
                                                masks[c.roi])
                    info.update(zip(("repetition", "repetitions"), reps[i]))
                    info["timing"] = self._timing_info()
                    # the recording starts (and is confirmed running) before any light
                    self.rec.start_condition(i, c, info)
                    w.writerow([datetime.now().isoformat(), time.time(), "record_start",
                                i + 1, c.roi, wl, c.power, ""])
                    self._sleep(self.rec.pre_s)
                    info["condition_start_unix"] = time.time()
                    w.writerow([datetime.now().isoformat(), time.time(), "condition_start",
                                i + 1, c.roi, wl, c.power, ""])

                    led.set_intensity(ch, c.power)
                    led.select(ch, True)
                    if not self.t.led_per_trial:
                        led.set_on(ch, True)
                    self._sleep(self.t.led_settle_s)

                    period = self.t.pulse_ms / 1000.0 + self.t.iti_s
                    for k in range(c.ntrials):
                        self._wait_if_paused()
                        t_trial = time.monotonic()
                        if self.t.led_per_trial:
                            led.set_on(ch, True)
                        ts = time.time()
                        info["pulse_unix"].append(ts)
                        if use_frame_memory:
                            dmd.fire_frame(frame_idx[c.roi])
                        else:
                            dmd.expose_live(masks[c.roi], self.t.pulse_ms / 1000.0)
                        if self.t.led_per_trial:
                            led.set_on(ch, False)
                        w.writerow([datetime.now().isoformat(), ts, "pulse", i + 1, c.roi,
                                    wl, c.power, k + 1])
                        fh.flush()
                        total_trials += 1
                        self.trial_done.emit(i, k + 1, total_trials)
                        if k < c.ntrials - 1:
                            # schedule by trial start so command overhead doesn't add up
                            self._sleep(t_trial + period - time.monotonic())

                    led.set_on(ch, False)
                    info["condition_end_unix"] = time.time()
                    self._sleep(self.rec.post_s)       # keep recording after the last pulse
                    self.rec.end_condition(i, c, info)
                    w.writerow([datetime.now().isoformat(), time.time(), "record_stop",
                                i + 1, c.roi, wl, c.power, ""])
                    fh.flush()
                    c.done = True
                    self.condition_finished.emit(i)
                    if i != todo[-1]:
                        self._sleep(self.t.inter_condition_s)
            completed = True
            self.finished.emit(True, f"Finished. Log: {log_path}")
        except _Aborted:
            self.finished.emit(False, f"Aborted by user. Log: {log_path}")
        except Exception as exc:
            self.finished.emit(False, f"Error: {type(exc).__name__}: {exc}")
        finally:
            for fn in (dmd.abort, led.all_off, lambda: self.rec.end_run(completed)):
                try:
                    fn()
                except Exception:
                    pass


    def _timing_info(self):
        t = self.t
        return {"pulse_ms": t.pulse_ms, "iti_s": t.iti_s,
                "inter_condition_s": t.inter_condition_s, "led_settle_s": t.led_settle_s,
                "led_per_trial": t.led_per_trial}

    @staticmethod
    def _condition_info(run_id, i, ch, rois, mask):
        """rois: the condition's ROIs (one, or several stimulated together)."""
        ys, xs = mask.nonzero()

        def one(roi):
            meta = {k: v for k, v in (roi.meta or {}).items()
                    if isinstance(v, (str, int, float, bool)) or v is None}
            return {"name": roi.name, "source": roi.source, "meta": meta,
                    "vertices_camera": [[round(float(x), 2), round(float(y), 2)]
                                        for x, y in roi.vertices]}
        return {
            "run_id": run_id,
            "led_channel": ch,
            "roi_members": [r.name for r in rois],
            "rois": [one(r) for r in rois],
            "mask_pixels": int(len(xs)),
            "mask_centroid_dmd": ([round(float(xs.mean()), 1), round(float(ys.mean()), 1)]
                                  if len(xs) else None),
            "pulse_unix": [],
        }


class _Aborted(Exception):
    pass
