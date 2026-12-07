"""Experiment model (conditions), planning helpers and the threaded runner."""
from __future__ import annotations

import csv
import json
import random
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import QObject, pyqtSignal

from .hardware.mosaic import FRAME_MEMORY_LIMIT, SequenceEvent
from .hardware.coolled import lines_by_wavelength
from .recording import RecordingControl
from .roi import ROI, format_roi_set, parse_roi_set, set_mask
from .sequence import Sequence, compile_sequences

LOG_DIR = Path.home() / ".dendritic_stim" / "logs"


@dataclass
class Condition:
    roi: str          # an ROI name, or a set stimulated together: "3-5,7-9" (masks OR'ed)
    wavelength: int   # LED wavelength in nm (mapped to a pE-800 channel only at run time)
    power: float      # percent
    ntrials: int
    done: bool = False
    # ROI sequence (Sequences tab): each trial plays it once instead of one DMD pulse.
    # roi is then the union of its ROIs; sweep sets constraint values ({name: ms}).
    seq: str = ""
    sweep: dict = field(default_factory=dict)
    span_ms: float = 0.0   # length of the (swept) sequence, for run-time estimates

    def stim_key(self):
        return (self.roi, self.seq, tuple(sorted((k, float(v)) for k, v in self.sweep.items())))

    def label(self) -> str:
        if not self.seq:
            return self.roi
        sw = ", ".join(f"{k} = {float(v):g} ms" for k, v in self.sweep.items())
        return f"{self.seq}" + (f" ({sw})" if sw else "")


@dataclass
class TimingParams:
    pulse_ms: float = 10.0
    iti_s: float = 2.0
    inter_condition_s: float = 5.0
    led_settle_s: float = 0.2
    led_per_trial: bool = True   # gate LED around each DMD pulse (less stray light)
    extra_per_condition_s: float = 0.0   # e.g. ephys recording before/after + ssh overhead
    # True: each condition is one DMD sequence (stimulus + dark ITI, looped ntrials times),
    # so the DMD times every trial. The LED then stays on for the whole condition.
    dmd_timed: bool = True


def generate_conditions(roi_names: list[str], powers: dict[int, list[float]], ntrials: int,
                        order: str = "roi", seed: int | None = None) -> list[Condition]:
    """powers: {wavelength_nm: [percent, ...]}
    order: 'roi'    -> for each ROI, all wavelengths (ascending) and powers (ascending)
              'power'  -> for each LED power, all ROIs
              'random' -> shuffled"""
    combos = [(nm, p) for nm in sorted(powers) for p in sorted(powers[nm])]
    # an item is an ROI name / set, or a Condition used as template (sequence stimuli)
    stims = [r if isinstance(r, Condition) else Condition(r, 0, 0, 0) for r in roi_names]
    make = lambda st, nm, p: replace(st, wavelength=nm, power=p, ntrials=ntrials,  # noqa
                                     done=False, sweep=dict(st.sweep))
    if order == "power":
        conds = [make(st, nm, p) for nm, p in combos for st in stims]
    else:
        conds = [make(st, nm, p) for st in stims for nm, p in combos]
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
        return [round(a + i * step, 6) for i in range(max(n, 0))]
    return [float(t) for t in text.replace(",", " ").split()]


# Measured-ish command overheads (serial round trips at 9600 baud, DMD USB calls).
LED_CMD_S = 0.01
DMD_TRIAL_OVERHEAD_S = 0.005


def condition_duration(c: Condition, t: TimingParams) -> float:
    stim_ms = c.span_ms if c.seq else t.pulse_ms
    if t.dmd_timed:          # the DMD plays stimulus + ITI for every trial, the last too
        per_trial = stim_ms / 1000 + t.iti_s
    else:
        # trials are scheduled start-to-start: overhead only matters if it exceeds the ITI
        overhead = DMD_TRIAL_OVERHEAD_S + (2 * LED_CMD_S if t.led_per_trial else 0)
        per_trial = stim_ms / 1000 + max(t.iti_s, overhead)
    setup = 3 * LED_CMD_S + t.led_settle_s
    return setup + c.ntrials * per_trial + t.inter_condition_s + t.extra_per_condition_s


def estimate_runtime(conds: list[Condition], t: TimingParams, only_remaining=False) -> float:
    return sum(condition_duration(c, t) for c in conds if not (only_remaining and c.done))


def repetitions(conds: list[Condition]) -> list[tuple[int, int]]:
    """(n, total) per condition: it is the n-th of `total` identical conditions (same ROI
    set, wavelength, power and trials) in the whole list. Counted over the full list,
    done ones included, so numbers stay the same when an aborted run is resumed."""
    key = lambda c: (c.stim_key(), c.wavelength, float(c.power), c.ntrials)  # noqa: E731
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
        w = csv.DictWriter(f, fieldnames=["roi", "wavelength_nm", "power", "ntrials", "done",
                                          "sequence", "sweep"])
        w.writeheader()
        for c in conds:
            w.writerow({"roi": c.roi, "wavelength_nm": c.wavelength, "power": c.power,
                        "ntrials": c.ntrials, "done": c.done, "sequence": c.seq,
                        "sweep": json.dumps(c.sweep) if c.sweep else ""})


def load_conditions(path: str | Path) -> list[Condition]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and "wavelength_nm" not in rows[0]:
        raise ValueError("Not a condition list (expected a 'wavelength_nm' column)")
    return [Condition(r["roi"], int(float(r["wavelength_nm"])), float(r["power"]),
                      int(r["ntrials"]), str(r.get("done", "")).lower() == "true",
                      seq=r.get("sequence") or "",
                      sweep=json.loads(r["sweep"]) if r.get("sweep") else {})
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
                 transform=None, sequences: dict | None = None, overlap: bool = True,
                 min_dt_ms: float = 0.1):
        super().__init__()
        self.sequences = sequences or {}    # name -> Sequence (for sequence conditions)
        self.overlap, self.min_dt_ms = overlap, min_dt_ms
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
            # sequence conditions: the swept copy of each sequence
            played = {}                                   # stim_key -> Sequence
            for i in todo:
                c = self.conds[i]
                if c.seq and c.stim_key() not in played:
                    if c.seq not in self.sequences:
                        raise RuntimeError(f"No sequence named '{c.seq}' (Sequences tab)")
                    sq = self.sequences[c.seq].with_values(c.sweep)
                    problem = sq.check(self.min_dt_ms)
                    if problem:
                        raise RuntimeError(f"Sequence {problem}"
                                           + (f" with {c.label()}" if c.sweep else ""))
                    for t in sq.tracks:
                        parse_roi_set(t.roi, self.rois)    # raises for unknown ROIs
                    played[c.stim_key()] = sq
                    c.span_ms = sq.duration_ms()
            needed = list(dict.fromkeys(self.conds[i].roi for i in todo
                                        if not self.conds[i].seq))
            reps = repetitions(self.conds)
            chan = {nm: ch for nm, ch in reversed(lines_by_wavelength(led.wavelengths))}
            absent = sorted({self.conds[i].wavelength for i in todo} - set(chan))
            if absent:
                raise RuntimeError("The LED has no line at " +
                                   ", ".join(f"{nm} nm" for nm in absent))
            W, H = dmd.width, dmd.height
            mask_cache: dict = {}

            def mask_of(names):                           # one frame per ROI combination
                key = format_roi_set(names) if names else ""
                if key not in mask_cache:
                    mask_cache[key] = set_mask([self.rois[n] for n in names], W, H,
                                               self.transform)
                return key, mask_cache[key]

            def seq_mask(on, sq):
                names: list = []
                for t in sq.tracks:
                    if t.id in on:
                        names += [n for n in parse_roi_set(t.roi, self.rois) if n not in names]
                return mask_of(names)

            masks = {r: mask_of(members[r])[1] for r in needed}
            hw = self.t.dmd_timed
            if hw:
                # a single pulse is a one-track sequence; every condition then plays as
                # one DMD sequence: stimulus, then the ITI dark, looped once per trial
                for i in todo:
                    c = self.conds[i]
                    if not c.seq and c.stim_key() not in played:
                        sq = Sequence(f"pulse {c.roi}")
                        sq.add_pulse(sq.add_track(c.roi).id, 0.0, self.t.pulse_ms)
                        played[c.stim_key()] = sq
                needed = []
            frame_idx, seq_ranges = {}, {}
            frames, events = [], []
            if played:
                try:
                    frames, events, seq_ranges, keys = compile_sequences(
                        list(played.items()), seq_mask, FRAME_MEMORY_LIMIT, self.overlap,
                        tail_ms=self.t.iti_s * 1000 if hw else 0.0)
                except ValueError as exc:
                    raise RuntimeError(str(exc) + (" (turn off 'Time trials on the DMD' to "
                                                   "use Live mode)" if hw else "")) from None
                frame_idx = {k: j for j, k in enumerate(keys)}
            for r in needed:                              # ROI-set conditions' masks
                key = mask_of(members[r])[0]
                if key not in frame_idx:
                    frame_idx[key] = len(frames)
                    frames.append(masks[r])
                frame_idx[r] = frame_idx[key]
            use_frame_memory = len(frames) <= FRAME_MEMORY_LIMIT
            if not use_frame_memory and played:
                raise RuntimeError(f"{len(frames)} DMD patterns needed; frame memory holds "
                                   f"{FRAME_MEMORY_LIMIT} (sequences need frame memory)")
            if use_frame_memory:
                self.log.emit(f"Uploading {len(frames)} mask(s) to DMD frame memory")
                dmd.upload_frames(frames)
            else:
                self.log.emit(f"{len(frames)} masks > {FRAME_MEMORY_LIMIT}: using DMD Live mode")
            if events:
                self.log.emit(f"Uploading {len(events)} sequence event(s), overlap mode "
                              f"{'on' if self.overlap else 'off'}")
                dmd.upload_sequence([SequenceEvent(f, exposure_s=e / 1000, gap_s=g / 1000)
                                     for f, e, g in events], overlap=self.overlap)
            if use_frame_memory and needed:
                dmd.prepare_frames(self.t.pulse_ms / 1000.0)
            led.all_off()
            if hw:
                self.log.emit("Trials are timed by the DMD: one sequence per condition "
                              f"({self.t.iti_s:g} s dark after each stimulus); the LED "
                              "stays on for each condition")
            self.rec.set_logger(self.log.emit)
            self.rec.start_run(run_id, [self.conds[i] for i in todo], {
                "stim_log": str(log_path),
                "timing": self._timing_info(),
                "dmd": {"width": dmd.width, "height": dmd.height,
                        "frame_memory": use_frame_memory, "overlap_mode": self.overlap,
                        "patterns": len(frames), "sequence_events": len(events)},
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
                    self.log.emit(f"Condition {i + 1}: "
                                  + (f"sequence {c.label()}, ROIs {c.roi}" if c.seq
                                     else f"ROI {c.roi}") + f", {wl} nm {c.power:g}% "
                                  f"x{c.ntrials}")
                    sq = played.get(c.stim_key()) if c.seq else None
                    info = self._condition_info(run_id, i, ch,
                                                [self.rois[n] for n in members[c.roi]],
                                                None if sq else masks[c.roi])
                    info.update(zip(("repetition", "repetitions"), reps[i]))
                    info["timing"] = self._timing_info()
                    if sq is not None:
                        info["sequence"] = sq.resolved()
                        info["sweep"] = dict(c.sweep)
                        info["dmd_overlap_mode"] = self.overlap
                    elif played and use_frame_memory and not hw:
                        dmd.prepare_frames(self.t.pulse_ms / 1000.0)   # after a sequence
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
                    if hw or not self.t.led_per_trial:
                        led.set_on(ch, True)
                    self._sleep(self.t.led_settle_s)

                    stim_s = (sq.duration_ms() if sq else self.t.pulse_ms) / 1000.0
                    period = stim_s + self.t.iti_s
                    if hw:
                        total_trials = self._run_dmd_timed(
                            dmd, seq_ranges[c.stim_key()], i, c, period, info, w, fh,
                            "sequence" if c.seq else "pulse", total_trials)
                    for k in range(c.ntrials if not hw else 0):
                        self._wait_if_paused()
                        if self.t.led_per_trial:
                            led.set_on(ch, True)
                        # the schedule runs from the DMD command, after the LED command,
                        # so a slow LED reply delays this trial and the next one alike
                        t_trial = time.monotonic()
                        ts = time.time()
                        info["pulse_unix"].append(ts)
                        if sq is not None:
                            start, n = seq_ranges[c.stim_key()]
                            dmd.run_sequence(start, n, 1, wait=True, overlap=self.overlap)
                        elif use_frame_memory:
                            dmd.fire_frame(frame_idx[c.roi])
                        else:
                            dmd.expose_live(masks[c.roi], self.t.pulse_ms / 1000.0)
                        if self.t.led_per_trial:
                            led.set_on(ch, False)
                        w.writerow([datetime.now().isoformat(), ts,
                                    "sequence" if sq else "pulse", i + 1, c.roi,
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


    def _run_dmd_timed(self, dmd, rng, i, c, period, info, w, fh, kind, total_trials):
        """Play a condition's trials as one looped DMD sequence. The trial times are the
        sequence start + k * period (the DMD keeps that schedule); they are logged as
        each trial begins."""
        start, n = rng
        dmd.run_sequence(start, n, c.ntrials, wait=False, overlap=self.overlap)
        t0, m0 = time.time(), time.monotonic()      # Expose is the last call made
        for k in range(c.ntrials):
            self._sleep(m0 + k * period - time.monotonic())
            ts = t0 + k * period
            info["pulse_unix"].append(ts)
            w.writerow([datetime.fromtimestamp(ts).isoformat(), ts, kind, i + 1, c.roi,
                        c.wavelength, c.power, k + 1])
            fh.flush()
            total_trials += 1
            self.trial_done.emit(i, k + 1, total_trials)
        self._sleep(m0 + c.ntrials * period - time.monotonic())
        deadline = time.monotonic() + 10
        while dmd.is_exposing():                   # the DMD's own clock may run late
            if self._abort.is_set():
                raise _Aborted
            if time.monotonic() > deadline:
                raise RuntimeError("The DMD sequence did not finish")
            time.sleep(0.005)
        return total_trials

    def _timing_info(self):
        t = self.t
        return {"pulse_ms": t.pulse_ms, "iti_s": t.iti_s,
                "inter_condition_s": t.inter_condition_s, "led_settle_s": t.led_settle_s,
                "led_per_trial": t.led_per_trial and not t.dmd_timed,
                "dmd_timed": t.dmd_timed}

    @staticmethod
    def _condition_info(run_id, i, ch, rois, mask):
        """rois: the condition's ROIs (one, or several stimulated together). mask: their
        combined DMD mask (None for a sequence: it shows several)."""
        ys, xs = mask.nonzero() if mask is not None else ((), ())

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
            "mask_pixels": int(len(xs)) if mask is not None else None,
            "mask_centroid_dmd": ([round(float(xs.mean()), 1), round(float(ys.mean()), 1)]
                                  if len(xs) else None),
            "pulse_unix": [],
        }


class _Aborted(Exception):
    pass
