"""Recording control: one ephys recording per condition, plus a metadata file.

An experiment module's runner calls these hooks (e.g. experiments/dendritic):
    check_ready()                         before a run (GUI thread)
    start_run(run_id, conditions, info)   once, before the first condition
    start_condition(index, cond, info)    -> start recording; the runner then waits pre_s
    end_condition(index, cond, info)      after post_s -> stop recording
    end_run(completed)                    always (also on abort / error)

SshRecording starts the recording script on the ephys PC with a file name built from the
condition and writes <run_id>_recordings.json, which maps each recording file name to its
metadata (condition, timing, pulse times, ...). The file goes to the local log folder
after every condition, and to the ephys PC too if Settings.ephys_remote_meta_dir is set.

What a "condition" is depends on the experiment, so the file names come from a Naming
that the active experiment module supplies (its fields, its template, and the metadata
of a condition). The core only provides the generic fields and the path cleaning.
"""
from __future__ import annotations

import json
import os
import re
import string
import time
from datetime import datetime
from pathlib import Path

from .config import LOG_DIR

BASE_FIELDS = ("run_id", "date", "time", "index", "rep")
META_FORMAT = "dendritic_stim recordings v1"      # unchanged, for analysis scripts


class RecordingControl:
    """Default: no recording control. Every method is a no-op."""

    name = "none"
    pre_s = 0.0            # recording time before the first pulse of a condition
    post_s = 0.0           # ... and after the last one
    overhead_s = 0.0       # extra time per condition (for the run-time estimate)

    def set_logger(self, fn) -> None:
        pass

    def check_ready(self) -> tuple[bool, str]:
        """Called before a run. Return (ok, message); if not ok the user is asked."""
        return True, "No ephys recording control"

    def start_run(self, run_id: str, conditions, info: dict | None = None) -> None:
        pass

    def start_condition(self, index: int, condition, info: dict | None = None) -> None:
        pass

    def end_condition(self, index: int, condition, info: dict | None = None) -> None:
        pass

    def end_run(self, completed: bool) -> None:
        pass


def safe_part(text: str) -> str:
    """One file-name part: anything but letters, digits and . _ , - becomes '-'."""
    return re.sub(r"[^A-Za-z0-9._,-]+", "-", str(text)).strip("-.,") or "x"


def num_str(v: float) -> str:
    """5 -> '5', 2.5 -> '2p5' (no dots inside file names)."""
    v = float(v)
    return str(int(v)) if v.is_integer() else f"{v:g}".replace(".", "p")


class Naming:
    """How an experiment names its recordings. Experiment modules subclass this.

    fields      the {fields} a template may use (BASE_FIELDS plus the module's own)
    template()  the current template; set_template(t) stores a new one
    fields_for(run_id, index, cond, info, now) -> {field: value} for one condition
    describe(cond) -> metadata of a condition for the recordings file
    example()   field values for the template preview on the Hardware tab
    """

    fields: tuple = BASE_FIELDS
    help = ""                     # extra tooltip text for the Hardware tab's file name
    default_template = "{date}_{time}_c{index:03d}"

    def __init__(self):
        self._template = self.default_template

    def template(self) -> str:
        return self._template

    def set_template(self, template: str) -> None:
        self._template = template

    @staticmethod
    def base_fields(run_id, index, rep=1, now=None) -> dict:
        now = now or datetime.now()
        return {"run_id": run_id, "date": f"{now:%Y%m%d}", "time": f"{now:%H%M%S}",
                "index": index, "rep": rep}

    def fields_for(self, run_id, index, cond, info=None, now=None) -> dict:
        return self.base_fields(run_id, index, (info or {}).get("repetition", 1), now)

    def describe(self, cond) -> dict:
        return {}

    def example(self) -> dict:
        return self.base_fields("run_20260101_120000", 3, 1, datetime(2026, 1, 1, 12, 0, 5))


def repetition_suffix(template: str, rep: int, reps: int) -> str:
    """'_N' for the N-th repetition of a condition that occurs more than once in the
    list (unless the template places {rep} itself)."""
    return f"_{rep}" if reps > 1 and "{rep" not in template else ""


def make_filename(template: str, fields: dict) -> str:
    try:
        name = template.format(**fields)
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"Bad recording file name template {template!r}: {exc}. "
                         f"Fields: {', '.join('{' + f + '}' for f in fields)}") \
            from None
    return safe_path(name)


def safe_path(path: str) -> str:
    """Clean a recording path: '/' separates directories (kept), each part is cleaned on
    its own. Empty, '.' and '..' parts are dropped; a leading '/' or '~/' is kept."""
    path = str(path).replace("\\", "/").strip()
    prefix = ""
    if path.startswith("~/"):
        prefix, path = "~/", path[2:]
    elif path.startswith("/"):
        prefix = "/"
    parts = [safe_part(c) for c in path.split("/") if c.strip() not in ("", ".", "..")]
    if not parts:
        raise ValueError(f"Empty recording file name: {path!r}")
    return prefix + "/".join(parts)


def check_template(template: str, naming: Naming | None = None) -> str:
    """Example file name for the template; raises ValueError if it can't be filled."""
    naming = naming or Naming()
    for _, field, _, _ in string.Formatter().parse(template):
        if field is not None and field.split(".")[0].split("[")[0] not in naming.fields:
            raise ValueError(f"Unknown field {{{field}}} in the file name. "
                             f"Fields: {', '.join('{' + f + '}' for f in naming.fields)}")
    return make_filename(template, naming.example())


def _write_json_atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


class SshRecording(RecordingControl):
    """Starts/stops the ephys recording script over SSH, one recording per condition."""

    name = "ssh"

    def __init__(self, settings, manager, context=None, log_dir: Path = LOG_DIR,
                 naming: Naming | None = None):
        self.s, self.mgr = settings, manager
        self.naming = naming or Naming()          # set by the active experiment module
        self.context = context or (lambda: {})   # run-level extras (stage, calibration)
        self.log_dir = Path(log_dir)
        self._log = lambda msg: None
        self.rig = None
        self.doc = None
        self.meta_path: Path | None = None
        self.current = None                       # (Recording, metadata entry)

    @property
    def pre_s(self):
        return self.s.ephys_pre_s if self._rig() is not None else 0.0

    @property
    def post_s(self):
        return self.s.ephys_post_s if self._rig() is not None else 0.0

    @property
    def overhead_s(self):
        # pre + post, plus ~2 s for ssh start / stop when a real rig is used
        if self._rig() is None:
            return 0.0
        sim = self.mgr.worker("ephys").simulated
        return self.s.ephys_pre_s + self.s.ephys_post_s + (0.0 if sim else 2.0)

    def _rig(self):
        return self.mgr.dev("ephys")

    def set_logger(self, fn):
        self._log = fn

    def check_ready(self):
        self.hard_error = False                  # True: the run must not start
        try:
            check_template(self.naming.template(), self.naming)
            if "{filename}" not in self.s.ephys_command:
                raise ValueError("The recording command (Hardware tab) has no {filename}")
        except ValueError as exc:
            if self._rig() is None:
                return False, str(exc) + "\n\n(The ephys rig is not connected anyway.)"
            self.hard_error = True
            return False, str(exc)
        if self._rig() is None:
            return False, ("The ephys rig is not connected (Hardware tab): conditions "
                           "will NOT be recorded")
        if self.mgr.worker("ephys").simulated:
            return True, "Ephys rig simulated: nothing is recorded (metadata is still written)"
        return True, f"Ephys recordings on {self._rig().description}"

    # ---------------------------------------------------------------- run
    def start_run(self, run_id, conditions, info=None):
        self.rig = self._rig()
        self.current = None
        if self.rig is None:
            self.doc = None
            return
        self.meta_path = self.log_dir / f"{run_id}_recordings.json"
        sim = self.mgr.worker("ephys").simulated
        self.doc = {
            "format": META_FORMAT,
            "run_id": run_id,
            "experiment": getattr(self.naming, "experiment", ""),
            "created": datetime.now().isoformat(timespec="seconds"),
            "ephys_host": "simulated" if sim else self.rig.description,
            "recording_command": self.s.ephys_command,
            "filename_template": self.naming.template(),
            "pre_s": self.s.ephys_pre_s,
            "post_s": self.s.ephys_post_s,
            "run": {**(info or {}), **self._context()},
            "recordings": {},
        }
        self._save(remote=False)
        self._log(f"Recording metadata: {self.meta_path}")

    def _context(self):
        try:
            return dict(self.context() or {})
        except Exception as exc:
            return {"context_error": str(exc)}

    def start_condition(self, index, condition, info=None):
        if self.rig is None:
            return
        info = info or {}
        tpl = self.naming.template()
        rep, reps = info.get("repetition", 1), info.get("repetitions", 1)
        name = make_filename(tpl, self.naming.fields_for(self.doc["run_id"], index + 1,
                                                         condition, info))
        name += repetition_suffix(tpl, rep, reps)
        base, k = name, 2
        while name in self.doc["recordings"]:     # the template doesn't tell them apart
            name, k = f"{base}_dup{k}", k + 1
        entry = {
            "condition_index": index + 1,
            **self.naming.describe(condition),
            **{k: v for k, v in info.items() if k != "pulse_unix"},
            "command": self.rig.command_for(name),
            "status": "starting",
        }
        self.doc["recordings"][name] = entry
        self._log(f"Recording {name} on {self.rig.host}…")
        try:
            rec = self.rig.start(name)
        except Exception as exc:
            entry["status"] = "failed_to_start"
            entry["error"] = str(exc)
            self._save()
            raise
        entry.update(status="recording", record_start_unix=rec.started_unix,
                     record_ready_unix=rec.ready_unix)
        self.current = (rec, entry)
        self._save(remote=False)

    def end_condition(self, index, condition, info=None):
        if self.current is None:
            return
        self._stop(info, "complete")

    def _stop(self, info, status):
        rec, entry = self.current
        self.current = None
        name = rec.filename
        try:
            code = self.rig.stop(rec)
        except Exception as exc:
            entry.update(status="stop_failed", error=str(exc))
            self._save()
            raise
        entry.update(status=status, record_stop_unix=rec.stopped_unix, exit_code=code,
                     output_tail=rec.output_tail(10))
        if info:
            entry["pulse_unix"] = list(info.get("pulse_unix", []))
            entry["pulses_done"] = len(entry["pulse_unix"])
        if code not in (0, None, 130, -2) and status == "complete":
            entry["status"] = "complete_nonzero_exit"
            self._log(f"Recording {name}: script exited with code {code}")
        self._log(f"Recording {name} stopped ({entry['status']})")
        self._save()

    def end_run(self, completed):
        if self.current is not None:
            try:
                self._stop(None, "aborted")
            except Exception as exc:
                self._log(f"Could not stop the recording: {exc}")
        if self.doc is not None:
            self.doc["finished"] = datetime.now().isoformat(timespec="seconds")
            self.doc["completed"] = bool(completed)
            try:
                self._save()
            except Exception as exc:
                self._log(f"Could not save recording metadata: {exc}")
        self.rig = None

    # ---------------------------------------------------------------- metadata file
    def _save(self, remote=True):
        if self.doc is None:
            return
        self.doc["updated_unix"] = time.time()
        _write_json_atomic(self.meta_path, self.doc)
        rdir = self.s.ephys_remote_meta_dir.strip()
        if remote and rdir and self.rig is not None:
            try:
                self.rig.write_file(f"{rdir.rstrip('/')}/{self.meta_path.name}",
                                    json.dumps(self.doc, indent=1))
            except Exception as exc:
                self._log(f"Metadata copy to the ephys PC failed: {exc}")
