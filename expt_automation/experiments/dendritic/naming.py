"""Recording file names of the dendritic experiment: {roi}, {nm}, {power}, {pulse}, ..."""
from __future__ import annotations

import re
from datetime import datetime

from expt_automation.recording import BASE_FIELDS, Naming, num_str, safe_part

FIELDS = BASE_FIELDS + ("roi", "nm", "power", "trials", "pulse", "pulse_ms", "channel", "seq")

_LETTER_NUM = re.compile(r"^[A-Za-z]+(\d+(?:-\d+)?)$")


def roi_field(roi) -> str:
    """{roi} in file names: letter prefixes of numbered ROIs are dropped and commas of an
    ROI set are written as 'n' ("D3-5,D7-9" -> "3-5n7-9", "D12" -> "12")."""
    parts = [_LETTER_NUM.sub(r"\1", t.strip()) for t in str(roi).split(",")]
    return safe_part("n".join(parts))


def seq_field(cond) -> str:
    """'_seq-NAME_dt-10ms' for a sequence condition, '' otherwise (so a template can put
    {seq} right after another field)."""
    name = getattr(cond, "seq", "")
    if not name:
        return ""
    from .sequence import sweep_label
    sw = sweep_label(getattr(cond, "sweep", {}) or {})
    return f"_seq-{safe_part(name)}" + (f"_{sw}" if sw else "")


def filename_fields(run_id, index, cond, channel="", now=None, pulse_ms=0.0,
                    rep=1) -> dict:
    return {**Naming.base_fields(run_id, index, rep, now),
            "roi": roi_field(cond.roi), "nm": cond.wavelength,
            "power": num_str(cond.power), "trials": cond.ntrials,
            "pulse": f"{num_str(pulse_ms)}ms", "pulse_ms": num_str(pulse_ms),
            "channel": channel, "seq": seq_field(cond)}


class DendriticNaming(Naming):
    experiment = "dendritic"
    fields = FIELDS
    help = ("{roi} is the condition's ROI set, written without D and with n for commas: "
            "D3-5,D7-9 -> 3-5n7-9")

    def __init__(self, settings):
        self.s = settings                 # the module's ScopedSettings

    @property
    def default_template(self):
        from .settings import DEFAULT_FILENAME
        return DEFAULT_FILENAME

    def template(self):
        return self.s.ephys_filename

    def set_template(self, template):
        self.s.ephys_filename = template
        self.s.save()

    def fields_for(self, run_id, index, cond, info=None, now=None):
        info = info or {}
        # sequence conditions: {pulse} is the sequence length
        pulse_ms = (info["sequence"]["duration_ms"] if info.get("sequence")
                    else info.get("timing", {}).get("pulse_ms", 0))
        return filename_fields(run_id, index, cond, info.get("led_channel", ""), now,
                               pulse_ms, info.get("repetition", 1))

    def describe(self, cond):
        return {"roi": cond.roi, "wavelength_nm": cond.wavelength,
                "power_percent": cond.power, "ntrials": cond.ntrials}

    def example(self):
        class _C:
            roi, wavelength, power, ntrials = "3-5,7-9", 470, 2.5, 20
        return filename_fields("run_20260101_120000", 3, _C, "D",
                               datetime(2026, 1, 1, 12, 0, 5), 10)
