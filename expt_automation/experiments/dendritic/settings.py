"""Settings of the dendritic-integration experiment (stored under Settings.modules)."""
from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_FILENAME = "{date}_{time}_c{index:03d}_roi-{roi}_{nm}nm_{power}pct_{pulse}{seq}_{trials}x"
_OLD_FILENAMES = ("{date}_{time}_c{index:03d}_roi-{roi}_{nm}nm_{power}pct_{trials}x",
                  "{date}_{time}_c{index:03d}_roi-{roi}_{nm}nm_{power}pct_{pulse}_{trials}x")


@dataclass
class DendriticSettings:
    # --- condition generation (Experiment tab) ---
    gen_powers: dict = field(default_factory=lambda: {"470": "1, 3, 5, 10, 20, 40"})
    gen_singles: bool = False             # also one condition per checked ROI on its own
    gen_roi_groups: str = ""              # "3-5,7-9; 12" (empty: each checked ROI alone)

    # --- trial timing ---
    pulse_ms: float = 10.0                # DMD exposure per trial
    iti_s: float = 2.0                    # inter-trial interval
    inter_condition_s: float = 5.0        # pause between conditions
    led_settle_s: float = 0.2             # wait after changing LED state

    # --- ROI sequences (Sequences tab): {name: Sequence.to_dict()} ---
    sequences: dict = field(default_factory=dict)
    seq_overlap: bool = True              # DMD OverlapMode: no mirrors-off time between frames
    seq_min_dt_ms: float = 0.1            # shortest stretch between edges (≥ DMD minimum)
    seq_pulse_ms: float = 10.0            # width of new pulses

    # --- ephys recording file name per condition (Hardware tab shows it) ---
    ephys_filename: str = DEFAULT_FILENAME

    def migrate(self, raw: dict) -> None:
        if raw.get("ephys_filename") in _OLD_FILENAMES:
            self.ephys_filename = DEFAULT_FILENAME      # an old default: upgrade it
