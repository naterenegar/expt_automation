"""Persistent application settings (saved as JSON next to the user's home dir)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

CONFIG_PATH = Path.home() / ".dendritic_stim" / "settings.json"


_OLD_EPHYS_FILENAMES = ("{date}_{time}_c{index:03d}_roi-{roi}_{nm}nm_{power}pct_{trials}x",
                        "{date}_{time}_c{index:03d}_roi-{roi}_{nm}nm_{power}pct_{pulse}_{trials}x")


@dataclass
class Settings:
    # --- per-device simulation / auto-connect at startup ---
    sim: dict = field(default_factory=lambda: {"stage": True, "led": True, "dmd": True,
                                               "cam": True, "ephys": True})
    autoconnect: dict = field(default_factory=lambda: {"stage": True, "led": True,
                                                       "dmd": True, "cam": True,
                                                       "ephys": True})

    # --- Prior OptiScan III stage ---
    stage_port: str = "COM3"
    stage_baud: int = 9600
    stage_um_per_unit_xy: float = 1.0     # controller default: 1 unit = 1 um
    stage_um_per_unit_z: float = 0.02     # focus drive: 50 microsteps / µm (calibrate on Stage tab)
    stage_origin_x: float = 0.0           # software origin in controller units
    stage_origin_y: float = 0.0
    stage_origin_z: float = 0.0
    stage_angle_deg: float = 0.0          # rotation of user (chip) frame vs stage frame

    # --- CoolLED pE-800 ---
    led_port: str = "COM4"
    led_baud: int = 9600
    # last wavelengths reported by the LED (internal channel -> nm), so experiments can
    # be planned while the LED is off
    led_wavelengths: dict = field(default_factory=dict)
    gen_powers: dict = field(default_factory=lambda: {"470": "1, 3, 5, 10, 20, 40"})
    # ROI sequences (Sequences tab): {name: Sequence.to_dict()}
    sequences: dict = field(default_factory=dict)
    seq_overlap: bool = True              # DMD OverlapMode: no mirrors-off time between frames
    seq_min_dt_ms: float = 0.1            # shortest stretch between edges (≥ DMD minimum)
    seq_pulse_ms: float = 10.0            # width of new pulses
    gen_singles: bool = False             # also one condition per checked ROI on its own
    gen_roi_groups: str = ""              # "3-5,7-9; 12" (empty: each checked ROI alone)

    # --- Andor Mosaic 3 DMD ---
    # camera -> DMD calibration (Calibration tab): {"matrix": 3x3, "model", "rms", ...}
    dmd_calibration: dict = field(default_factory=dict)
    # window layout, restored at startup (hex of Qt's saveGeometry / splitter saveState)
    window_geometry: str = ""
    window_splitter: str = ""
    atcore_dll: str = "atcore.dll"         # full path if not on PATH
    dmd_index: int = -1                   # -1 = auto: first SDK3 device that is a Mosaic
    # ROI file -> camera alignment, per ROI file path (ROIs & DMD tab):
    # {path: {"sx", "sy", "tx", "ty", "aligned": bool, "image": path of the image used}}
    roi_alignments: dict = field(default_factory=dict)

    # --- NI DAQ: camera trigger for z-stacks ---
    camera_trigger_line: str = "Dev1/port0/line0"    # BNC-2090A USER1 (see below)
    # The BNC-2090A USER1 / USER2 BNCs are not tied to any DAQ signal: each goes to the
    # USER1 / USER2 spring terminal, which is wired by hand to a signal terminal (P0.x).
    # This is that wiring, used to label the DO lines on the Hardware tab.
    bnc_user_wiring: dict = field(default_factory=lambda: {
        "USER1": "Dev1/port0/line0", "USER2": "Dev1/port0/line1"})
    camera_trigger_pulse_ms: float = 5.0

    # --- ephys rig (MaxWell PC), controlled over SSH ---
    ephys_host: str = ""                  # host or alias from ~/.ssh/config
    ephys_ssh: str = "ssh"                # ssh client (OpenSSH; on Windows: ssh.exe)
    # recording command run on the ephys PC; {filename} is replaced (shell-quoted)
    ephys_command: str = "python3 ~/record.py {filename}"
    # recording file name per condition; fields: run_id date time index roi nm power
    # trials pulse_ms channel
    ephys_filename: str = "{date}_{time}_c{index:03d}_roi-{roi}_{nm}nm_{power}pct_{pulse}{seq}_{trials}x"
    ephys_ready_pattern: str = ""         # regex in the script's output meaning "recording"
    ephys_ready_timeout_s: float = 30.0
    ephys_pre_s: float = 2.0              # recording before the first pulse
    ephys_post_s: float = 2.0             # recording after the last pulse
    ephys_stop_signal: str = "INT"        # sent to the script's process group (Ctrl+C)
    ephys_stop_timeout_s: float = 30.0    # wait for the script to finish its file
    ephys_remote_meta_dir: str = ""       # also copy the metadata JSON here (ephys PC)

    # --- experiment timing defaults ---
    pulse_ms: float = 10.0                # DMD exposure per trial
    iti_s: float = 2.0                    # inter-trial interval
    dmd_timed: bool = True                # one DMD sequence per condition times the trials
    inter_condition_s: float = 5.0        # pause between conditions
    led_settle_s: float = 0.2             # wait after changing LED state

    # --- z-stack defaults ---
    zstack_bottom_um: float = -20.0
    zstack_top_um: float = 20.0
    zstack_step_um: float = 1.0
    zstack_dwell_s: float = 0.2

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "Settings":
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return cls()
        known = {f.name for f in fields(cls)}
        s = cls(**{k: v for k, v in raw.items() if k in known})
        d = cls()
        if raw.get("stage_um_per_unit_z") == 1.0:
            # old default (1 µm / step) was wrong for the focus drive (50 steps / µm)
            s.stage_um_per_unit_z = d.stage_um_per_unit_z
        if raw.get("ephys_filename") in _OLD_EPHYS_FILENAMES:
            s.ephys_filename = d.ephys_filename     # an old default: upgrade it
        for attr in ("sim", "autoconnect"):   # fill in devices missing from old files
            merged = dict(getattr(d, attr))
            merged.update(getattr(s, attr) or {})
            setattr(s, attr, merged)
        return s
