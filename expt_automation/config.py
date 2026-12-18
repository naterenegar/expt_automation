"""Persistent settings of the core program (saved as JSON in the user's home dir).

Only device, layout and other lab-wide settings live here. Each experiment module keeps
its own settings (a dataclass of its own) under Settings.modules[<module name>]; see
experiments/base.py. Keys from older settings files that no field knows are kept in
Settings.legacy, so a module can pick up its old values once.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

APP_DIR = Path.home() / ".expt_automation"
CONFIG_PATH = APP_DIR / "settings.json"
LOG_DIR = APP_DIR / "logs"
# before the split into core + experiment modules the program was "dendritic_stim"
OLD_CONFIG_PATH = Path.home() / ".dendritic_stim" / "settings.json"


@dataclass
class Settings:
    # --- experiment modules ---
    experiment: str = "dendritic"         # the module shown (Experiment menu)
    modules: dict = field(default_factory=dict)   # {module name: its settings dict}
    legacy: dict = field(default_factory=dict)    # unknown keys of an older settings file

    # --- per-device simulation / auto-connect at startup ---
    sim: dict = field(default_factory=lambda: {"stage": True, "led": True, "dmd": True,
                                               "ephys": True})
    autoconnect: dict = field(default_factory=lambda: {"stage": True, "led": True,
                                                       "dmd": True, "ephys": True})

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


    # --- ephys rig (MaxWell PC), controlled over SSH ---
    ephys_host: str = ""                  # host or alias from ~/.ssh/config
    ephys_ssh: str = "ssh"                # ssh client (OpenSSH; on Windows: ssh.exe)
    # recording command run on the ephys PC; {filename} is replaced (shell-quoted)
    ephys_command: str = "python3 ~/record.py {filename}"
    # (the recording file name template belongs to the experiment module: its fields
    # depend on the experiment)
    ephys_ready_pattern: str = ""         # regex in the script's output meaning "recording"
    ephys_ready_timeout_s: float = 30.0
    ephys_pre_s: float = 2.0              # recording before the first pulse
    ephys_post_s: float = 2.0             # recording after the last pulse
    ephys_stop_signal: str = "INT"        # sent to the script's process group (Ctrl+C)
    ephys_stop_timeout_s: float = 30.0    # wait for the script to finish its file
    ephys_remote_meta_dir: str = ""       # also copy the metadata JSON here (ephys PC)

    # --- z-stack defaults ---
    zstack_bottom_um: float = -20.0
    zstack_top_um: float = 20.0
    zstack_step_um: float = 1.0
    zstack_dwell_s: float = 0.2           # wait at each plane before the light
    zstack_exposure_ms: float = 50.0      # white DMD mask per plane (triggers the camera)

    def save(self, path: Path | None = None) -> None:
        path = path or CONFIG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        if path is None:
            path = CONFIG_PATH
            if not path.exists() and OLD_CONFIG_PATH.exists():
                path = OLD_CONFIG_PATH          # first start after the rename: take it over
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return cls()
        known = {f.name for f in fields(cls)}
        s = cls(**{k: v for k, v in raw.items() if k in known})
        s.legacy = {**(raw.get("legacy") or {}),
                    **{k: v for k, v in raw.items() if k not in known}}
        d = cls()
        if raw.get("stage_um_per_unit_z") == 1.0:
            # old default (1 µm / step) was wrong for the focus drive (50 steps / µm)
            s.stage_um_per_unit_z = d.stage_um_per_unit_z
        for attr in ("sim", "autoconnect"):   # fill in devices missing from old files
            merged = dict(getattr(d, attr))
            merged.update({k: v for k, v in (getattr(s, attr) or {}).items()
                           if k in merged})       # devices that no longer exist: dropped
            setattr(s, attr, merged)
        return s
