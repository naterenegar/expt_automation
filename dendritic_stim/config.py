"""Persistent application settings (saved as JSON next to the user's home dir)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

CONFIG_PATH = Path.home() / ".dendritic_stim" / "settings.json"


@dataclass
class Settings:
    # --- per-device simulation / auto-connect at startup ---
    sim: dict = field(default_factory=lambda: {"stage": True, "led": True, "dmd": True,
                                               "cam": True})
    autoconnect: dict = field(default_factory=lambda: {"stage": True, "led": True,
                                                       "dmd": True, "cam": True})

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
    camera_trigger_line: str = "Dev1/port0/line2"
    camera_trigger_pulse_ms: float = 5.0

    # --- experiment timing defaults ---
    pulse_ms: float = 10.0                # DMD exposure per trial
    iti_s: float = 2.0                    # inter-trial interval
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
        for attr in ("sim", "autoconnect"):   # fill in devices missing from old files
            merged = dict(getattr(d, attr))
            merged.update(getattr(s, attr) or {})
            setattr(s, attr, merged)
        return s
