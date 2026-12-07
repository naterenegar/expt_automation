"""Camera metadata in the TIFF image description (tag 270) written by the imaging
software, and the pixel mapping between two images taken with different binning / crop.

The description has sections separated by blank lines, e.g.

    [CAPTURE SETTINGS]          Exposure1 = 0.050000 s, eOffset1 = 100
    [CAPTURE TIME]              Time_From_Start = 00:00:01.234
    [CAPTURE DEVICE]            Camera Name = ..., Binning = 2,
                                Capture Region = (X0=0, Y0=0, Width=2048, Height=2048)

(after img_utils.parse_image_desc). Only what is found is returned; nothing is required.

Pixel frames: an image pixel edge x (0 = left edge of the first pixel) lies at sensor
position X0 + x * binning. Assumption: the Capture Region X0/Y0 are in unbinned sensor
pixels. They only matter when two images have different crops.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

IMAGE_DESC = 270


def parse_description(desc: str) -> dict:
    """Camera properties from an image description; {} if it has none."""
    out: dict = {}
    if not desc:
        return out
    text = desc.replace("\r\n", "\n")
    m = re.search(r"^\s*Binning\s*=\s*(\d+)", text, re.M)
    if m:
        out["binning"] = int(m.group(1))
    m = re.search(r"Capture Region\s*=\s*\(([^)]*)\)", text)
    if m:
        vals = dict(re.findall(r"(\w+)\s*=\s*(-?\d+)", m.group(1)))
        for key, name in (("X0", "x0"), ("Y0", "y0"), ("Width", "width"),
                          ("Height", "height")):
            if key in vals:
                out[name] = int(vals[key])
    m = re.search(r"^\s*Camera Name\s*=\s*(.+?)\s*$", text, re.M)
    if m:
        out["camera"] = m.group(1)
    m = re.search(r"^\s*Exposure1\s*=\s*([\d.]+)", text, re.M)
    if m:
        out["exposure_s"] = float(m.group(1))
    m = re.search(r"^\s*eOffset1\s*=\s*([-\d.]+)", text, re.M)
    if m:
        out["offset"] = int(float(m.group(1)))
    m = re.search(r"^\s*Time_From_Start\s*=\s*([\d:.]+)", text, re.M)
    if m:
        try:
            t = datetime.strptime(m.group(1), "%H:%M:%S.%f")
            out["t_from_start_s"] = t.hour * 3600 + t.minute * 60 + t.second + \
                t.microsecond / 1e6
        except ValueError:
            pass
    return out


def read_description(path) -> str:
    """Image description of the first page of a TIFF ('' if none / not a TIFF)."""
    p = str(path)
    if not p.lower().endswith((".tif", ".tiff")):
        return ""
    try:
        import tifffile
        with tifffile.TiffFile(p) as tf:
            tag = tf.pages[0].tags.get(IMAGE_DESC)
            return str(tag.value) if tag is not None else ""
    except ImportError:
        pass
    except Exception:
        return ""
    try:
        from PIL import Image
        with Image.open(p) as im:
            v = im.tag_v2.get(IMAGE_DESC, "")
            return v if isinstance(v, str) else ""
    except Exception:
        return ""


def read_camera_frame(path) -> dict:
    """Camera properties of an image file, or of the first image in a folder."""
    p = Path(path)
    if p.is_dir():
        from .calibration import sequence_files
        files = sequence_files(p)
        if not files:
            return {}
        p = files[0]
    return parse_description(read_description(p))


def frame_map(src: dict | None, dst: dict | None) -> tuple[float, float, float]:
    """(k, ox, oy): pixel coordinates in the `src` image -> `dst` image,
    dst = src * k + (ox, oy). Unknown binning on either side -> assumed equal;
    the crop offset is used only when both images have it."""
    src, dst = src or {}, dst or {}
    bs, bd = src.get("binning"), dst.get("binning")
    if not bs or not bd:
        bs = bd = 1
    ox = oy = 0.0
    if all(k in src and k in dst for k in ("x0", "y0")):
        ox, oy = (src["x0"] - dst["x0"]) / bd, (src["y0"] - dst["y0"]) / bd
    return bs / bd, ox, oy


def describe(frame: dict | None) -> str:
    if not frame or not frame.get("binning"):
        return "binning unknown"
    s = f"binning {frame['binning']}×{frame['binning']}"
    if "x0" in frame and (frame["x0"] or frame.get("y0")):
        s += f", crop at {frame['x0']}, {frame['y0']}"
    return s
