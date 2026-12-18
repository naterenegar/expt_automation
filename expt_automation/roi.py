"""ROI loading (Andor iQ .rgn) and DMD bitmask generation.

Andor iQ .rgn files are INI-like text. Regions live in the [Region List 4.0] section:

    Region1 Label=19
    Region1 Class Name=_FRAPPA
    Region1 Overlay Type=5
    Region1 Number Of Points=6
    Region1 Region Points=350,324;389,319;443,329;447,312;384,300;342,307;

Coordinates are pixels of iQ's "live capture" screen region at the time the ROIs were
drawn. The size of that region is not saved, so they are neither camera pixels nor DMD
mirrors. Each loaded file therefore gets an Alignment (scale + offset, set by the user
on a camera image) that maps file coordinates to camera pixels; the camera -> DMD
calibration (calibration.py) then maps camera pixels to mirrors.
Overlay Type 5 is a user-drawn polygon. The other types are predefined shapes given by
2 points (bounding-box corners). Their mapping is not documented, so it is centralised in
SHAPE_TYPES below; unknown 2-point types fall back to a rectangle. Only regions whose
class is _FRAPPA are loaded by default.

Also accepted: .json  {"name": [[x, y], ...], ...}
               .csv   name,x,y   (one vertex per row)
"""
from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Alignment:
    """File coordinates -> camera pixels: cam = file * (sx, sy) + (tx, ty)."""
    sx: float = 1.0
    sy: float = 1.0
    tx: float = 0.0
    ty: float = 0.0

    def __post_init__(self):
        self.sx, self.sy, self.tx, self.ty = map(float, (self.sx, self.sy, self.tx, self.ty))

    def apply(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts, float) * [self.sx, self.sy] + [self.tx, self.ty]

    def scaled_about(self, px: float, py: float, kx: float, ky: float) -> "Alignment":
        """Scale the result by kx, ky about camera point (px, py)."""
        return Alignment(self.sx * kx, self.sy * ky, px + (self.tx - px) * kx,
                         py + (self.ty - py) * ky)

    def moved(self, dx: float, dy: float) -> "Alignment":
        return Alignment(self.sx, self.sy, self.tx + dx, self.ty + dy)

    @property
    def is_identity(self) -> bool:
        return (self.sx, self.sy, self.tx, self.ty) == (1.0, 1.0, 0.0, 0.0)


@dataclass
class ROI:
    name: str
    vertices: np.ndarray            # (N, 2) polygon in camera pixels (after alignment)
    source: str = ""
    meta: dict = field(default_factory=dict)
    raw: np.ndarray | None = None   # coordinates as stored in the file

    def __post_init__(self):
        if self.raw is None:
            self.raw = np.asarray(self.vertices, float).copy()

    def set_alignment(self, a: Alignment) -> None:
        self.vertices = a.apply(self.raw)

    @property
    def centroid(self) -> tuple[float, float]:
        v = self.vertices
        return float(v[:, 0].mean()), float(v[:, 1].mean())


def _ellipse(x0, y0, x1, y1, n=64) -> np.ndarray:
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) / 2, abs(y1 - y0) / 2
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + rx * np.cos(t), cy + ry * np.sin(t)])


def _rect(x0, y0, x1, y1) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


# Overlay Type -> shape. 5 = polygon is confirmed; 4 is a guess (ellipse from bbox).
SHAPE_TYPES = {5: "polygon", 4: "ellipse"}
DEFAULT_CLASS = "_FRAPPA"


def _ini_sections(text: str) -> dict[str, dict[str, str]]:
    sections, cur = {}, None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            cur = sections.setdefault(line[1:-1], {})
        elif "=" in line and cur is not None:
            k, v = line.split("=", 1)
            cur[k.strip()] = v.strip()
    return sections


def _parse_points(s: str) -> np.ndarray:
    pts = [tuple(float(c) for c in p.split(",")) for p in s.split(";") if p.strip()]
    return np.array(pts, dtype=float).reshape(-1, 2)


def parse_rgn(text: str, stem: str = "ROI", class_name: str | None = DEFAULT_CLASS) -> list[ROI]:
    sections = _ini_sections(text)
    reg = next((v for k, v in sections.items() if k.startswith("Region List")), None)
    if reg is None:
        raise ValueError("No [Region List] section found")
    n = int(reg.get("Number Of Regions", 0))
    rois = []
    for i in range(1, n + 1):
        key = f"Region{i}"
        cls = reg.get(f"{key} Class Name", "")
        if class_name and cls != class_name:
            continue
        pts_s = reg.get(f"{key} Region Points", "")
        if not pts_s:
            continue
        pts = _parse_points(pts_s)
        otype = int(reg.get(f"{key} Overlay Type", 5))
        declared = int(reg.get(f"{key} Number Of Points", len(pts)))
        if declared != len(pts):
            raise ValueError(f"{key}: declares {declared} points but has {len(pts)}")
        shape = SHAPE_TYPES.get(otype, "polygon" if len(pts) > 2 else "rectangle")
        if len(pts) == 2:
            (x0, y0), (x1, y1) = pts
            if shape == "polygon":
                shape = "rectangle"
            pts = _ellipse(x0, y0, x1, y1) if shape == "ellipse" else _rect(x0, y0, x1, y1)
        elif len(pts) < 2:
            continue
        label = reg.get(f"{key} Label", str(i))
        rois.append(ROI(label, pts, source=stem,
                        meta={"overlay_type": otype, "shape": shape, "class": cls, "index": i,
                              "n_points": declared}))

    def sort_key(r):
        return (0, int(r.name), "") if r.name.isdigit() else (1, 0, r.name)
    return sorted(rois, key=sort_key)


def load_rois(path: str | Path, class_name: str | None = DEFAULT_CLASS) -> list[ROI]:
    path = Path(path)
    stem = path.stem
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict) and data.get("format") == CAMERA_JSON:
            return [ROI(str(r["name"]), np.asarray(r["points"], dtype=float), source=stem,
                        meta={"shape": r.get("shape", "polygon"), "z": r.get("z"),
                              "space": "camera", "n_points": len(r["points"])})
                    for r in data.get("rois", [])]
        return [ROI(str(k), np.asarray(v, dtype=float)) for k, v in data.items()]
    if suffix == ".csv":
        polys: dict[str, list] = {}
        with path.open(newline="") as f:
            for row in csv.reader(f):
                if len(row) < 3:
                    continue
                try:
                    polys.setdefault(row[0], []).append((float(row[1]), float(row[2])))
                except ValueError:
                    continue  # header
        return [ROI(k, np.asarray(v)) for k, v in polys.items()]
    return parse_rgn(path.read_text(errors="replace"), stem, class_name)


CAMERA_JSON = "dendritic_stim camera ROIs v1"


def save_camera_rois(rois: list[ROI], path: str | Path, image: str = "",
                     frame: dict | None = None) -> None:
    """Save ROIs drawn on a camera image (camera pixels, no alignment needed).
    `frame`: binning / crop of the calibration image whose pixels these are."""
    Path(path).write_text(json.dumps({
        "format": CAMERA_JSON,
        "image": image,
        "frame": frame or {},
        "rois": [{"name": r.name, "shape": r.meta.get("shape", "polygon"),
                  "z": r.meta.get("z"),
                  "points": np.asarray(r.vertices).round(3).tolist()} for r in rois],
    }, indent=1))


def ellipse_poly(x0, y0, x1, y1, n: int = 64) -> np.ndarray:
    return _ellipse(x0, y0, x1, y1, n)


def rect_poly(x0, y0, x1, y1) -> np.ndarray:
    return _rect(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def simplify_path(pts: np.ndarray, min_step: float = 0.75) -> np.ndarray:
    """Drop freehand points closer than min_step to the previous kept point."""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return pts
    keep = [pts[0]]
    for p in pts[1:]:
        if np.hypot(*(p - keep[-1])) >= min_step:
            keep.append(p)
    return np.array(keep)


def to_dmd(pts: np.ndarray, transform=None) -> np.ndarray:
    """Camera (rgn) coordinates -> DMD mirror coordinates with a 3x3 calibration
    matrix (see calibration.py); None = use the coordinates as they are."""
    if transform is None:
        return np.asarray(pts, float)
    from .calibration import apply
    return apply(transform, pts)


def rasterize(poly: np.ndarray, width: int, height: int) -> np.ndarray:
    """Even-odd scanline fill at pixel centres. Returns uint8 (H, W) of 0/1."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(poly) < 3:
        return mask
    x, y = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    ymin = max(0, int(math.floor(y.min())))
    ymax = min(height - 1, int(math.ceil(y.max())))
    for row in range(ymin, ymax + 1):
        yc = row + 0.5
        cross = ((y <= yc) & (y2 > yc)) | ((y2 <= yc) & (y > yc))
        if not cross.any():
            continue
        xs = x[cross] + (yc - y[cross]) * (x2[cross] - x[cross]) / (y2[cross] - y[cross])
        xs.sort()
        for a, b in zip(xs[0::2], xs[1::2]):
            c0 = max(0, int(math.ceil(a - 0.5)))
            c1 = min(width - 1, int(math.floor(b - 0.5)))
            if c1 >= c0:
                mask[row, c0:c1 + 1] = 1
    return mask


def roi_mask(roi: ROI, width: int, height: int, transform=None) -> np.ndarray:
    """Rasterise an ROI onto the DMD grid, mapping its camera coordinates through the
    camera -> DMD calibration `transform` (3x3) when given."""
    return rasterize(to_dmd(roi.vertices, transform), width, height)


# ---------------------------------------------------------------- ROI sets
# A condition can stimulate several ROIs at once (their masks OR'ed). It names them with
# a set spec: "3-5,7-9" = ROIs 3, 4, 5, 7, 8, 9. Tokens are separated by commas; a token
# is an ROI name, or a range a-b of numbered names (also with a prefix: D1-D4 or D1-4).
# Bare numbers also find prefixed names: with ROIs D1..D9, "3-5,7" = D3, D4, D5, D7
# (an exact name always wins; a number that fits several prefixes is an error).
_NUM_NAME = re.compile(r"^(\D*?)(\d+)$")
_RANGE = re.compile(r"^(\D*?)(\d+)\s*-\s*(\D*?)(\d+)$")


def parse_roi_set(spec: str, names) -> list[str]:
    """ROI names in a set spec, in order, without repeats. Raises ValueError for unknown
    ROIs or bad ranges. `names`: the ROI names that exist."""
    names = list(names)
    known = set(names)
    prefixes = []                       # prefixes of numbered names ("D" for D1, D2, ...)
    for n in names:
        m = _NUM_NAME.match(n)
        if m and m.group(1) and m.group(1) not in prefixes:
            prefixes.append(m.group(1))
    out: list[str] = []
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok in known:
            members = [tok]
        else:
            members = _range_members(tok, known, prefixes)
        out.extend(n for n in members if n not in out)
    if not out:
        raise ValueError("No ROIs given")
    return out


def _range_members(tok, known, prefixes) -> list[str]:
    """Names in a number / range token ("4", "3-5", "D3-5", "D3-D5")."""
    m = _RANGE.match(tok)
    if m:
        if m.group(3) and m.group(3) != m.group(1):
            raise ValueError(f"Unknown ROI '{tok}'")
        pre, a, b, width = m.group(1), int(m.group(2)), int(m.group(4)), len(m.group(2))
    else:
        m = _NUM_NAME.match(tok)
        if not m:
            raise ValueError(f"Unknown ROI '{tok}'")
        pre, a, width = m.group(1), int(m.group(2)), len(m.group(2))
        b = a
    if b < a:
        raise ValueError(f"Range '{tok}' runs backwards")
    if b - a > 100_000:
        raise ValueError(f"Range '{tok}' is too long")

    def lookup(p):
        members, missing = [], []
        for i in range(a, b + 1):
            cands = [f"{p}{i}", f"{p}{i:0{width}d}"]
            hit = next((c for c in cands if c in known), None)
            (members if hit else missing).append(hit or cands[0])
        return members, missing

    members, missing = lookup(pre)
    if missing and not pre:
        # bare numbers: try the prefixes of the numbered ROIs (D3 for "3")
        fits = [(p, mem) for p in prefixes for mem, miss in [lookup(p)] if not miss]
        if len(fits) == 1:
            return fits[0][1]
        if len(fits) > 1:
            raise ValueError(f"'{tok}' is ambiguous: " + " or ".join(
                f"{p}{tok}" for p, _ in fits) + " (write the prefix)")
    if missing:
        if a == b:
            raise ValueError(f"Unknown ROI '{tok}'")
        raise ValueError(f"Range '{tok}': no ROI " + ", ".join(missing[:10])
                         + ("…" if len(missing) > 10 else ""))
    return members


def format_roi_set(members) -> str:
    """Short canonical spec: numbered names sorted and runs collapsed ("3-5,7-9");
    other names kept as given. A single ROI is just its name."""
    members = list(dict.fromkeys(members))
    if len(members) == 1:
        return members[0]
    groups: dict[str, list[tuple[int, str]]] = {}
    order: list = []
    for n in members:
        m = _NUM_NAME.match(n)
        key = ("num", m.group(1)) if m and not m.group(2).startswith("0") else ("name", n)
        if key not in groups:
            groups[key] = []
            order.append(key)
        if key[0] == "num":
            groups[key].append((int(m.group(2)), n))
    parts = []
    for key in order:
        if key[0] == "name":
            parts.append(key[1])
            continue
        pre, nums = key[1], sorted(i for i, _ in groups[key])
        start = prev = nums[0]
        for i in nums[1:] + [None]:
            if i is not None and i == prev + 1:
                prev = i
                continue
            parts.append(f"{pre}{start}" if start == prev else f"{pre}{start}-{prev}")
            if i is not None:
                start = prev = i
    return ",".join(parts)


def set_mask(rois: list, width: int, height: int, transform=None) -> np.ndarray:
    """OR of the ROIs' DMD masks."""
    m = np.zeros((height, width), np.uint8)
    for r in rois:
        np.maximum(m, roi_mask(r, width, height, transform), out=m)
    return m
