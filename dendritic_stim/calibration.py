"""Camera -> DMD calibration.

ROIs are drawn on camera images (Andor iQ .rgn, camera pixel coordinates). The DMD needs
mirror coordinates. We project a grid of square spots at known mirror positions, image
them with the camera, locate each spot's centroid in the image, and fit a transform
camera (x, y) -> DMD (x, y):

    affine      6 parameters, >= 3 spots  (shift, rotation, scale, shear, mirror flip)
    projective  8 parameters, >= 4 spots  (also corrects keystone / tilt)

Coordinates are continuous pixel coordinates: pixel (row i, column j) covers
[j, j+1) x [i, i+1), so its centre is (j + 0.5, i + 0.5). The DMD rasteriser
(roi.rasterize) and Qt's image coordinates use the same convention.

Spot numbering is row-major in DMD space: spot 1 is the top-left of the grid, spot 2
is to its right, spot n+1 is below spot 1. Spot 1 is drawn largest and spot 2 medium,
so the orientation (including a mirror flip) can be read off the camera image.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SPOT_SCALE = {0: 2.0, 1: 1.5}       # spot 1 large, spot 2 medium, the rest 1x
MODELS = {"affine": 3, "projective": 4}   # minimum number of spots


# ---------------------------------------------------------------- pattern
def spot_grid(width: int, height: int, n: int = 3, margin: float = 0.2) -> np.ndarray:
    """Nominal spot centres (row-major, spot 1 top-left) spanning the central part of
    the DMD; `margin` is the fraction left free on each side."""
    xs = np.linspace(margin * width, (1 - margin) * width, n)
    ys = np.linspace(margin * height, (1 - margin) * height, n)
    return np.array([(x, y) for y in ys for x in xs], dtype=float)


def pattern(width: int, height: int, n: int = 3, margin: float = 0.2,
            half: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Calibration mask and the exact centres of its spots (DMD coordinates).
    Each spot is a filled square of 2*k+1 mirrors, k = half * SPOT_SCALE."""
    mask = np.zeros((height, width), np.uint8)
    centres = []
    for i, (x, y) in enumerate(spot_grid(width, height, n, margin)):
        k = max(1, int(round(half * SPOT_SCALE.get(i, 1.0))))
        x0, y0 = int(math.floor(x)) - k, int(math.floor(y)) - k
        x1, y1 = x0 + 2 * k + 1, y0 + 2 * k + 1
        mask[max(0, y0):max(0, min(height, y1)), max(0, x0):max(0, min(width, x1))] = 1
        centres.append(((x0 + x1) / 2.0, (y0 + y1) / 2.0))
    return mask, np.array(centres)


def neighbour_below(n: int) -> int:
    """0-based index of the spot below spot 1 (the third spot the user clicks)."""
    return n


# ---------------------------------------------------------------- transforms
def apply(M, pts) -> np.ndarray:
    """Apply a 3x3 transform to (N, 2) points."""
    M = np.asarray(M, float)
    pts = np.asarray(pts, float).reshape(-1, 2)
    h = np.c_[pts, np.ones(len(pts))] @ M.T
    return h[:, :2] / h[:, 2:3]


def _normaliser(pts):
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = math.sqrt(2) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def fit(src, dst, model: str = "affine") -> np.ndarray:
    """Least-squares transform mapping src -> dst ((N, 2) arrays). Returns 3x3."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    need = MODELS[model]
    if len(src) < need:
        raise ValueError(f"{model} needs at least {need} spots (have {len(src)})")
    Ts, Td = _normaliser(src), _normaliser(dst)
    s, d = apply(Ts, src), apply(Td, dst)
    if model == "affine":
        A = np.c_[s, np.ones(len(s))]
        if np.linalg.matrix_rank(A) < 3:
            raise ValueError("The spots are collinear: use spots that span both directions")
        sol, *_ = np.linalg.lstsq(A, d, rcond=None)
        Mn = np.eye(3)
        Mn[:2, :] = sol.T
    else:
        rows = []
        for (x, y), (u, v) in zip(s, d):
            rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
            rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        _, sv, vt = np.linalg.svd(np.asarray(rows))
        if len(sv) >= 8 and sv[7] < 1e-9 * sv[0]:
            raise ValueError("Degenerate spot layout for a projective fit")
        Mn = vt[-1].reshape(3, 3)
    M = np.linalg.inv(Td) @ Mn @ Ts
    return M / M[2, 2]


def describe(M) -> dict:
    """Readable summary of the linear part (camera px -> DMD px)."""
    M = np.asarray(M, float)
    A = M[:2, :2] / M[2, 2]
    sx, sy = np.hypot(A[0, 0], A[1, 0]), np.hypot(A[0, 1], A[1, 1])
    det = np.linalg.det(A)
    rot = math.degrees(math.atan2(A[1, 0], A[0, 0]))
    return {"scale_x": sx, "scale_y": sy, "rotation_deg": rot, "mirrored": bool(det < 0),
            "perspective": bool(abs(M[2, 0]) + abs(M[2, 1]) > 1e-12)}


# ---------------------------------------------------------------- spot finding
def refine_spot(img: np.ndarray, x: float, y: float, r: float = 15,
                min_snr: float = 6.0):
    """Centre of the bright spot nearest (x, y).

    The brightest pixel within `r` of the click seeds the spot; the spot is the region
    connected to it that is brighter than half-way between background and peak, so a
    neighbouring spot is never merged in. Background and noise come from a ring around
    the click. Returns (x, y, snr), or None if there is no clear spot there."""
    img = np.asarray(img, dtype=float)
    H, W = img.shape
    if not (0 <= x < W and 0 <= y < H):
        return None
    r = max(2.0, float(r))
    # background ring (median and MAD are robust to the odd spot inside it)
    R = 4 * r
    j0, j1 = max(0, int(x - R)), min(W, int(x + R) + 1)
    i0, i1 = max(0, int(y - R)), min(H, int(y + R) + 1)
    win = img[i0:i1, j0:j1]
    jj, ii = np.meshgrid(np.arange(j0, j1) + 0.5, np.arange(i0, i1) + 0.5)
    d = np.hypot(jj - x, ii - y)
    ring = win[(d > 2 * r) & (d <= R)]
    if ring.size < 20:
        ring = win.ravel()
    bg = float(np.median(ring))
    noise = 1.4826 * float(np.median(np.abs(ring - bg)))
    noise = max(noise, 1e-3 * max(abs(bg), 1.0), 1e-9)
    # seed: brightest pixel near the click (lightly smoothed against hot pixels)
    near = d <= r
    if not near.any():
        return None
    sm = win.copy()
    sm[1:-1, 1:-1] = (win[:-2, 1:-1] + win[2:, 1:-1] + win[1:-1, :-2] + win[1:-1, 2:]
                      + 4 * win[1:-1, 1:-1]) / 8
    cand = np.where(near, sm, -np.inf)
    si, sj = np.unravel_index(int(np.argmax(cand)), cand.shape)
    peak = float(sm[si, sj]) - bg
    snr = peak / noise
    if peak <= 0 or snr < min_snr:
        return None
    # connected region above half maximum, grown from the seed (bounded box)
    L = int(max(3 * r, 30))
    b0, b1 = max(0, i0 + si - L), min(H, i0 + si + L + 1)
    c0, c1 = max(0, j0 + sj - L), min(W, j0 + sj + L + 1)
    box = img[b0:b1, c0:c1]
    above = box > bg + 0.5 * peak
    reg = np.zeros_like(above)
    reg[i0 + si - b0, j0 + sj - c0] = True
    reg &= above
    if not reg.any():
        reg[i0 + si - b0, j0 + sj - c0] = True
    while True:
        g = reg.copy()
        g[1:] |= reg[:-1]
        g[:-1] |= reg[1:]
        g[:, 1:] |= reg[:, :-1]
        g[:, :-1] |= reg[:, 1:]
        g &= above
        if (g == reg).all():
            break
        reg = g
    wts = np.where(reg, box - bg, 0.0)
    tot = wts.sum()
    if tot <= 0:
        return None
    bj, bi = np.meshgrid(np.arange(c0, c1) + 0.5, np.arange(b0, b1) + 0.5)
    return float((wts * bj).sum() / tot), float((wts * bi).sum() / tot), snr


@dataclass
class Spots:
    """Correspondences between DMD spot centres and their camera positions."""
    dmd: np.ndarray                                   # (N, 2) DMD centres
    cam: dict = field(default_factory=dict)           # index -> (x, y) camera
    source: dict = field(default_factory=dict)        # index -> "clicked" / "auto"

    def pairs(self):
        idx = sorted(self.cam)
        return (idx, np.array([self.cam[i] for i in idx]).reshape(-1, 2),
                self.dmd[idx].reshape(-1, 2))


def locate_all(img, spots: Spots, r: float = 15, min_snr: float = 6.0) -> int:
    """From >= 3 known spots, predict where the others are (DMD -> camera affine) and
    refine each by centroid. Returns how many were added."""
    idx, cam, dmd = spots.pairs()
    if len(idx) < 3:
        return 0
    try:
        to_cam = fit(dmd, cam, "affine")
    except ValueError:
        return 0
    added = 0
    for i, p in enumerate(apply(to_cam, spots.dmd)):
        if i in spots.cam:
            continue
        got = refine_spot(img, p[0], p[1], r, min_snr)
        if got is not None:
            spots.cam[i] = got[:2]
            spots.source[i] = "auto"
            added += 1
    return added


@dataclass
class Result:
    matrix: np.ndarray
    model: str
    indices: list
    residuals: np.ndarray      # (N,) DMD mirrors

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(self.residuals ** 2))) if len(self.residuals) else 0.0


def calibrate(spots: Spots, model: str = "affine") -> Result:
    """Fit camera -> DMD from the located spots."""
    idx, cam, dmd = spots.pairs()
    M = fit(cam, dmd, model)
    res = np.sqrt(((apply(M, cam) - dmd) ** 2).sum(axis=1))
    return Result(M, model, idx, res)


def matrix_from_settings(s):
    """The saved camera -> DMD matrix (3x3) or None when uncalibrated."""
    cal = getattr(s, "dmd_calibration", None) or {}
    m = cal.get("matrix")
    return np.asarray(m, float) if m is not None else None


def summary_text(cal: dict) -> str:
    if not cal or cal.get("matrix") is None:
        return "none"
    return (f"{cal.get('model', '?')}, {cal.get('n_spots', '?')} spots, RMS "
            f"{cal.get('rms', float('nan')):.2f} mirrors, image "
            f"{cal.get('image_size', '?')} ({_frame_text(cal.get('camera_frame'))}), "
            f"saved {cal.get('created', '?')}")


def _frame_text(frame):
    from .imgmeta import describe
    return describe(frame)


# ---------------------------------------------------------------- images
def load_image(path: str) -> np.ndarray:
    """2-D float image from TIFF (16-bit fine; first page of a stack), PNG, JPG or .npy."""
    p = str(path)
    if p.lower().endswith(".npy"):
        a = np.load(p)
    else:
        a = None
        try:
            import tifffile  # optional, best for scientific TIFFs
            if p.lower().endswith((".tif", ".tiff")):
                a = tifffile.imread(p, key=0)
        except ImportError:
            pass
        if a is None:
            try:
                from PIL import Image
                with Image.open(p) as im:
                    im.seek(0)
                    a = np.array(im)
            except ImportError:
                raise ValueError("Install Pillow or tifffile to read images "
                                 "(pip install pillow tifffile)") from None
    a = np.asarray(a, dtype=np.float32)
    while a.ndim > 2:           # colour -> grey, stacks -> first plane
        a = a.mean(axis=-1) if a.shape[-1] in (3, 4) else a[0]
    if a.ndim != 2:
        raise ValueError(f"Not a 2-D image: shape {a.shape}")
    return a


IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".npy")


def _natural_key(path) -> list:
    """file2 < file10 (like ImageJ's Import > Image Sequence)."""
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", Path(path).name)]


def sequence_files(folder) -> list[Path]:
    """Image files of a folder in natural name order. Only the most common file type
    is used, so a stray PNG next to the TIFFs is ignored."""
    files = [f for f in Path(folder).iterdir()
             if f.is_file() and f.suffix.lower() in IMAGE_EXTS and not f.name.startswith(".")]
    if not files:
        return []
    kind = lambda f: ".tif" if f.suffix.lower() == ".tiff" else f.suffix.lower()  # noqa
    exts = [kind(f) for f in files]
    common = max(set(exts), key=exts.count)
    return sorted((f for f in files if kind(f) == common), key=_natural_key)


def _read_plane(path) -> np.ndarray:
    p = str(path)
    if p.lower().endswith(".npy"):
        a = np.load(p)
    else:
        a = None
        if p.lower().endswith((".tif", ".tiff")):
            try:
                import tifffile
                a = tifffile.imread(p, key=0)
            except ImportError:
                pass
        if a is None:
            from PIL import Image
            with Image.open(p) as im:
                a = np.array(im)
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        a = a[..., :3].mean(axis=-1)
    while a.ndim > 2:
        a = a[0]
    return a


class ImageSequence:
    """A folder of single images used as a (Z, H, W) stack. Planes are read on demand
    (a few are cached), so big sequences don't have to fit in memory. Supports
    len(), .shape, .dtype, seq[z] and seq[z_slice, y_slice, x_slice]."""

    ndim = 3

    def __init__(self, folder, files=None):
        self.folder = Path(folder)
        self.files = list(files) if files is not None else sequence_files(folder)
        if not self.files:
            raise ValueError(f"No images in {folder}")
        first = _read_plane(self.files[0])
        self.dtype = first.dtype
        self.shape = (len(self.files),) + first.shape
        self._cache = {0: first}

    def __len__(self):
        return self.shape[0]

    def plane(self, z: int) -> np.ndarray:
        z = int(z) % len(self)
        a = self._cache.get(z)
        if a is None:
            a = _read_plane(self.files[z])
            if a.shape != self.shape[1:]:
                raise ValueError(f"{self.files[z].name} is {a.shape[1]}×{a.shape[0]}, the "
                                 f"others {self.shape[2]}×{self.shape[1]}")
            if len(self._cache) >= 8:
                self._cache.pop(next(iter(self._cache)))
            self._cache[z] = a
        return a

    def __getitem__(self, idx):
        if not isinstance(idx, tuple):
            idx = (idx,)
        z, rest = idx[0], idx[1:]
        if isinstance(z, (int, np.integer)):
            return self.plane(z)[rest] if rest else self.plane(z)
        zs = range(len(self))[z]
        return np.stack([self.plane(i)[rest] if rest else self.plane(i) for i in zs])

    def __array__(self, dtype=None, copy=None):
        a = np.stack([self.plane(i) for i in range(len(self))])
        return a.astype(dtype) if dtype is not None else a


def max_projection(stack) -> np.ndarray:
    """Max over z, one plane at a time (works for ImageSequence without loading all)."""
    out = np.array(stack[0], copy=True)
    for z in range(1, stack.shape[0]):
        np.maximum(out, stack[z], out=out)
    return out


def load_stack(path: str):
    """(Z, H, W) image stack from a folder of images (one plane per file, natural name
    order, like ImageJ's Import > Image Sequence), a multi-page TIFF (ImageJ hyperstacks:
    all planes, in file order), a 3-D .npy, or a single image (Z = 1). Keeps the file's
    dtype, so a 16-bit stack takes 2 bytes/pixel; uncompressed TIFFs are memory-mapped
    and folders are read plane by plane."""
    p = str(path)
    if Path(p).is_dir():
        return ImageSequence(p)
    a = None
    if p.lower().endswith(".npy"):
        a = np.load(p, mmap_mode="r")
    elif p.lower().endswith((".tif", ".tiff")):
        try:
            import tifffile
        except ImportError:
            tifffile = None
        if tifffile is not None:
            try:
                a = tifffile.memmap(p, mode="r")
            except Exception:
                a = tifffile.imread(p)
        else:
            from PIL import Image, ImageSequence as PilSequence
            with Image.open(p) as im:
                a = np.stack([np.array(f) for f in PilSequence.Iterator(im)])
    if a is None:
        a = load_image(p)
    a = np.asarray(a) if not isinstance(a, np.memmap) else a
    if a.ndim >= 3 and a.shape[-1] in (3, 4) and a.ndim in (3, 4) and a.shape[-2] > 4:
        a = a[..., :3].mean(axis=-1)              # RGB(A) -> grey
    if a.ndim == 2:
        a = a[None]
    if a.ndim > 3:
        a = a.reshape(-1, a.shape[-2], a.shape[-1])
    if a.ndim != 3:
        raise ValueError(f"Not an image stack: shape {a.shape}")
    return a


def display_range(stack: np.ndarray, lo_pct=0.5, hi_pct=99.9) -> tuple[float, float]:
    """Contrast limits for a whole stack, from a subsample (fast for big stacks)."""
    z = max(1, stack.shape[0] // 16)
    s = max(1, int(np.sqrt(stack.shape[1] * stack.shape[2] / 250_000)))
    sample = np.asarray(stack[::z, ::s, ::s], dtype=np.float32)
    lo, hi = np.percentile(sample, [lo_pct, hi_pct])
    return float(lo), float(hi if hi > lo else lo + 1)


def synthetic_image(mask: np.ndarray, dmd_to_cam, shape=(1024, 1024), blur: float = 1.5,
                    background: float = 100.0, signal: float = 2000.0,
                    seed: int | None = 0) -> np.ndarray:
    """What a camera would see of `mask` (for the simulator and tests)."""
    H, W = shape
    inv = np.linalg.inv(np.asarray(dmd_to_cam, float))
    img = np.zeros(shape)
    for oy in (0.25, 0.75):        # 2x2 supersampling
        for ox in (0.25, 0.75):
            jj, ii = np.meshgrid(np.arange(W) + ox, np.arange(H) + oy)
            d = apply(inv, np.c_[jj.ravel(), ii.ravel()])
            xi, yi = np.floor(d[:, 0]).astype(int), np.floor(d[:, 1]).astype(int)
            ok = (xi >= 0) & (xi < mask.shape[1]) & (yi >= 0) & (yi < mask.shape[0])
            v = np.zeros(len(d))
            v[ok] = mask[yi[ok], xi[ok]]
            img += v.reshape(H, W) / 4
    if blur > 0:
        fy, fx = np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None, :]
        g = np.exp(-2 * (math.pi * blur) ** 2 * (fx ** 2 + fy ** 2))
        img = np.fft.irfft2(np.fft.rfft2(img) * g, s=shape)
    rng = np.random.default_rng(seed)
    img = background + signal * np.clip(img, 0, None)
    img = rng.poisson(img).astype(float)
    return np.clip(img, 0, 65535).astype(np.uint16)


def example_dmd_to_cam(width: int, height: int, shape=(1024, 1024), seed: int | None = None):
    """A plausible DMD -> camera transform: demagnified, rotated, mirrored, offset."""
    rng = np.random.default_rng(seed)
    s = 0.62 * min(shape[0] / height, shape[1] / width) * rng.uniform(0.9, 1.1)
    a = math.radians(rng.uniform(-8, 8))
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    F = np.diag([1, -1])                     # mirror flip, as through a camera port
    A = s * R @ F
    c_dmd = np.array([width / 2, height / 2])
    c_cam = np.array([shape[1] / 2, shape[0] / 2]) + rng.uniform(-30, 30, 2)
    M = np.eye(3)
    M[:2, :2] = A
    M[:2, 2] = c_cam - A @ c_dmd
    return M
