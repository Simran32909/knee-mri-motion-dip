"""Slice extraction, normalisation and the in-memory slice dataset used for training.

Processed format (one file per split, written by scripts/01_preprocess.py):
    <split>.npz with
        x, y   float16 (N, S, S)  motion scan / clean rescan, each volume divided by its OWN 99.5th
                                  percentile and clipped to [0, 1]  (X never sees Y's scale: at test
                                  time Y is unknown)
        fg     bool    (N, S, S)  foreground (knee) mask from Otsu on the clean volume
        pair   str     (N,)       pair id  <patient>_<plane>_<series>
        k      int16   (N,)       slice index in the original volume
Slices are shown "upright" = vol[:, :, k].T (the convention used in all figures).

PROVISIONAL (needs the user's OK in Phase 1): in-plane sizes range 232x256 .. 640x640 with pixel sizes
0.27 .. 0.7 mm, so slices are first resampled to a common pixel size (`spacing_mm`) and then centre
cropped / padded to `size`. Default 0.7 mm x 256 px = 17.9 cm field of view.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.registration import phase_cross_correlation

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- preprocessing
def load_volume(path):
    img = nib.load(ROOT / path)
    return np.asarray(img.dataobj, dtype=np.float32), tuple(float(z) for z in img.header.get_zooms()[:3])


def norm_volume(v, q=99.5):
    return np.clip(v / max(float(np.percentile(v, q)), 1e-6), 0, 1).astype(np.float32)


def resample_inplane(v, zooms, spacing_mm):
    f = (zooms[0] / spacing_mm, zooms[1] / spacing_mm, 1.0)
    return v if np.allclose(f[:2], 1, atol=1e-3) else ndi.zoom(v, f, order=1)


def crop_pad(sl, size):
    out = np.zeros((size, size), sl.dtype)
    h, w = sl.shape
    sh, sw = max(0, (h - size) // 2), max(0, (w - size) // 2)  # source offsets (crop)
    dh, dw = max(0, (size - h) // 2), max(0, (size - w) // 2)  # destination offsets (pad)
    ch, cw = min(h, size), min(w, size)
    out[dh:dh + ch, dw:dw + cw] = sl[sh:sh + ch, sw:sw + cw]
    return out


def slice_ncc(x, y, fg):
    """Median over slices of the correlation between X and Y inside the knee mask."""
    v = [float(np.corrcoef(x[i][fg[i]], y[i][fg[i]])[0, 1]) for i in range(len(x)) if fg[i].sum() > 10]
    return float(np.median(v)) if v else float("nan")


def align_y_to_x(x, y, thr):
    """Shift the clean rescan Y onto the motion scan X with ONE in-plane translation per volume (median of
    per-slice phase-correlation estimates). X — and so its motion artifact — is never modified."""
    sh = np.median([phase_cross_correlation(x[i], y[i], upsample_factor=4, normalization=None)[0]
                    for i in range(len(x))], 0)
    y2 = np.stack([ndi.shift(y[i], sh, order=1, mode="constant") for i in range(len(y))]).astype(np.float32)
    return y2, y2 > thr, sh


def pair_slices(path_art, path_clean, spacing_mm=0.7, size=256, min_fg=0.05, align=False):
    """Return x, y (n,S,S float32), fg (n,S,S bool), k (n,) for one X/Y pair (shapes must match).
    align=True also shifts Y onto X and returns (x, y, fg, k, info) with NCC before/after and the shift."""
    X, zx = load_volume(path_art)
    Y, zy = load_volume(path_clean)
    if X.shape != Y.shape:
        raise ValueError(f"shape mismatch {X.shape} vs {Y.shape}")
    X = resample_inplane(norm_volume(X), zy, spacing_mm)
    Y = resample_inplane(norm_volume(Y), zy, spacing_mm)
    thr = threshold_otsu(Y)
    xs, ys, fgs, ks = [], [], [], []
    for k in range(Y.shape[2]):
        y = crop_pad(Y[:, :, k].T, size)
        fg = y > thr
        if fg.mean() < min_fg:
            continue
        xs.append(crop_pad(X[:, :, k].T, size)); ys.append(y); fgs.append(fg); ks.append(k)
    if not ks:  # no slice has enough tissue (empty / odd volume) — caller decides what to do
        e = np.zeros((0, size, size), np.float32)
        out = (e, e.copy(), e.astype(bool), np.zeros(0, np.int16))
        return out + (dict(ncc_before=np.nan, ncc_after=np.nan, shift_px=[0.0, 0.0]),) if align else out
    x, y, fg, k = np.stack(xs), np.stack(ys), np.stack(fgs), np.array(ks, np.int16)
    if not align:
        return x, y, fg, k
    before = slice_ncc(x, y, fg)
    y, fg, sh = align_y_to_x(x, y, thr)
    return x, y, fg, k, dict(ncc_before=before, ncc_after=slice_ncc(x, y, fg),
                             shift_px=[round(float(v), 2) for v in sh])


def knee_mask(y, rel=0.15, min_abs=0.04, sigma=2.0, close=5):
    """Whole-knee mask for one preprocessed clean slice Y (256², [0, 1]) — replaces the Otsu mask for
    evaluation (Phase 6). The Otsu mask (y > volume threshold) misses dark tissue when bright fluid raises the
    threshold, and a fixed low threshold fails on scans whose field of view is lit.
      1. smooth Y (Gaussian, sigma px) so noise does not break the outline;
      2. background level bg = median brightness in a 15-px band just inside the field of view (zero padding
         excluded), so lit backgrounds are handled;
      3. threshold t = bg + max(min_abs, rel * (99th pct - bg));
      4. close gaps, fill holes (dark tissue inside the outline counts as knee), keep the largest region,
         small opening to drop thin bridges.
    Parameters chosen by eye on train/val slices (2026-11-25)."""
    s = ndi.gaussian_filter(y.astype(np.float32), sigma)
    fov = ndi.binary_fill_holes(y > 0)
    band = fov & ~ndi.binary_erosion(fov, iterations=15)
    bg = float(np.median(s[band])) if band.sum() > 100 else 0.0
    top = float(np.percentile(s[fov], 99)) if fov.any() else 1.0
    m = s > bg + max(min_abs, rel * (top - bg))
    m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=close, border_value=0))
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    return ndi.binary_opening(m, iterations=2)


def save_split(path, items):
    """items: list of (pair_id, x, y, fg, k) as returned by pair_slices."""
    np.savez(path,
             x=np.concatenate([i[1] for i in items]).astype(np.float16),
             y=np.concatenate([i[2] for i in items]).astype(np.float16),
             fg=np.concatenate([i[3] for i in items]),
             pair=np.concatenate([[i[0]] * len(i[4]) for i in items]),
             k=np.concatenate([i[4] for i in items]))


# ----------------------------------------------------------------------------- dataset
def patient_of(pair):
    """Pair id <patient>_<plane>_<series> -> patient id."""
    return str(pair).split("_transection")[0].split("_sagittal")[0].split("_coronal")[0]


class SliceSet:
    """Whole split held on the GPU (≈10k slices × 256² × fp16 × 2 ≈ 2.6 GB) — no DataLoader needed."""

    def __init__(self, path, device, frac=1.0, subset_seed=0):
        d = np.load(path, allow_pickle=False)
        keep = slice(None)
        self.patients = None
        if frac < 1.0:  # patient-level subset; nested across fractions (same shuffled order, longer prefix)
            pats = np.array([patient_of(p) for p in d["pair"]])
            uniq = np.array(sorted(set(pats)))
            order = np.random.RandomState(subset_seed).permutation(len(uniq))
            self.patients = sorted(uniq[order[:int(np.ceil(frac * len(uniq)))]].tolist())
            keep = np.isin(pats, self.patients)
        self.x = torch.from_numpy(d["x"][keep]).to(device)
        self.y = torch.from_numpy(d["y"][keep]).to(device)
        self.fg = torch.from_numpy(d["fg"][keep]).to(device)
        self.pair = d["pair"][keep]
        self.k = d["k"][keep]
        self.n = len(self.x)

    def get(self, idx):
        return (self.x[idx].float().unsqueeze(1), self.y[idx].float().unsqueeze(1),
                self.fg[idx].unsqueeze(1))


def augment(x, y, fg, gen, max_deg=5.0, zoom=0.0, intensity=0.0):
    """Horizontal flip (p=0.5) + rotation in ±max_deg, identical for x, y, fg.
    Optional (regularisation, default off): zoom by a factor in [1-zoom, 1+zoom] and brightness scaling by a
    factor in [1-intensity, 1+intensity], both identical for x and y.
    NO vertical flips / 90° rotations: they would scramble the phase-encode (ghosting) direction."""
    b, dev = x.shape[0], x.device
    flip = torch.where(torch.rand(b, generator=gen, device=dev) < 0.5, -1.0, 1.0)
    a = (torch.rand(b, generator=gen, device=dev) * 2 - 1) * np.deg2rad(max_deg)
    z = 1 + (torch.rand(b, generator=gen, device=dev) * 2 - 1) * zoom if zoom else 1.0  # >1 = zoom out
    c, s = torch.cos(a) * z, torch.sin(a) * z
    theta = torch.stack([torch.stack([c * flip, -s, torch.zeros_like(a)], 1),
                         torch.stack([s * flip, c, torch.zeros_like(a)], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    warp = lambda t: F.grid_sample(t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    x, y, fg = warp(x), warp(y), warp(fg.float()) > 0.5
    if intensity:
        k = (1 + (torch.rand(b, 1, 1, 1, generator=gen, device=dev) * 2 - 1) * intensity)
        x, y = x * k, y * k
    return x, y, fg
