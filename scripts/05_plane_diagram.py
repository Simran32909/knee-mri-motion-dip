"""Explainer figure: where the three MRI planes cut through one knee.

Uses the clean (motion-free) PD-FS scans of one patient scanned in all three
planes. For each displayed middle slice, the slice positions of the other two
scans are drawn as lines, computed from the NIfTI affines (shared scanner
coordinates), not hand-placed.

Usage: python scripts/05_plane_diagram.py [--patient ID] [--out results/figures/knee_planes.png]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PLANES = ["sagittal", "coronal", "transection"]
NAMES = {"sagittal": "Sagittal (side view)", "coronal": "Coronal (front view)",
         "transection": "Transverse / axial (top-down view)"}
COLORS = {"sagittal": "#e8590c", "coronal": "#1c7ed6", "transection": "#2f9e44"}
WORD = {"L": "Left", "R": "Right", "A": "Front", "P": "Back", "S": "Up (thigh)", "I": "Down (shin)"}
OPP = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}


def load(path):
    img = nib.load(path)
    return img, np.asarray(img.dataobj, dtype=np.float32)


def disp(vol, k):
    """Displayed image (rows, cols) = vol[:, :, k].T, so row r <-> voxel j, col c <-> voxel i."""
    return vol[:, :, k].T


def world_grid(img, k):
    """World (scanner mm) coordinates of every displayed pixel of slice k: shape (rows, cols, 3)."""
    ni, nj = img.shape[:2]
    jj, ii = np.mgrid[0:nj, 0:ni]  # rows=j, cols=i
    vox = np.stack([ii, jj, np.full_like(ii, k), np.ones_like(ii)], -1).astype(np.float64)
    return (vox @ img.affine.T)[..., :3]


def to_voxel(img, xyz):
    inv = np.linalg.inv(img.affine)
    h = np.concatenate([xyz, np.ones(xyz.shape[:-1] + (1,))], -1)
    return (h @ inv.T)[..., :3]


def edge_labels(img):
    """Anatomical direction at the right / bottom edges of the displayed image."""
    codes = nib.aff2axcodes(img.affine)  # direction each voxel axis points TOWARD
    # cols follow voxel i (increasing to the right), rows follow voxel j (increasing downward)
    return {"right": WORD[codes[0]], "left": WORD[OPP[codes[0]]],
            "bottom": WORD[codes[1]], "top": WORD[OPP[codes[1]]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="2022_222XXX20220606002285")
    ap.add_argument("--out", default="results/figures/knee_planes.png")
    a = ap.parse_args()

    inv = pd.read_csv(ROOT / "data/inventory.csv")
    rows = inv[(inv.patient == a.patient) & inv.sequence.str.startswith("pd_tse_fs")]
    scans = {}
    for p in PLANES:
        r = rows[rows.plane == p].iloc[0]
        img, vol = load(ROOT / r.path_clean)
        scans[p] = (img, vol)

    fig, axes = plt.subplots(1, 3, figsize=(18, 7.2))
    for ax, p in zip(axes, PLANES):
        img, vol = scans[p]
        k = vol.shape[2] // 2
        im = disp(vol, k)
        ax.imshow(im, cmap="gray", vmin=0, vmax=np.percentile(im, 99.5))
        xyz = world_grid(img, k)
        for q in PLANES:
            if q == p:
                continue
            qimg, qvol = scans[q]
            v = to_voxel(qimg, xyz)  # where each pixel sits inside scan q
            inside = ((v[..., 0] >= -0.5) & (v[..., 0] <= qvol.shape[0] - 0.5)
                      & (v[..., 1] >= -0.5) & (v[..., 1] <= qvol.shape[1] - 0.5))
            field = np.where(inside, v[..., 2], np.nan)
            nk = qvol.shape[2]
            ax.contour(field, levels=np.arange(nk), colors=COLORS[q], linewidths=0.6, alpha=0.55)
            ax.contour(field, levels=[nk // 2], colors=COLORS[q], linewidths=2.2)
        lab = edge_labels(img)
        kw = dict(color="yellow", fontsize=11, fontweight="bold", transform=ax.transAxes,
                  bbox=dict(facecolor="black", alpha=0.6, pad=2, edgecolor="none"))
        ax.text(0.5, 0.99, lab["top"], ha="center", va="top", **kw)
        ax.text(0.5, 0.01, lab["bottom"], ha="center", va="bottom", **kw)
        ax.text(0.01, 0.5, lab["left"], ha="left", va="center", rotation=90, **kw)
        ax.text(0.99, 0.5, lab["right"], ha="right", va="center", rotation=270, **kw)
        ax.set_title(f"{NAMES[p]}\nmiddle slice {k + 1} of {vol.shape[2]}", color=COLORS[p],
                     fontsize=14, fontweight="bold")
        for s in ax.spines.values():
            s.set_edgecolor(COLORS[p]); s.set_linewidth(4)
        ax.set_xticks([]); ax.set_yticks([])

    handles = [plt.Line2D([], [], color=COLORS[q], lw=2.2) for q in PLANES]
    fig.legend(handles, [f"where the {NAMES[q].split(' (')[0].lower()} slices cut" for q in PLANES],
               loc="lower center", ncol=3, fontsize=12, frameon=False)
    fig.suptitle("One knee, three planes. Thin coloured lines = every slice of the other scans; "
                 "thick line = their middle slice (the one shown in that panel).", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
