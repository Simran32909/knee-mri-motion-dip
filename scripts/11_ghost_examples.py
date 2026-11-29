"""Visual check of the per-scan ghost-direction measure from scripts/10_analysis.py (train only).
For each class (up-down / left-right / unclear): 4 most clear-cut pairs, middle slice: X, Y, R = X - Y with
the measured air regions outlined (blue = above/below the knee, red = left/right of it).

    python scripts/11_ghost_examples.py   ->  results/analysis/5_ghost_examples.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/analysis"
g = pd.read_csv(OUT / "ghost_direction_per_pair.csv", index_col=0)
z = np.load(ROOT / "data/processed/train.npz")
pairs = z["pair"]
m = 6
picks = []
for cls, asc in (("up-down", False), ("left-right", True), ("unclear", None)):
    s = g[g.direction == cls]
    s = s.reindex((s.leak_ratio_ud_over_lr - 1).abs().sort_values().index) if asc is None else \
        s.sort_values("leak_ratio_ud_over_lr", ascending=asc)
    picks += [(cls, p) for p in s.index[:4]]
fig, ax = plt.subplots(len(picks), 3, figsize=(12, 4 * len(picks)))
for i, (cls, p) in enumerate(picks):
    idx = np.where(pairs == p)[0]; j = idx[len(idx) // 2]
    x, y, fg = z["x"][j].astype(np.float32), z["y"][j].astype(np.float32), z["fg"][j]
    r = x - y; v = np.percentile(np.abs(r), 99.5)
    rows, cols = np.where(fg.any(1))[0], np.where(fg.any(0))[0]
    r0, r1, c0, c1 = rows[0] - m, rows[-1] + m, cols[0] - m, cols[-1] + m
    for k, (img, t, kw) in enumerate([(x, "X (motion)", dict(cmap="gray", vmin=0, vmax=0.6)),
                                      (y, "Y (clean)", dict(cmap="gray", vmin=0, vmax=0.6)),
                                      (r, "R = X − Y", dict(cmap="RdBu_r", vmin=-v, vmax=v))]):
        ax[i, k].imshow(img, **kw); ax[i, k].axis("off")
        ax[i, k].set_title(f"{cls}: {p[:16]}  ratio {g.loc[p, 'leak_ratio_ud_over_lr']:.2f}\n{t}" if k == 0 else t, fontsize=10)
    a = ax[i, 2]
    for (y0, y1) in ((0, max(r0, 0)), (r1 + 1, 256)):
        a.add_patch(Rectangle((max(c0, 0), y0), c1 - max(c0, 0), y1 - y0, fill=False, ec="#1971c2", lw=1.5))
    for (x0, x1) in ((0, max(c0, 0)), (c1 + 1, 256)):
        a.add_patch(Rectangle((x0, max(r0, 0)), x1 - x0, r1 - max(r0, 0), fill=False, ec="#c92a2a", lw=1.5))
fig.suptitle("Ghost direction check (train). X/Y shown with dark-boosted contrast so faint ghosts in the air are "
             "visible.\nRatio = artifact in blue boxes ÷ red boxes (>1.5 'up-down', <0.67 'left-right').", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "5_ghost_examples.png", dpi=55)
print("wrote", OUT / "5_ghost_examples.png")
