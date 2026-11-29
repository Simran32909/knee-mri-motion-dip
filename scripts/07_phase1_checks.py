"""Phase 1 visual / numeric checks of the preprocessed data -> results/figures/phase1/ + printed numbers.

1. alignment.png      6 train pairs with the largest Y->X shift: X, Y before, Y after, |X-Y| before/after
2. edges.png + numbers: does the knee touch the 256x256 border after 0.7 mm resampling? (train+val)
                        one example slice per original in-plane size
3. ghosts.png + numbers: which way do motion ghosts run? Energy of R = X - Y along the up-down vs
                        left-right axis of its spectrum, over ALL train slices (train only)
4. test_2023_62.png   why the test pair 2023_62 keeps only 2 slices (data check only, no metrics)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dipmri.data import load_volume, norm_volume, pair_slices, resample_inplane  # noqa: E402

OUT = ROOT / "results/figures/phase1"
OUT.mkdir(parents=True, exist_ok=True)
inv = pd.read_csv(ROOT / "data/inventory.csv", dtype={"series": str})
inv["pair"] = inv.patient + "_transection_" + inv.series
man = pd.read_csv(ROOT / "data/processed/manifest.csv")
# pair ids only identify a scan within ONE plane: filter to transverse first (same as 01_preprocess.py)
paths = inv[(inv.plane == "transection") & ((inv.variant == "raw") | (inv.split == "train"))].set_index("pair")
assert paths.index.is_unique
report = {}


def show(ax, img, title, **kw):
    ax.imshow(img, cmap=kw.pop("cmap", "gray"), **kw); ax.set_title(title, fontsize=10); ax.axis("off")


# ---------------------------------------------------------------- 1. alignment
def alignment():
    m = man[man.set.isin(["train", "val"]) & man.kept].copy()
    m["shift"] = m.shift_px.apply(lambda s: float(np.hypot(*json.loads(s))))
    pick = m.sort_values("shift", ascending=False).head(6)
    fig, ax = plt.subplots(6, 5, figsize=(17, 21))
    for i, (_, r) in enumerate(pick.iterrows()):
        p = paths.loc[r.pair]
        x, y0, fg0, k = pair_slices(p.path_art, p.path_clean)
        _, y1, fg1, _, info = pair_slices(p.path_art, p.path_clean, align=True)
        j = len(k) // 2
        show(ax[i, 0], x[j], f"{r.patient[:14]}\nX (motion scan)", vmin=0, vmax=1)
        show(ax[i, 1], y0[j], "Y as downloaded", vmin=0, vmax=1)
        show(ax[i, 2], y1[j], f"Y shifted by {info['shift_px']} px", vmin=0, vmax=1)
        show(ax[i, 3], np.abs(x[j] - y0[j]), f"|X − Y| before\nNCC {info['ncc_before']:.2f}", cmap="inferno", vmin=0, vmax=.5)
        show(ax[i, 4], np.abs(x[j] - y1[j]), f"|X − Y| after\nNCC {info['ncc_after']:.2f}", cmap="inferno", vmin=0, vmax=.5)
    fig.suptitle("Shift check: the 6 kept train/val pairs with the LARGEST shift (middle slice).\n"
                 "Bright outlines in 'before' = the knee sits in a different place; they should fade in 'after'.",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(OUT / "alignment.png", dpi=70); plt.close(fig)
    s = m["shift"]
    report["shift_px"] = dict(median=round(s.median(), 1), p90=round(s.quantile(.9), 1), max=round(s.max(), 1),
                              over_5px=int((s > 5).sum()), pairs=len(s))
    print("[alignment] shift size over kept train/val pairs (px of 0.7 mm):", report["shift_px"])


# ---------------------------------------------------------------- 2. edges
def edges():
    rows = []
    for s in ("train", "val"):
        z = np.load(ROOT / f"data/processed/{s}.npz")
        fg = z["fg"]
        border = np.concatenate([fg[:, :2, :].reshape(len(fg), -1), fg[:, -2:, :].reshape(len(fg), -1),
                                 fg[:, :, :2].reshape(len(fg), -1), fg[:, :, -2:].reshape(len(fg), -1)], 1)
        touch = border.mean(1)  # fraction of the 2-px frame that is tissue
        rows.append(pd.DataFrame(dict(set=s, pair=z["pair"], touch=touch)))
    d = pd.concat(rows)
    report["edges"] = dict(slices=len(d), slices_touching_edge=int((d.touch > 0.02).sum()),
                           pairs_with_any=int(d[d.touch > 0.02].pair.nunique()))
    print("[edges] slices whose knee touches the 256² border (>2% of the frame is tissue):", report["edges"])
    # one example per original in-plane size (train)
    t = man[(man.set == "train") & man.kept].merge(paths[["shape_art", "zooms_art"]], left_on="pair", right_index=True)
    t["inplane"] = t.shape_art.str.rsplit("x", n=1).str[0]
    ex = t.groupby("inplane").head(1).sort_values("inplane").head(8)
    z = np.load(ROOT / "data/processed/train.npz")
    fig, ax = plt.subplots(2, len(ex), figsize=(3.3 * len(ex), 7))
    for i, (_, r) in enumerate(ex.iterrows()):
        idx = np.where(z["pair"] == r.pair)[0]; j = idx[len(idx) // 2]
        V, zz = load_volume(paths.loc[r.pair].path_art)
        raw = norm_volume(V)[:, :, z["k"][j]].T
        show(ax[0, i], raw, f"original {r.inplane}\n@ {float(r.zooms_art.split('x')[0]):.2f} mm", vmin=0, vmax=1)
        show(ax[1, i], z["x"][j].astype(np.float32), "after: 256² @ 0.7 mm", vmin=0, vmax=1)
    fig.suptitle("Resize check: every original size ends up at 0.7 mm pixels, 256×256 (17.9 cm). The knee should "
                 "be whole and about the same size in every bottom image.", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / "resize.png", dpi=70); plt.close(fig)


# ---------------------------------------------------------------- 3. ghost direction
def ghosts():
    z = np.load(ROOT / "data/processed/train.npz")
    x, y, fg = z["x"].astype(np.float32), z["y"].astype(np.float32), z["fg"]
    n, h, w = x.shape
    c, band = 4, 2  # skip the centre (broad brightness), use a thin strip along each axis
    ratios, mean_spec = [], np.zeros((h, w))
    for i in range(0, n, 256):
        r = x[i:i + 256] - y[i:i + 256]
        P = np.abs(np.fft.fftshift(np.fft.fft2(r), axes=(-2, -1))) ** 2
        mean_spec += P.sum(0)
        ud = P[:, :, w // 2 - band:w // 2 + band + 1].sum((1, 2)) - P[:, h // 2 - c:h // 2 + c + 1, w // 2 - band:w // 2 + band + 1].sum((1, 2))
        lr = P[:, h // 2 - band:h // 2 + band + 1, :].sum((1, 2)) - P[:, h // 2 - band:h // 2 + band + 1, w // 2 - c:w // 2 + c + 1].sum((1, 2))
        ratios.append(ud / np.maximum(lr, 1e-12))
    ratio = np.concatenate(ratios)
    pair_ratio = pd.Series(ratio).groupby(z["pair"]).median()
    report["ghosts"] = dict(slices=n, median_ratio_updown_over_leftright=round(float(np.median(ratio)), 2),
                            frac_slices_updown=round(float((ratio > 1).mean()), 3),
                            pairs=len(pair_ratio), frac_pairs_updown=round(float((pair_ratio > 1).mean()), 3),
                            frac_pairs_ratio_over_2=round(float((pair_ratio > 2).mean()), 3),
                            frac_pairs_ratio_under_half=round(float((pair_ratio < .5).mean()), 3))
    print("[ghosts] energy of R=X−Y along up-down vs left-right axis of the spectrum (train):", report["ghosts"])
    # figure: mean residual spectrum + 8 example residuals (pairs with strongest artifact)
    fig = plt.figure(figsize=(20, 9))
    a0 = fig.add_subplot(2, 6, (1, 8))
    show(a0, np.log1p(mean_spec / n), f"Average frequency picture of R = X − Y\nover all {n} train slices",
         cmap="magma")
    a0.text(w / 2, 6, "up-down axis", color="cyan", ha="center", va="top", fontsize=11)
    a0.text(6, h / 2, "left-right axis", color="cyan", ha="left", va="bottom", fontsize=11)
    sev = pd.Series(((x - y) ** 2).mean((1, 2))).groupby(z["pair"]).mean().sort_values(ascending=False)
    slots = [3, 4, 5, 6, 9, 10, 11, 12]
    for s_, p in zip(slots, sev.index[:8]):
        idx = np.where(z["pair"] == p)[0]; j = idx[len(idx) // 2]
        r = x[j] - y[j]; v = np.percentile(np.abs(r), 99)
        show(fig.add_subplot(2, 6, s_), r, f"{p[:12]}  R = X − Y\nratio {pair_ratio[p]:.1f}", cmap="RdBu_r", vmin=-v, vmax=v)
    fig.suptitle("Which way do the motion ghosts run?  'ratio' = energy along the up-down axis ÷ left-right axis "
                 "(>1: ghosts repeat top-to-bottom, i.e. horizontal bands).  Examples = the 8 most-affected train pairs.",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT / "ghosts.png", dpi=70); plt.close(fig)


# ---------------------------------------------------------------- 4. test pair with 2 slices
def odd_test():
    p = paths.loc["2023_62_transection_0.0"]
    Y, zz = load_volume(p.path_clean)
    from skimage.filters import threshold_otsu
    Yn = resample_inplane(norm_volume(Y), zz, 0.7)
    thr = threshold_otsu(Yn)
    frac = [(Yn[:, :, k] > thr).mean() for k in range(Yn.shape[2])]
    report["test_2023_62"] = dict(shape=list(Y.shape), voxel_mm=[round(v, 3) for v in zz],
                                  tissue_per_slice=[round(float(f), 3) for f in frac], otsu_threshold=round(float(thr), 3))
    print("[2023_62]", report["test_2023_62"])
    ks = np.linspace(0, Y.shape[2] - 1, 6).astype(int)
    fig, ax = plt.subplots(1, 6, figsize=(20, 4))
    for a, k in zip(ax, ks):
        show(a, norm_volume(Y)[:, :, k].T, f"Y slice {k}: tissue {frac[k]:.1%}", vmin=0, vmax=1)
    fig.suptitle(f"Test pair 2023_62 (clean scan): shape {Y.shape}, voxel {np.round(zz, 2)} mm — "
                 f"why only 2 slices pass the 5% tissue rule", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(OUT / "test_2023_62.png", dpi=70); plt.close(fig)


if __name__ == "__main__":
    for f in (alignment, edges, ghosts, odd_test):
        f()
    (OUT / "phase1_checks.json").write_text(json.dumps(report, indent=2))
    print("wrote", OUT)
