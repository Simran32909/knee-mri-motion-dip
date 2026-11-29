"""Knee-mask fix (2026-11-25, before Phase 6). Replaces the Otsu tissue mask for EVALUATION only.

    python scripts/08_knee_mask.py [--workers 12]

The Otsu mask (y > one Otsu threshold per volume) misses dark knee tissue on some slices because bright fluid
raises the threshold. dipmri.data.knee_mask builds a whole-knee mask per slice instead.
  train  untouched (the mask never enters the loss; changing it would change which pairs/slices are kept).
  val    same slices as before; the new mask is ADDED as array `knee` to data/processed/val.npz (fg kept, so
         earlier psnr_fg numbers stay reproducible).
  test   slices RE-SELECTED: every slice of the 45 test pairs is re-extracted with the same preprocessing and
         the same Y->X shift (re-estimated from the same slices; equals manifest.csv shift_px), and kept if the new mask covers >= 5% of it.
         Old file -> data/processed/test_otsu.npz; new data/processed/test.npz has x, y, fg (Otsu, old
         definition), knee (new), pair, k. Previously kept slices are checked to be bit-identical.
Writes results/knee_mask/{summary.json, per_pair_test.csv, check_val.png, check_test.png}.
"""
import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dipmri.data import knee_mask, pair_slices  # noqa: E402

PROC = ROOT / "data/processed"
OUT = ROOT / "results/knee_mask"
MIN_FG = 0.05


def masks(y):
    return np.stack([knee_mask(s) for s in y.astype(np.float32)])


def test_pair(args):
    """Every slice of one test pair, preprocessed exactly as in scripts/01_preprocess.py: the Y->X shift is
    re-estimated from the same slices as before (Otsu >= 5%, unshifted) — manifest.csv stores it rounded."""
    pair, pa, pc, stored_shift = args
    from skimage.filters import threshold_otsu
    from dipmri.data import align_y_to_x, load_volume, norm_volume, resample_inplane
    x, y, fg, k = pair_slices(pa, pc, min_fg=0.0)  # every slice, unaligned, Otsu fg
    Y, zy = load_volume(pc)
    thr = threshold_otsu(resample_inplane(norm_volume(Y), zy, 0.7))  # same threshold as pair_slices
    sel = fg.mean((1, 2)) >= MIN_FG  # the slices the original shift was estimated on
    _, _, sh = align_y_to_x(x[sel], y[sel], thr)
    assert np.allclose(np.round(sh, 2), stored_shift), (pair, sh, stored_shift)
    y = np.stack([ndi.shift(s, sh, order=1, mode="constant") for s in y]).astype(np.float32)
    fg = y > thr
    return pair, x.astype(np.float16), y.astype(np.float16), fg, masks(y), k


def overlay(ax, y, old, new, title):
    rgb = np.dstack([y, y, y]).clip(0, 1)
    rgb[new & ~old] = [0.2, 0.9, 0.2]; rgb[old & ~new] = [1, 0.2, 0.2]
    rgb[new ^ ndi.binary_erosion(new)] = [1, 1, 0]
    ax.imshow(rgb); ax.axis("off"); ax.set_title(title, fontsize=7)


def check_fig(y, old, new, pair, k, idx, path, title):
    cols = 6
    rows = int(np.ceil(len(idx) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    for a, i in zip(ax.flat, idx):
        overlay(a, y[i].astype(np.float32), old[i], new[i],
                f"{pair[i][:16]} k{k[i]}\nold {old[i].mean():.0%} → new {new[i].mean():.0%}")
    for a in ax.flat[len(idx):]:
        a.axis("off")
    fig.suptitle(title + "\nyellow = new knee outline · green = added by the new mask · red = only in the old mask",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(path, dpi=75); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}

    # ---------------- val: same slices, add `knee`
    v = dict(np.load(PROC / "val.npz"))
    if "knee" not in v:
        v["knee"] = masks(v["y"])
        np.savez(PROC / "val.npz", **v)
    kv = v["knee"]
    summary["val"] = dict(slices=len(kv), old_mean_cover=float(v["fg"].mean()), new_mean_cover=float(kv.mean()),
                          slices_new_below_5pct=int((kv.mean((1, 2)) < MIN_FG).sum()),
                          old_pixels_inside_new=float((v["fg"] & kv).sum() / v["fg"].sum()))

    # ---------------- test: re-select slices
    old_path = PROC / "test_otsu.npz"
    if not old_path.exists():
        shutil.copy2(PROC / "test.npz", old_path)
    old = np.load(old_path)
    man = pd.read_csv(PROC / "manifest.csv")
    man = man[(man.set == "test") & man.kept]
    inv = pd.read_csv(ROOT / "data/inventory.csv", dtype={"series": str})
    inv = inv[(inv.plane == "transection") & (inv.split == "test") & (inv.variant == "raw")].copy()
    inv["pair"] = inv.patient + "_transection_" + inv.series
    inv = inv.set_index("pair")
    jobs = [(p, inv.loc[p, "path_art"], inv.loc[p, "path_clean"], json.loads(s)) for p, s in zip(man.pair, man.shift_px)]
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for pair, x, y, fg, kn, k in ex.map(test_pair, jobs):
            res[pair] = (x, y, fg, kn, k)

    xs, ys, fgs, kns, ks, ps, rows = [], [], [], [], [], [], []
    max_diff = 0.0
    for pair in man.pair:  # same pair order as before
        x, y, fg, kn, k = res[pair]
        keep = kn.mean((1, 2)) >= MIN_FG
        o = np.where(old["pair"] == pair)[0]
        ok = old["k"][o]
        # previously kept slices must come out identical (same preprocessing + shift)
        for j, kk in zip(o, ok):
            i = int(np.where(k == kk)[0][0])
            max_diff = max(max_diff, float(np.abs(x[i].astype(np.float32) - old["x"][j].astype(np.float32)).max()),
                           float(np.abs(y[i].astype(np.float32) - old["y"][j].astype(np.float32)).max()))
            assert (fg[i] == old["fg"][j]).all(), f"Otsu fg mismatch {pair} k{kk}"
        rows.append(dict(pair=pair, slices_total=len(k), old_kept=len(ok), new_kept=int(keep.sum()),
                         added=int(len(set(k[keep]) - set(ok))), removed=int(len(set(ok) - set(k[keep])))))
        xs.append(x[keep]); ys.append(y[keep]); fgs.append(fg[keep]); kns.append(kn[keep]); ks.append(k[keep])
        ps += [pair] * int(keep.sum())
    assert max_diff == 0.0, f"re-extracted slices differ from the old test set (max {max_diff})"
    np.savez(PROC / "test.npz", x=np.concatenate(xs), y=np.concatenate(ys), fg=np.concatenate(fgs),
             knee=np.concatenate(kns), k=np.concatenate(ks), pair=np.array(ps))
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "per_pair_test.csv", index=False)
    kt = np.concatenate(kns); ft = np.concatenate(fgs)
    summary["test"] = dict(pairs=len(per), old_slices=int(per.old_kept.sum()), new_slices=int(per.new_kept.sum()),
                           added=int(per.added.sum()), removed=int(per.removed.sum()),
                           pairs_changed=int(((per.added + per.removed) > 0).sum()),
                           old_mean_cover=float(ft.mean()), new_mean_cover=float(kt.mean()),
                           old_pixels_inside_new=float((ft & kt).sum() / ft.sum()),
                           reextracted_identical=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(per[(per.added + per.removed) > 0].to_string(index=False))

    # ---------------- check figures: slices where old and new masks differ most + random ones
    rng = np.random.RandomState(0)
    for name, d in (("val", v), ("test", dict(np.load(PROC / "test.npz")))):
        gain = d["knee"].mean((1, 2)) - d["fg"].mean((1, 2))
        idx = list(np.argsort(-gain)[:12]) + list(rng.choice(len(gain), 12, replace=False))
        check_fig(d["y"], d["fg"], d["knee"], d["pair"], d["k"], idx, OUT / f"check_{name}.png",
                  f"{name}: top 2 rows = slices where the new mask adds most; bottom 2 rows = random slices")
    print("wrote", OUT)
