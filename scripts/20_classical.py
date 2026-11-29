"""Phase 3 (PLAN §5): grid-search the classical baselines on VAL. CPU only; test is NOT read.

    python scripts/20_classical.py [--workers 32] [--limit N] [--no-wandb]   ->  results/classical/

Metrics match training validation (dipmri/train.py::evaluate): per-slice PSNR (full image, data range 1),
PSNR inside the knee mask, SSIM (Gaussian 11/1.5), averaged over val slices; prediction clipped to [0, 1].
Selection metric = mean full-image val PSNR (same as the learned models' checkpoint selection).
NLM is slow, so its grid is tuned on every 4th val slice; the chosen setting is then scored on all of val.

Outputs
    val_grid.csv          every (method, setting): psnr, psnr_fg, ssim, n_slices
    val_best.csv/json     best setting per method, scored on all val slices (json also feeds final test eval)
    val_per_slice.csv     per-slice PSNR/SSIM of each method's best setting (for later per-patient stats)
    val_examples.png      fixed val slices: X | each best method | Y
wandb: one run per method, group 'classical', with the best setting as config and the grid as a table.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dipmri.classical import GRIDS, apply, hf_axis  # noqa: E402

OUT = ROOT / "results/classical"
LABEL = {"identity": "do nothing (input)", "gaussian": "Gaussian blur", "median": "median filter",
         "wiener": "Wiener filter", "butterworth": "Butterworth low-pass", "directional": "one-axis low-pass",
         "wavelet": "wavelet denoising", "nlm": "non-local means"}
G = {}


def init(path, limit, axes):
    d = np.load(path)
    n = limit or len(d["x"])
    G.update(x=d["x"][:n], y=d["y"][:n], fg=d["fg"][:n], pair=d["pair"][:n], axes=axes)


def psnr(a, b, m=None):
    se = (a - b) ** 2
    mse = se.mean() if m is None else se[m].mean() if m.any() else se.mean()
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def run(job):
    method, p, idx = job
    out = np.zeros((len(idx), 3))
    for j, i in enumerate(idx):
        x, y, fg = G["x"][i].astype(np.float64), G["y"][i].astype(np.float64), G["fg"][i]
        pred = np.clip(apply(method, x, p, axis_hint=G["axes"][G["pair"][i]]), 0, 1)
        out[j] = (psnr(pred, y), psnr(pred, y, fg),
                  structural_similarity(pred, y, data_range=1.0, gaussian_weights=True, sigma=1.5,
                                        use_sample_covariance=False))
    return method, p, idx, out


def pair_axes(path, limit):
    """'auto' axis per scan: sum the per-slice high-frequency comparison over the whole scan."""
    d = np.load(path)
    n = limit or len(d["x"])
    votes = {}
    for x, pr in zip(d["x"][:n], d["pair"][:n]):
        votes.setdefault(pr, []).append(hf_axis(x.astype(np.float64)) == "ud")
    return {pr: ("ud" if np.mean(v) >= 0.5 else "lr") for pr, v in votes.items()}


def ptxt(p):
    return ", ".join(f"{k}={v}" for k, v in p.items()) or "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--wandb-only", action="store_true", help="log saved results, no search")
    a = ap.parse_args()
    if a.wandb_only:
        return wandb_only()
    OUT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "data/processed/val.npz"
    t0 = time.time()
    axes = pair_axes(path, a.limit)
    print(f"auto axis per scan: {pd.Series(axes).value_counts().to_dict()}", flush=True)
    init(path, a.limit, axes)
    n = len(G["x"])
    allidx, sub = np.arange(n), np.arange(0, n, 4)

    # split each setting's slices into chunks so the pool stays busy
    chunks = lambda idx: np.array_split(idx, max(1, len(idx) // 100))
    jobs = [(m, p, c) for m, grid in GRIDS.items() for p in grid
            for c in chunks(sub if m == "nlm" else allidx)]
    print(f"{n} val slices, {sum(len(g) for g in GRIDS.values())} settings, {len(jobs)} jobs", flush=True)
    res = {}
    with Pool(a.workers, initializer=init, initargs=(path, a.limit, axes)) as pool:
        for k, (m, p, idx, out) in enumerate(pool.imap_unordered(run, jobs), 1):
            res.setdefault((m, ptxt(p)), (m, p, [], []))[2].append(idx)
            res[(m, ptxt(p))][3].append(out)
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)} jobs  {time.time() - t0:.0f}s", flush=True)

        rows = []
        for (m, pt), (_, p, idxs, outs) in res.items():
            o = np.concatenate(outs)
            rows.append(dict(method=m, setting=pt, params=json.dumps(p), psnr=o[:, 0].mean(),
                             psnr_fg=o[:, 1].mean(), ssim=o[:, 2].mean(), n_slices=len(o)))
        grid = pd.DataFrame(rows).sort_values(["method", "psnr"], ascending=[True, False])
        grid.to_csv(OUT / "val_grid.csv", index=False)

        # best per method, rescored on ALL val slices (only changes anything for nlm)
        best, per_slice = [], {}
        for m in GRIDS:
            r = grid[grid.method == m].iloc[0]
            p = json.loads(r.params)
            outs = [o for *_, o in pool.map(run, [(m, p, c) for c in chunks(allidx)])]
            o = np.concatenate(outs)
            per_slice[m] = o
            best.append(dict(method=m, label=LABEL[m], setting=r.setting, params=p, psnr=o[:, 0].mean(),
                             psnr_fg=o[:, 1].mean(), ssim=o[:, 2].mean(),
                             gain_db=o[:, 0].mean() - 0, n_slices=len(o)))
    base = per_slice["identity"]
    for b in best:
        o = per_slice[b["method"]]
        b["gain_db"] = b["psnr"] - base[:, 0].mean()
        b["slices_improved"] = float((o[:, 0] > base[:, 0] + 1e-9).mean())
    bdf = pd.DataFrame(best).sort_values("psnr", ascending=False)
    bdf.drop(columns="params").to_csv(OUT / "val_best.csv", index=False)
    (OUT / "val_best.json").write_text(json.dumps(best, indent=2))
    ps = pd.DataFrame({"pair": G["pair"], "k": np.load(path)["k"][:n]})
    for m, o in per_slice.items():
        ps[f"{m}_psnr"], ps[f"{m}_psnr_fg"], ps[f"{m}_ssim"] = o[:, 0], o[:, 1], o[:, 2]
    ps.to_csv(OUT / "val_per_slice.csv", index=False)
    print(bdf[["method", "setting", "psnr", "gain_db", "psnr_fg", "ssim", "slices_improved"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)

    # fixed example slices: X | each method's best | Y  (+ |error|x4 row)
    ex = np.linspace(0, n - 1, 4).astype(int)
    order = ["identity"] + [m for m in bdf.method if m != "identity"]
    fig, axs = plt.subplots(2 * len(ex), len(order) + 1, figsize=(2.2 * (len(order) + 1), 4.4 * len(ex)))
    imgs = {}
    for r, i in enumerate(ex):
        x, y = G["x"][i].astype(np.float64), G["y"][i].astype(np.float64)
        for c, m in enumerate(order):
            b = next(b for b in best if b["method"] == m)
            pr = np.clip(apply(m, x, b["params"], axis_hint=axes[G["pair"][i]]), 0, 1)
            imgs.setdefault(m, []).append(pr)
            axs[2 * r, c].imshow(pr, cmap="gray", vmin=0, vmax=1)
            axs[2 * r + 1, c].imshow(np.abs(pr - y), cmap="magma", vmin=0, vmax=0.25)
            axs[2 * r, c].set_title(("X (input)" if m == "identity" else LABEL[m]) +
                                    f"\n{psnr(pr, y):.2f} dB", fontsize=8)
        axs[2 * r, -1].imshow(y, cmap="gray", vmin=0, vmax=1)
        axs[2 * r, -1].set_title(f"Y (clean)\n{G['pair'][i][:14]} k={np.load(path)['k'][i]}", fontsize=8)
        axs[2 * r + 1, -1].axis("off")
    for ax in axs.flat:
        ax.set_xticks([]); ax.set_yticks([])
    axs[1, 0].set_ylabel("|error| (0–0.25)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "val_examples.png", dpi=110)
    print(f"done in {time.time() - t0:.0f}s -> {OUT}", flush=True)

    if not a.no_wandb:
        log_wandb(best, grid, base[:, 0].mean(), n, imgs)


def log_wandb(best, grid, psnr_input, n, imgs):
    """One wandb run per method (group 'classical'). Methods whose run already exists
    (results/classical/wandb_id_<method>.txt) are skipped, so a rerun does not duplicate them."""
    import wandb
    for b in best:
        m = b["method"]
        if (OUT / f"wandb_id_{m}.txt").exists():
            print(f"wandb: classical_{m} already logged, skipping")
            continue
        # wavelet has its own 'method' parameter (BayesShrink/VisuShrink) -> rename to avoid the clash
        params = {(f"{m}_method" if k == "method" else k): v for k, v in b["params"].items()}
        run_ = wandb.init(project="knee-mri-motion-dip", group="classical", job_type="baseline",
                          name=f"classical_{m}", config=dict(method=m, **params,
                                                              tuned_on="val", selection="val PSNR"),
                          dir=str(OUT), reinit="finish_previous")
        run_.summary.update({"val/psnr": b["psnr"], "val/psnr_fg": b["psnr_fg"], "val/ssim": b["ssim"],
                             "val/psnr_input": psnr_input, "val/gain_db": b["gain_db"],
                             "val/slices_improved": b["slices_improved"], "n_val": n})
        run_.log({"val/grid": wandb.Table(dataframe=grid[grid.method == m].drop(columns="params")),
                  "val/examples": [wandb.Image(np.clip(im, 0, 1)) for im in imgs[m]]})
        (OUT / f"wandb_id_{m}.txt").write_text(run_.id)
        run_.finish()


def wandb_only():
    """Log to wandb from the saved results (no grid search)."""
    best = json.loads((OUT / "val_best.json").read_text())
    grid = pd.read_csv(OUT / "val_grid.csv", keep_default_na=False)
    ps = pd.read_csv(OUT / "val_per_slice.csv")
    d = np.load(ROOT / "data/processed/val.npz")
    n = len(ps)
    axes = pair_axes(ROOT / "data/processed/val.npz", n)
    ex = np.linspace(0, n - 1, 4).astype(int)
    imgs = {b["method"]: [np.clip(apply(b["method"], d["x"][i].astype(np.float64), b["params"],
                                        axis_hint=axes[d["pair"][i]]), 0, 1) for i in ex] for b in best}
    log_wandb(best, grid, ps["identity_psnr"].mean(), n, imgs)

if __name__ == "__main__":
    main()
