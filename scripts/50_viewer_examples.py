"""Precompute example images for the viewer's "Visual explainers" page (CPU only, VAL only, no training).

For a handful of val slices (chosen by a fixed rule: evenly spread from mildest to most severe input error,
plus the val pair with the worst X/Y match), computes:
  - the 7 classical filters at their val-best settings (results/classical/val_best.json)
  - M1, M2, M3 predictions from the seed-0 setup-B checkpoints (runs/m{1,2,3}_reg3p_s0/best.pt), on CPU
  - M3's 8 stripe-detector hint images (D block, before standardisation)
  - the clean scan's neighbouring slices (k-1, k+1) when they are in val.npz
Output: results/viewer_examples/examples.npz + examples.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dipmri import classical  # noqa: E402
from dipmri.models import Restorer  # noqa: E402

OUT = ROOT / "results" / "viewer_examples"
METHODS = ["gaussian", "median", "wiener", "butterworth", "directional", "wavelet", "nlm"]


def psnr(a, b):
    return float(10 * np.log10(1 / max(((np.clip(a, 0, 1) - b) ** 2).mean(), 1e-12)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(ROOT / "data" / "processed" / "val.npz")
    x, y, knee, kk, pair = d["x"].astype(np.float32), d["y"].astype(np.float32), d["knee"], d["k"], d["pair"]
    err = np.sqrt(((x - y) ** 2).mean((1, 2)))
    cover = knee.mean((1, 2))
    best = {r["method"]: r for r in json.load(open(ROOT / "results" / "classical" / "val_best.json"))}

    # fixed selection rule: one slice from each of 6 severity sextiles (the slice with the largest knee
    # in that sextile), plus the largest-knee slice of the val pair with the lowest NCC after alignment
    order = np.argsort(err)
    idx = []
    for chunk in np.array_split(order, 6):  # skip pairs already used, so every example is a different scan
        chunk = np.array([c for c in chunk if pair[c] not in set(pair[idx])])
        idx.append(int(chunk[np.argmax(cover[chunk])]))
    man = pd.read_csv(ROOT / "data" / "processed" / "manifest.csv")
    vp = man[(man.set == "val") & man.kept & ~man.pair.isin(set(pair[idx]))].sort_values("ncc_after")
    worst = vp.pair.iloc[0]
    w = np.where(pair == worst)[0]
    idx.append(int(w[np.argmax(cover[w])]))
    labels = [f"severity group {i + 1} of 6" for i in range(6)] + ["worst-matching val pair"]

    models = {}
    for m in ["m1", "m2", "m3"]:
        ck = torch.load(ROOT / "runs" / f"{m}_reg3p_s0" / "best.pt", map_location="cpu", weights_only=False)
        net = Restorer(**ck["cfg"]["model"]); net.load_state_dict(ck["model"]); net.eval()
        models[m.upper()] = net

    out = dict(x=x[idx], y=y[idx], knee=knee[idx], k=kk[idx], pair=pair[idx])
    preds = {}
    for name in METHODS:
        p = best[name]["params"]
        rows = []
        for i in idx:
            hint = classical.hf_axis(x[i]) if name == "directional" else None
            rows.append(np.clip(classical.apply(name, x[i].astype(np.float64), p, axis_hint=hint), 0, 1))
        preds[name] = np.stack(rows).astype(np.float32)
    with torch.no_grad():
        xt = torch.from_numpy(x[idx])[:, None]
        for name, net in models.items():
            preds[name] = net(xt)[:, 0].clamp(0, 1).numpy()
        D = models["M3"].feats.D(xt).numpy()  # (n, 8, H, W) raw stripe-detector strengths
    for k_, v in preds.items():
        out[f"pred_{k_}"] = v
    out["D"] = D.astype(np.float32)

    # neighbouring clean slices (same pair, k-1 / k+1) if kept in val
    nb = np.zeros((len(idx), 2, 256, 256), np.float32); has = np.zeros((len(idx), 2), bool)
    for j, i in enumerate(idx):
        for s, dk in enumerate([-1, 1]):
            m = np.where((pair == pair[i]) & (kk == kk[i] + dk))[0]
            if len(m):
                nb[j, s] = y[m[0]]; has[j, s] = True
    out["y_nb"], out["has_nb"] = nb, has
    np.savez_compressed(OUT / "examples.npz", **out)

    meta = dict(labels=labels, methods=METHODS,
                method_info={k_: dict(label=best[k_]["label"], setting=best[k_]["setting"]) for k_ in METHODS},
                gabor=[dict(freq=f, theta=t) for f, t in models["M3"].feats.gabor_meta],
                ncc_after={p_: float(man.set_index("pair").loc[p_, "ncc_after"]) for p_ in set(pair[idx])},
                psnr={k_: [psnr(v[j], y[i]) for j, i in enumerate(idx)] for k_, v in [("input", x[idx])] + list(preds.items())})
    json.dump(meta, open(OUT / "examples.json", "w"), indent=1)
    for j, i in enumerate(idx):
        print(labels[j], pair[i], int(kk[i]), " ".join(f"{k_}={meta['psnr'][k_][j]:.2f}" for k_ in meta["psnr"]))


if __name__ == "__main__":
    main()
