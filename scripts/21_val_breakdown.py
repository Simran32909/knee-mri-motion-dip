"""Validation breakdown (2026-11-25): where do the methods differ, beyond the average PSNR?  VAL only, no test.

    CUDA_VISIBLE_DEVICES=0 python scripts/21_val_breakdown.py [--runs m1_reg3p_s0 m2_reg3p_s0 m3_reg3p_s0]
    -> results/val_breakdown/

Methods: input X (do nothing), best classical filter (Gaussian sigma from results/classical/val_best.json),
and each run's best.pt. Per slice (prediction clipped to [0,1], same as training val):
    psnr        full image                         (higher = better)
    psnr_knee   inside the knee mask (fg)          (higher = better)
    psnr_bg     background = outside the knee mask dilated by 8 px: where ghost copies land (higher = better)
    ssim        Gaussian 11/1.5                    (higher = better)
    hfen        ||LoG(pred) - LoG(Y)|| / ||LoG(Y)||, LoG sigma 1.5: error in edges / fine structure (lower = better)
    gmsd        gradient-magnitude similarity deviation (Xue et al. 2014): edge-map disagreement (lower = better)
Severity = input NRMSE ||X - Y|| / ||Y||, split into terciles (mild / moderate / severe) on val.
Statistics over PATIENTS (slices of one patient are not independent): per-patient mean, paired Wilcoxon
M3 vs M2 (and M3 vs M1 if present), share of patients where M3 is better.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dipmri.classical import apply as classical_apply  # noqa: E402
from dipmri.metrics import psnr, ssim  # noqa: E402
from dipmri.models import Restorer  # noqa: E402

OUT = ROOT / "results/val_breakdown"
HIGHER = {"psnr": True, "psnr_knee": True, "psnr_bg": True, "ssim": True, "hfen": False, "gmsd": False}


def log_kernel(sigma=1.5, device=None):
    r = int(np.ceil(4 * sigma)); t = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(t, t, indexing="ij"); r2 = xx ** 2 + yy ** 2
    k = (r2 - 2 * sigma ** 2) / sigma ** 4 * torch.exp(-r2 / (2 * sigma ** 2))
    return (k - k.mean()).view(1, 1, *k.shape)


def metrics(p, y, fg, bg, logk):
    out = dict(psnr=psnr(p, y), psnr_knee=psnr(p, y, mask=fg), psnr_bg=psnr(p, y, mask=bg), ssim=ssim(p, y))
    pad = logk.shape[-1] // 2
    lp = F.conv2d(F.pad(p, (pad,) * 4, mode="reflect"), logk)
    ly = F.conv2d(F.pad(y, (pad,) * 4, mode="reflect"), logk)
    out["hfen"] = (lp - ly).flatten(1).norm(dim=1) / ly.flatten(1).norm(dim=1).clamp_min(1e-8)
    pw = torch.tensor([[1., 0., -1.]] * 3, device=p.device) / 3
    w = torch.stack([pw, pw.T]).unsqueeze(1)
    gm = lambda t: F.conv2d(F.pad(t, (1,) * 4, mode="replicate"), w).norm(dim=1)
    gp, gy = gm(p), gm(y)
    c = 0.0026  # 170 / 255², the original constant for [0, 1] images
    out["gmsd"] = ((2 * gp * gy + c) / (gp ** 2 + gy ** 2 + c)).flatten(1).std(dim=1)
    return {k: v.float().cpu().numpy() for k, v in out.items()}


@torch.no_grad()
def predict(run, x, batch=64):
    ck = torch.load(ROOT / "runs" / run / "best.pt", map_location=x.device, weights_only=False)
    m = Restorer(**ck["cfg"]["model"]).to(x.device)
    m.load_state_dict(ck["model"]); m.eval()
    outs = []
    for i in range(0, len(x), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs.append(m(x[i:i + batch]).float().clamp(0, 1))
    return torch.cat(outs), ck["it"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["m1_reg3p_s0", "m2_reg3p_s0", "m3_reg3p_s0"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    d = np.load(ROOT / "data/processed/val.npz")
    x = torch.from_numpy(d["x"]).float().unsqueeze(1).to(dev)
    y = torch.from_numpy(d["y"]).float().unsqueeze(1).to(dev)
    fgn = d["fg"]
    bgn = np.stack([~ndi.binary_dilation(f, iterations=8) for f in fgn])
    fg = torch.from_numpy(fgn).unsqueeze(1).to(dev); bg = torch.from_numpy(bgn).unsqueeze(1).to(dev)
    pair = d["pair"]; patient = np.array([p.split("_transection")[0] for p in pair])
    logk = log_kernel(device=dev)

    sev = ((x - y).flatten(1).norm(dim=1) / y.flatten(1).norm(dim=1)).cpu().numpy()
    q = np.quantile(sev, [1 / 3, 2 / 3])
    tercile = np.where(sev <= q[0], "mild", np.where(sev <= q[1], "moderate", "severe"))

    gauss = next(b for b in json.loads((ROOT / "results/classical/val_best.json").read_text())
                 if b["method"] == "gaussian")
    blur = torch.from_numpy(np.stack([np.clip(classical_apply("gaussian", xi.astype(np.float64),
                                                              gauss["params"]), 0, 1)
                                      for xi in d["x"]])).float().unsqueeze(1).to(dev)
    preds = {"input": x, f"blur (sigma {gauss['params']['sigma']})": blur}
    names = {}
    for r in a.runs:
        if not (ROOT / "runs" / r / "best.pt").exists():
            print(f"skip {r}: no best.pt"); continue
        p, it = predict(r, x)
        label = r.split("_")[0].upper()
        preds[label] = p; names[label] = f"{r} (best @ it {it})"
    print("methods:", list(preds), names, flush=True)

    rows = []
    for mth, p in preds.items():
        ms = {k: np.concatenate([metrics(p[i:i + 128], y[i:i + 128], fg[i:i + 128], bg[i:i + 128], logk)[k]
                                 for i in range(0, len(p), 128)]) for k in HIGHER}
        rows.append(pd.DataFrame(dict(method=mth, pair=pair, patient=patient, k=d["k"], severity=sev,
                                      tercile=tercile, **ms)))
    ps = pd.concat(rows, ignore_index=True)
    ps.to_csv(OUT / "per_slice.csv", index=False)

    order = list(preds)
    pat = ps.groupby(["method", "patient"])[list(HIGHER)].mean()
    overall = ps.groupby("method")[list(HIGHER)].mean().loc[order]
    byt = ps.groupby(["tercile", "method"])[list(HIGHER)].mean().unstack(0).swaplevel(axis=1)
    byt = byt.reindex(columns=pd.MultiIndex.from_product([["mild", "moderate", "severe"], list(HIGHER)])).loc[order]
    overall.to_csv(OUT / "overall.csv"); byt.to_csv(OUT / "by_severity.csv")

    tests = []
    pairs_ = [("M3", "M2"), ("M3", "M1"), ("M2", "M1"), ("M3", order[1])]
    for t_ in ["all", "mild", "moderate", "severe"]:
        sub = ps if t_ == "all" else ps[ps.tercile == t_]
        pm = sub.groupby(["method", "patient"])[list(HIGHER)].mean()
        for A, B in pairs_:
            if A not in preds or B not in preds:
                continue
            for k, hi in HIGHER.items():
                va, vb = pm.loc[A][k], pm.loc[B][k].reindex(pm.loc[A].index)
                diff = (va - vb) if hi else (vb - va)  # >0 = A better
                p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
                tests.append(dict(subset=t_, A=A, B=B, metric=k, mean_A=va.mean(), mean_B=vb.mean(),
                                  A_better_by=diff.mean(), patients_A_better=float((diff > 0).mean()),
                                  n_patients=len(diff), p_wilcoxon=p))
    tests = pd.DataFrame(tests); tests.to_csv(OUT / "tests.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nOVERALL (slice mean)\n", overall.round(4).to_string())
    print("\nBY SEVERITY (terciles of input NRMSE; cut points", np.round(q, 3), ")")
    for t_ in ["mild", "moderate", "severe"]:
        print(f"-- {t_}\n", byt[t_].round(4).to_string())
    print("\nM3 vs M2 (per patient; A_better_by > 0 means M3 better)")
    print(tests[(tests.A == "M3") & (tests.B == "M2")][["subset", "metric", "A_better_by", "patients_A_better",
                                                         "p_wilcoxon"]].round(4).to_string(index=False))

    # figure 1: gain over input by severity, per metric
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, k in zip(axs, ["psnr", "psnr_knee", "psnr_bg", "hfen"]):
        for mth in order[1:]:
            v = [byt.loc[mth, (t_, k)] - byt.loc["input", (t_, k)] for t_ in ["mild", "moderate", "severe"]]
            ax.plot(["mild", "moderate", "severe"], v if HIGHER[k] else [-u for u in v], marker="o", label=mth)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(f"{k}: improvement over input" + ("" if HIGHER[k] else " (error reduction)"), fontsize=9)
    axs[0].set_ylabel("dB / units"); axs[-1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "by_severity.png", dpi=110)

    # figure 2: 4 most severe val slices (one per patient): X | blur | M2 | M3 | Y | |M3 - M2| x10
    show = [m for m in ["input", order[1], "M1", "M2", "M3"] if m in preds]
    s_idx = []
    for i in np.argsort(-sev):
        if patient[i] not in {patient[j] for j in s_idx}:
            s_idx.append(i)
        if len(s_idx) == 4:
            break
    cols = show + ["Y"] + (["|M3−M2|×10"] if "M3" in preds and "M2" in preds else [])
    fig, axs = plt.subplots(len(s_idx), len(cols), figsize=(2.3 * len(cols), 2.5 * len(s_idx)))
    for r, i in enumerate(s_idx):
        for c, col in enumerate(cols):
            ax = axs[r, c]
            if col == "Y":
                ax.imshow(y[i, 0].cpu(), cmap="gray", vmin=0, vmax=1); ax.set_title(f"Y  {pair[i][:12]} k={d['k'][i]}", fontsize=7)
            elif col.startswith("|M3"):
                ax.imshow(((preds["M3"][i, 0] - preds["M2"][i, 0]).abs() * 10).clamp(0, 1).cpu(), cmap="magma", vmin=0, vmax=1)
                ax.set_title(col, fontsize=8)
            else:
                ax.imshow(preds[col][i, 0].cpu(), cmap="gray", vmin=0, vmax=1)
                ax.set_title(f"{col}\n{psnr(preds[col][i:i+1], y[i:i+1]).item():.2f} dB", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(OUT / "severe_examples.png", dpi=110)
    (OUT / "runs.json").write_text(json.dumps(names, indent=2))
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
