"""Reference-free measures (2026-11-25): scores that do NOT compare against the clean rescan Y pixel by pixel,
so they are immune to X and Y showing slightly different anatomy. VAL only, no test.

    python scripts/23_reference_free.py [--device cpu|cuda] [--runs m1_reg3p_s0 m2_reg3p_s0 m3_reg3p_s0]
    -> results/reference_free/

Per slice, for each method's output (and for X and Y as references):
    ghost_pct   mean brightness in the AIR around the knee, as % of the mean brightness inside the knee.
                Air = outside the knee mask grown by 8 px, excluding the zero padding added by the 256² crop.
                Air should be black; ghost copies of the knee light it up. Lower = fewer ghosts left.
                (The clean rescan Y also has a little noise there: its value is the realistic target.)
    ghost_band_pct  same, but only the air strip directly above/below and left/right of the knee
                (rows / columns that pass through the knee), where ghost copies repeat.
    sharpness   variance of the Laplacian inside the knee, relative to Y's for the same slice (1 = as much fine
                detail as the clean scan; < 1 smoother/blurrier; > 1 more fine detail than Y, e.g. motion streaks
                or grain). Only meaningful together with the ghost scores.
Statistics over patients (per-patient means): paired Wilcoxon M3 vs M2, M3 vs blur, M2 vs blur.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dipmri.classical import apply as classical_apply  # noqa: E402
from dipmri.models import Restorer  # noqa: E402

OUT = ROOT / "results/reference_free"


@torch.no_grad()
def predict(run, x, dev, batch=32):
    ck = torch.load(ROOT / "runs" / run / "best.pt", map_location=dev, weights_only=False)
    m = Restorer(**ck["cfg"]["model"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).float().unsqueeze(1).to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out.append(m(xb).float().clamp(0, 1)[:, 0].cpu().numpy())
    return np.concatenate(out)


def masks(x, fg):
    real = x != 0                                    # zero padding from the crop is exactly 0 in X (and Y)
    real = ndi.binary_erosion(real, iterations=2)    # stay clear of the padding edge
    air = real & ~ndi.binary_dilation(fg, iterations=8)
    rows, cols = fg.any(1), fg.any(0)
    band = air & (rows[:, None] | cols[None, :])
    return air, band


def lap_var(img, fg):
    return float(ndi.laplace(img)[fg].var()) if fg.sum() > 50 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--runs", nargs="+", default=["m1_reg3p_s0", "m2_reg3p_s0", "m3_reg3p_s0"])
    a = ap.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(16)
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(ROOT / "data/processed/val.npz")
    x, y, fg = d["x"].astype(np.float32), d["y"].astype(np.float32), d["fg"]
    patient = np.array([p.split("_transection")[0] for p in d["pair"]])
    gauss = next(b for b in json.loads((ROOT / "results/classical/val_best.json").read_text())
                 if b["method"] == "gaussian")
    outs = {"input X": x,
            "blur": np.stack([np.clip(classical_apply("gaussian", s.astype(np.float64), gauss["params"]), 0, 1)
                              for s in x]).astype(np.float32)}
    for r in a.runs:
        outs[r.split("_")[0].upper()] = predict(r, x, a.device)
        print("predicted", r, flush=True)
    outs["clean Y"] = y

    mk = [masks(x[i], fg[i]) for i in range(len(x))]
    ylap = np.array([lap_var(y[i].astype(np.float64), fg[i]) for i in range(len(x))])
    rows = []
    for name, o in outs.items():
        for i in range(len(x)):
            air, band = mk[i]
            knee = o[i][fg[i]].mean() if fg[i].any() else np.nan
            rows.append(dict(method=name, patient=patient[i], pair=d["pair"][i], k=d["k"][i],
                             ghost_pct=100 * o[i][air].mean() / knee if air.sum() > 50 else np.nan,
                             ghost_band_pct=100 * o[i][band].mean() / knee if band.sum() > 50 else np.nan,
                             sharpness=lap_var(o[i].astype(np.float64), fg[i]) / ylap[i]))
    ps = pd.DataFrame(rows)
    ps.to_csv(OUT / "per_slice.csv", index=False)
    cols = ["ghost_pct", "ghost_band_pct", "sharpness"]
    order = list(outs)
    overall = ps.groupby("method")[cols].median().loc[order]
    overall.to_csv(OUT / "overall_median.csv")
    pat = ps.groupby(["method", "patient"])[cols].mean()
    tests = []
    for A, B in [("M3", "M2"), ("M3", "blur"), ("M2", "blur"), ("M2", "M1")]:
        if A not in outs or B not in outs:
            continue
        for k in ["ghost_pct", "ghost_band_pct"]:
            va, vb = pat.loc[A][k], pat.loc[B][k].reindex(pat.loc[A].index)
            diff = (vb - va).dropna()  # > 0 = A has fewer ghosts
            tests.append(dict(A=A, B=B, metric=k, median_A=va.median(), median_B=vb.median(),
                              A_fewer_ghosts_by=diff.mean(), patients_A_better=float((diff > 0).mean()),
                              n_patients=len(diff), p_wilcoxon=wilcoxon(diff).pvalue))
    tests = pd.DataFrame(tests); tests.to_csv(OUT / "tests.csv", index=False)
    print("\nMEDIAN over val slices (ghost_* in % of knee brightness; sharpness relative to clean Y)")
    print(overall.round(3).to_string())
    print("\nPer-patient comparisons (A_fewer_ghosts_by > 0 = A leaves less ghosting)")
    print(tests.round(4).to_string(index=False))
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
