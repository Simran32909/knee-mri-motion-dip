"""Redraw the test 'gain over input' figure with the networks averaged over 3 seeds (CPU, no model runs).

Reads already-computed per-slice test scores only (no new test evaluation):
  - results/test/per_slice.csv        -> input + 7 classical filters (Phase 6)
  - results/extra/test/per_slice.csv  -> "M{1,2,3} mean3" = per-slice metrics averaged over seeds 0-2
Same layout, patient averaging and bootstrap as scripts/40_evaluate.py (which drew the seed-0 version).
Outputs: results/test/methods_ci_3seed.png, results/test/gain_over_input_3seed.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "test"
CLASSICAL = ["median", "wavelet", "non-local means", "one-axis low-pass", "Wiener", "Butterworth", "Gaussian blur"]
NETS = ["M1", "M2", "M3"]
COLS = ["psnr", "psnr_knee", "psnr_bg"]


def boot_ci(v, n=2000, seed=0):  # identical to scripts/40_evaluate.py
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    rs = np.random.RandomState(seed)
    m = np.array([v[rs.randint(0, len(v), len(v))].mean() for _ in range(n)])
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    p6 = pd.read_csv(OUT / "per_slice.csv")
    ex = pd.read_csv(ROOT / "results" / "extra" / "test" / "per_slice.csv")
    a = p6[p6.method.isin(["input"] + CLASSICAL)][["method", "pair", "patient", "k"] + COLS]
    b = ex[ex.method.isin([f"{m} mean3" for m in NETS])][["method", "pair", "patient", "k"] + COLS]
    b = b.assign(method=b.method.str.replace(" mean3", "", regex=False))
    ps = pd.concat([a, b], ignore_index=True)
    # sanity: every method scored on the same slices
    n = ps.groupby("method").size()
    assert (n == n["input"]).all(), n
    # sanity: the extra-eval input rows match Phase 6 input rows
    ei = ex[ex.method == "input"].set_index(["pair", "k"])["psnr"]
    pi = p6[p6.method == "input"].set_index(["pair", "k"])["psnr"].reindex(ei.index)
    assert np.abs(ei - pi).max() < 1e-4

    pat = ps.groupby(["method", "patient"])[COLS].mean()
    main_m = CLASSICAL + NETS
    npat = ps.patient.nunique()
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    rows = []
    for ax, k_, ttl in [(axs[0], "psnr", "full image"), (axs[1], "psnr_knee", "inside the knee"),
                        (axs[2], "psnr_bg", "background")]:
        for j, m in enumerate(main_m):
            mean, lo, hi = boot_ci(pat.loc[m][k_] - pat.loc["input"][k_].reindex(pat.loc[m].index))
            rows.append(dict(method=m, metric=k_, gain_over_input=mean, ci_lo=lo, ci_hi=hi,
                             networks="mean of seeds 0-2" if m in NETS else ""))
            c = "#00b894" if m == "M3" else ("#257de0" if m in NETS else "#f47230")
            ax.errorbar(mean, j, xerr=[[mean - lo], [hi - mean]], fmt="o", ms=7, capsize=3, color=c)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_title(f"PSNR gain over input, {ttl} (dB)", loc="left", fontsize=10); ax.grid(axis="x", color="#eeeeee")
    axs[0].set_yticks(range(len(main_m)), [m + (" (3 seeds)" if m in NETS else "") for m in main_m])
    pd.DataFrame(rows).to_csv(OUT / "gain_over_input_3seed.csv", index=False)
    fig.suptitle(f"Test set ({npat} patients): improvement over doing nothing, mean over patients with 95% bootstrap CI"
                 " (networks: mean of 3 seeds)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "methods_ci_3seed.png", dpi=130); plt.close(fig)
    print(pd.DataFrame(rows).pivot(index="method", columns="metric", values="gain_over_input").loc[main_m].round(3))


if __name__ == "__main__":
    main()
