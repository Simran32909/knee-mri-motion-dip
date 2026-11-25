"""Phase 5b small-data test, report (CPU): reads results/small_data/per_slice.csv (scripts/24_small_data_eval.py),
writes results/small_data/{m3_vs_m2.csv, wilcoxon.csv, by_severity.csv, data_size.png, summary.json}.

Criterion (fixed before the runs): "M3 helps" = mean over 3 seeds of val PSNR(M3) - PSNR(M2) >= +0.1 dB AND M3
ahead in all 3 seed pairs. Per-patient paired Wilcoxon as support (slices of one patient are not independent):
per patient, mean over its slices and over the 3 seeds of PSNR(M3) - PSNR(M2).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dipmri.data import ROOT  # noqa: E402

OUT = ROOT / "results/small_data"
df = pd.read_csv(OUT / "per_slice.csv")
FR = {"small10": "small10_m{m}_s{s}", "small25": "small25_m{m}_s{s}"}
METRICS = ["psnr", "psnr_fg", "ssim"]
sl = lambda model: df[df.model == model].reset_index(drop=True)

# 1. per-seed M3 - M2 and criterion
rows, verdict = [], {}
for reg, pat in FR.items():
    for s in range(3):
        a, b = sl(pat.format(m=3, s=s)), sl(pat.format(m=2, s=s))
        rows.append(dict(regime=reg, seed=s, **{f"M2_{k}": b[k].mean() for k in METRICS},
                         **{f"M3_{k}": a[k].mean() for k in METRICS},
                         **{f"diff_{k}": a[k].mean() - b[k].mean() for k in METRICS}))
tab = pd.DataFrame(rows)
for reg, g in tab.groupby("regime", sort=False):
    d = g.diff_psnr.values
    verdict[reg] = dict(mean_diff_db=float(d.mean()), per_seed=[round(float(v), 4) for v in d],
                        m3_ahead_all_seeds=bool((d > 0).all()), criterion_met=bool(d.mean() >= 0.1 and (d > 0).all()))
tab.to_csv(OUT / "m3_vs_m2.csv", index=False)

# 2. per-patient Wilcoxon (seed-averaged)
wrows = []
for reg, pat in FR.items():
    for k in METRICS:
        dd = np.mean([(sl(pat.format(m=3, s=s))[k] - sl(pat.format(m=2, s=s))[k]).values for s in range(3)], 0)
        pp = pd.Series(dd).groupby(sl("input").patient).mean()
        wrows.append(dict(regime=reg, metric=k, mean_patient_diff=pp.mean(), patients_m3_better=(pp > 0).mean(),
                          n_patients=len(pp), p_wilcoxon=wilcoxon(pp).pvalue))
wil = pd.DataFrame(wrows)
wil.to_csv(OUT / "wilcoxon.csv", index=False)

# 3. M3 - M2 by severity tercile (input PSNR; seed-averaged)
inp = sl("input").psnr
terc = pd.qcut(-inp, 3, labels=["mild", "moderate", "severe"])  # low input PSNR = severe
srows = []
for reg, pat in FR.items():
    dd = np.mean([(sl(pat.format(m=3, s=s)).psnr - sl(pat.format(m=2, s=s)).psnr).values for s in range(3)], 0)
    for t in ["mild", "moderate", "severe"]:
        srows.append(dict(regime=reg, severity=t, n_slices=int((terc == t).sum()), input_psnr=inp[terc == t].mean(),
                          m3_minus_m2_db=dd[terc == t].mean()))
sev = pd.DataFrame(srows)
sev.to_csv(OUT / "by_severity.csv", index=False)

# 4. data-size curve
fig, ax = plt.subplots(figsize=(6, 4))
curve = {}
for m, c in ((2, "C0"), (3, "C1")):
    xs, means = [], []
    for f, pat in ((10, FR["small10"]), (25, FR["small25"])):
        v = [sl(pat.format(m=m, s=s)).psnr.mean() for s in range(3)]
        ax.scatter([f] * 3, v, color=c, alpha=.5, s=18); xs.append(f); means.append(np.mean(v))
    full = sl(f"m{m}_reg3p_s0").psnr.mean()
    ax.scatter([100], [full], color=c, alpha=.5, s=18); xs.append(100); means.append(full)
    ax.plot(xs, means, "-o", color=c, label=f"M{m} ({'X only' if m == 2 else 'X + hints'})")
    curve[f"M{m}"] = dict(zip(["10%", "25%", "100%"], [round(float(v), 4) for v in means]))
for lab, v, ls in (("Gaussian blur", sl("blur_gauss0.6").psnr.mean(), "--"), ("do nothing", inp.mean(), ":")):
    ax.axhline(v, color="gray", ls=ls, lw=1); ax.text(101, v, lab, fontsize=8, va="center")
ax.set_xscale("log"); ax.set_xticks([10, 25, 100]); ax.set_xticklabels(["10%", "25%", "100%"])
ax.set_xlabel("share of training patients"); ax.set_ylabel("val PSNR (dB)")
ax.set_title("More data helps a little; hints never do\n(dots: seeds; 100% = seed 0 only)", fontsize=10)
ax.legend(fontsize=8, loc="center right"); plt.tight_layout(); plt.savefig(OUT / "data_size.png", dpi=130)

summary = dict(criterion="mean M3-M2 val PSNR over 3 seeds >= +0.1 dB AND M3 ahead in all 3 seeds",
               verdict=verdict, data_size_curve=curve,
               wilcoxon_psnr=wil[wil.metric == "psnr"].set_index("regime").round(4).to_dict("index"))
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
pd.set_option("display.width", 200)
print(json.dumps(verdict, indent=1)); print(wil.round(4).to_string(index=False)); print(sev.round(3).to_string(index=False))
print(curve)
