"""Summary figures for docs/PROGRESS.md (val only; reads existing run/result files, CPU, seconds).

Outputs docs/figures/{method_comparison,training_curves,ablations,background_vs_knee}.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS, RES, OUT = ROOT / "runs", ROOT / "results", ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, VIOLET, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold"})


def best(run):
    return json.loads((RUNS / run / "summary.json").read_text())["best"]["psnr"]


# ---------- 1. every method on val
cl = pd.read_csv(RES / "classical" / "val_best.csv")
rows = [("do nothing (input)", cl.loc[cl.method == "identity", "psnr"].item(), GRAY)]
for _, r in cl[cl.method != "identity"].iterrows():
    rows.append((f"{r.label}", r.psnr, ORANGE))
rows += [("M1 U-Net (direct)", best("m1_reg3p_s0"), BLUE), ("M2 residual U-Net", best("m2_reg3p_s0"), BLUE),
         ("M3 FG-ResUNet (+15 hints)", best("m3_reg3p_s0"), AQUA)]
rows.sort(key=lambda t: t[1])
fig, ax = plt.subplots(figsize=(8, 4.6))
y = range(len(rows))
ax.barh(y, [r[1] - 29.5 for r in rows], left=29.5, color=[r[2] for r in rows], height=0.6)
for i, (lab, v, _) in enumerate(rows):
    ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=9, color=INK)
ax.set_yticks(list(y), [r[0] for r in rows])
ax.set_xlim(29.5, 31.6)
ax.set_xlabel("validation PSNR, full image (dB) — higher is better")
ax.set_title("All methods on validation (1,199 slices, 47 patients)", loc="left")
ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=GRAY, label="no correction"), Patch(color=ORANGE, label="classical filter"),
                   Patch(color=BLUE, label="network, image only"), Patch(color=AQUA, label="network + DIP hints")],
          loc="lower right", frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "method_comparison.png", dpi=150); plt.close(fig)

# ---------- 2. training curves: original 60k setup vs setup B
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for run, lab, c in [("m1_s0", "M1", BLUE), ("m2_s0", "M2", ORANGE)]:
    v = pd.read_csv(RUNS / run / "val.csv")
    axs[0].plot(v.it / 1000, v.psnr, color=c, lw=2, label=lab, marker="o", ms=3)
axs[0].set_title("Original setup: transverse only, 60k steps", loc="left")
for run, lab, c in [("m1_reg3p_s0", "M1", BLUE), ("m2_reg3p_s0", "M2", ORANGE), ("m3_reg3p_s0", "M3", AQUA),
                    ("m2_reg_s0", "M2, regularised, transverse only", GRAY)]:
    v = pd.read_csv(RUNS / run / "val.csv")
    axs[1].plot(v.it / 1000, v.psnr, color=c, lw=2, label=lab, marker="o", ms=4,
                ls="--" if c == GRAY else "-")
axs[1].set_title("Setup B: regularised + 3 planes, 10k steps", loc="left")
for a in axs:
    a.axhline(30.89, color=ORANGE, lw=1, ls=":"); a.axhline(29.97, color=GRAY, lw=1, ls=":")
    a.set_xlabel("training step (thousands)"); a.grid(color="#eeeeee"); a.legend(frameon=False, fontsize=9)
axs[0].text(59, 30.91, "best classical filter 30.89", ha="right", va="bottom", fontsize=8, color=INK2)
axs[0].text(59, 29.99, "input 29.97", ha="right", va="bottom", fontsize=8, color=INK2)
axs[0].set_ylabel("validation PSNR (dB)")
fig.tight_layout(); fig.savefig(OUT / "training_curves.png", dpi=150); plt.close(fig)

# ---------- 3. ablations and controls
ab = [("M2 (no hints)", "m2_reg3p_s0"), ("M3: G+H+D", "m3_reg3p_s0"), ("G only", "abl_G_3p"), ("H only", "abl_H_3p"),
      ("D only", "abl_D_3p"), ("G+H", "abl_GH_3p"), ("G+D", "abl_GD_3p"), ("H+D", "abl_HD_3p"),
      ("15 random filters", "ctrl_random_3p"), ("15 learnable filters", "ctrl_learnstem_3p")]
vals = [(l, best(r)) for l, r in ab]
ref = vals[0][1]
fig, ax = plt.subplots(figsize=(8, 4))
for i, (l, v) in enumerate(vals):
    c = GRAY if i == 0 else (AQUA if i == 1 else (VIOLET if "filters" in l else BLUE))
    ax.plot([0, v - ref], [i, i], color="#dddddd", lw=1)
    ax.plot(v - ref, i, "o", color=c, ms=9)
    ax.text(v - ref + (0.006 if v >= ref else -0.006), i, f"{v - ref:+.3f}", va="center",
            ha="left" if v >= ref else "right", fontsize=9, color=INK)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(range(len(vals)), [l for l, _ in vals]); ax.invert_yaxis()
ax.set_xlim(-0.13, 0.05)
ax.set_xlabel(f"difference from M2 in validation PSNR (dB); M2 = {ref:.2f} dB. One seed each.")
ax.set_title("Ablations and controls: no input combination beats M2", loc="left")
fig.tight_layout(); fig.savefig(OUT / "ablations.png", dpi=150); plt.close(fig)

# ---------- 4. where the gain is: background vs inside the knee
ov = pd.read_csv(RES / "val_breakdown" / "overall.csv").set_index("method")
names = ["input", "blur (sigma 0.6)", "M1", "M2", "M3"]
labels = ["input", "blur σ0.6", "M1", "M2", "M3"]
cols = [GRAY, ORANGE, BLUE, BLUE, AQUA]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for a, col, title in [(axs[0], "psnr_knee", "Inside the knee"), (axs[1], "psnr_bg", "Background (air around the knee)")]:
    v = ov.loc[names, col].values
    lo = v.min() - 1
    a.bar(range(5), v - lo, bottom=lo, color=cols, width=0.6)
    for i, x in enumerate(v):
        a.text(i, x + 0.08, f"{x:.2f}", ha="center", fontsize=9, color=INK)
    a.set_xticks(range(5), labels); a.set_title(title, loc="left"); a.set_ylabel("val PSNR (dB)")
    a.grid(axis="y", color="#eeeeee"); a.set_axisbelow(True)
fig.suptitle("Networks win mostly by cleaning the background; inside the knee they barely beat a blur",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "background_vs_knee.png", dpi=150); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
