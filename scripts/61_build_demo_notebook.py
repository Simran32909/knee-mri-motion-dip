"""Write notebooks/demo.ipynb (cells only; execute with
`jupyter nbconvert --execute` or scripts/62_run_demo_notebook.py)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md(r"""# Frequency-guided motion artifact reduction in knee MRI — project demo

**Question.** Do hand-made frequency "hints" (edge maps, multi-scale detail levels, directional stripe filters)
help a small residual network remove *real* patient-motion artifacts from knee MRI?

**Data.** KMAR-50K (Wang & Shi, Mendeley Data v6, CC BY 4.0): pairs of the *same* knee scanned twice, once with
motion artifacts (**X**, input) and once re-scanned without (**Y**, target). We use PD-weighted fat-suppressed
transverse slices. This notebook runs on a **real sample** shipped with the repo (`demo/sample_test_slices.npz`:
80 slices from the held-out 2023 test cohort, preprocessed exactly as in training — 0.7 mm pixels, 256×256,
intensities in [0, 1]).

**Methods compared**

| name | what it does |
|---|---|
| input | do nothing (score of the corrupted scan itself) |
| Gaussian blur σ 0.6 | best classical filter (chosen on validation out of 7 filters) |
| **M1** U-Net | predicts the clean image directly |
| **M2** residual U-Net | predicts only the correction: Ŷ = X + ΔX |
| **M3** FG-ResUNet | M2 + 15 hint channels computed from X: G (3 edge maps), H (4 Laplacian-pyramid levels), D (8 Gabor stripe filters) |

All three networks share the same U-Net (9.4 M parameters), data, augmentation and 10k-iteration budget — only the
input differs. Weights in `weights/` are the seed-0 checkpoints picked on validation.

**Answer in one line.** The networks beat the best filter by ≈0.3 dB on the test set — mostly by cleaning ghosts out
of the background air — but the frequency hints do **not** help: M3 is slightly *worse* than M2 (−0.036 dB, p = 0.01).

Runs on CPU in about a minute; uses a GPU if one is available."""))

cells.append(code(r"""import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from IPython.display import Image, display

ROOT = Path.cwd().resolve()
if not (ROOT / "dipmri").exists():
    ROOT = ROOT.parent  # notebook started from notebooks/
sys.path.insert(0, str(ROOT))

from dipmri.classical import apply as classical_apply
from dipmri.metrics import psnr, ssim
from dipmri.models import Restorer, n_params

dev = "cuda" if torch.cuda.is_available() else "cpu"
pd.set_option("display.precision", 3)
print("repo:", ROOT, "| device:", dev, "| torch", torch.__version__)"""))

cells.append(md(r"""## 1. The real data

Each row: one slice. **X** = motion-corrupted scan, **Y** = clean re-scan, **|X − Y|** = what has to be removed.
Motion shows up as *ghosts* — faint shifted copies of the knee repeated across the image, including the air around
it. "Severity" = ‖X − Y‖ / ‖Y‖; the tercile cut points were fixed on the validation set."""))

cells.append(code(r"""d = np.load(ROOT / "demo/sample_test_slices.npz")
X, Y, KNEE = d["x"].astype(np.float32), d["y"].astype(np.float32), d["knee"]
pair, k, sev, terc, panel = d["pair"], d["k"], d["severity"], d["tercile"], d["in_panel"]
patient = np.array(["_".join(p.split("_")[:2]) for p in pair])
print(f"{len(X)} slices of {len(set(pair))} scans / {len(set(patient))} patients;",
      "terciles:", pd.Series(terc).value_counts().to_dict())

show = [int(np.flatnonzero(panel & (terc == t))[0]) for t in ("mild", "moderate", "severe")]
fig, ax = plt.subplots(3, 3, figsize=(9, 9))
for r, i in enumerate(show):
    for c, (img, ttl) in enumerate([(X[i], "X (corrupted)"), (Y[i], "Y (clean re-scan)"), (np.abs(X[i] - Y[i]), "|X - Y|")]):
        ax[r, c].imshow(img, cmap="gray", vmin=0, vmax=1 if c < 2 else 0.3)
        ax[r, c].set_title(f"{ttl}\n{pair[i]} k={k[i]}, {terc[i]} ({sev[i]:.2f})" if c == 0 else ttl, fontsize=8)
        ax[r, c].axis("off")
plt.tight_layout(); plt.show()"""))

cells.append(md(r"""## 2. What M3's frequency hints look like

M3 gets the slice plus 15 maps computed from it with fixed (not learned) filters:
**G** = Sobel edges (x, y, magnitude), **H** = Laplacian-pyramid detail bands (fine → coarse) + low-pass,
**D** = Gabor responses at 4 orientations × 2 scales (stripe detectors — motion ghosts are stripe-like)."""))

cells.append(code(r"""def load(name):
    ck = torch.load(ROOT / f"weights/{name}.pt", map_location=dev, weights_only=False)
    m = Restorer(**ck["cfg"]["model"]).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    return m, ck

nets = {}
for lab, name in [("M1", "m1_s0"), ("M2", "m2_s0"), ("M3", "m3_s0")]:
    nets[lab], ck = load(name)
    print(f"{lab}: inputs={ck['cfg']['model']['inputs'] or ['X']}, residual={ck['cfg']['model']['residual']},",
          f"{n_params(nets[lab]) / 1e6:.2f} M params, checkpoint from iteration {ck['it']} (best on validation)")

i = show[2]
with torch.no_grad():
    hints = nets["M3"].feats(torch.from_numpy(X[i:i + 1, None]).to(dev))[0].float().cpu().numpy()
names = ["G: d/dx", "G: d/dy", "G: |grad|", "H: fine", "H: mid", "H: coarse", "H: low-pass"] + \
        [f"D: {a}°, {s}" for s in ("wide", "narrow") for a in (0, 45, 90, 135)]
fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
ax[0, 0].imshow(X[i], cmap="gray", vmin=0, vmax=1); ax[0, 0].set_title("X", fontsize=8)
for j, a in enumerate(ax.flat[1:]):
    a.imshow(hints[j], cmap="gray"); a.set_title(names[j], fontsize=8)
for a in ax.flat: a.axis("off")
plt.tight_layout(); plt.show()"""))

cells.append(md(r"""## 3. Run every method on the real sample

Classical filter settings come from `results/classical/val_best.json` (tuned on validation only). Network outputs
are clipped to [0, 1], as in the final evaluation."""))

cells.append(code(r"""best = {b["method"]: b for b in json.loads((ROOT / "results/classical/val_best.json").read_text())}
print("Gaussian blur (val-best):", best["gaussian"]["setting"])

preds = {"input": X,
         "Gaussian blur": np.stack([np.clip(classical_apply("gaussian", x.astype(np.float64), best["gaussian"]["params"]), 0, 1)
                                    for x in X]).astype(np.float32)}
xt = torch.from_numpy(X[:, None]).to(dev)
for lab, m in nets.items():
    t0 = time.time()
    with torch.no_grad():
        preds[lab] = torch.cat([m(xt[j:j + 16]).clamp(0, 1) for j in range(0, len(xt), 16)])[:, 0].cpu().numpy()
    print(f"{lab}: {len(X)} slices in {time.time() - t0:.1f} s")"""))

cells.append(md(r"""## 4. Scores on the sample

- **PSNR** (dB, higher = closer to the clean re-scan) on the full image, **inside the knee** (knee mask), and in the
  **background** (everything more than 8 px outside the knee — where ghosts sit in empty air).
- **SSIM** (structural similarity, 1 = identical).

Scores are averaged per patient first, then over patients (as in the report)."""))

cells.append(code(r"""yt = torch.from_numpy(Y[:, None])
kt = torch.from_numpy(KNEE[:, None])
bg = torch.from_numpy(np.stack([~ndi.binary_dilation(m, iterations=8) for m in KNEE])[:, None])
rows = []
for lab, p in preds.items():
    pt = torch.from_numpy(p[:, None]).float()
    rows.append(pd.DataFrame(dict(method=lab, pair=pair, k=k, patient=patient, tercile=terc,
                                  psnr=psnr(pt, yt).numpy(), psnr_knee=psnr(pt, yt, mask=kt).numpy(),
                                  psnr_bg=psnr(pt, yt, mask=bg).numpy(), ssim=ssim(pt, yt).numpy())))
ps = pd.concat(rows)
order = list(preds)
tab = ps.groupby(["method", "patient"])[["psnr", "psnr_knee", "psnr_bg", "ssim"]].mean().groupby("method").mean().loc[order]
tab["gain over input (dB)"] = tab.psnr - tab.loc["input", "psnr"]
tab"""))

cells.append(code(r"""print("PSNR by severity tercile (slice means, sample):")
ps.pivot_table(index="method", columns="tercile", values="psnr").loc[order, ["mild", "moderate", "severe"]]"""))

cells.append(md(r"""### Check: the notebook reproduces the saved full test-set evaluation

`results/test/per_slice.csv` holds the scores that `scripts/40_evaluate.py` computed (once, on GPU) for all 1,149
test slices. For the same 80 slices, the scores computed here should agree: exactly for the input and the blur;
for the networks, up to small differences because the original run used bfloat16 on a GPU and this one runs in
float32 (largest for M1, whose output is the whole image rather than a small correction added to X)."""))

cells.append(code(r"""ref = pd.read_csv(ROOT / "results/test/per_slice.csv", usecols=["method", "pair", "k", "psnr", "ssim"])
m = ps.merge(ref, on=["method", "pair", "k"], suffixes=("", "_saved"))
m = m.assign(dpsnr=(m.psnr - m.psnr_saved).abs(), dssim=(m.ssim - m.ssim_saved).abs())
chk = m.groupby("method").agg(mean_abs_diff_psnr_dB=("dpsnr", "mean"), max_abs_diff_psnr_dB=("dpsnr", "max"),
                              max_abs_diff_ssim=("dssim", "max")).loc[order]
chk["slices matched"] = m.groupby("method").size().loc[order]
chk"""))

cells.append(md(r"""## 5. What the outputs look like

Panel slices (chosen before looking at any output: 8 test patients evenly spaced by severity, the slice with the
largest knee). Bottom rows: error |prediction − Y| — the background ghosts disappear for the networks but not for
the blur; inside the knee every method stays visibly smoother than the clean scan. The last row (2023_80) is a pair where
X and Y show *different anatomy* (the re-scan was positioned differently): no method can match Y there."""))

cells.append(code(r"""pi = np.flatnonzero(panel)
pi = pi[np.argsort(sev[pi])][[0, 3, 5, 7]]
cols = ["input", "Gaussian blur", "M1", "M2", "M3"]
fig, ax = plt.subplots(2 * len(pi), len(cols) + 1, figsize=(2.3 * (len(cols) + 1), 4.6 * len(pi)))
for r, i in enumerate(pi):
    for c, lab in enumerate(cols + ["Y (clean)"]):
        img = Y[i] if lab == "Y (clean)" else preds[lab][i]
        ax[2 * r, c].imshow(img, cmap="gray", vmin=0, vmax=1)
        s = "" if lab == "Y (clean)" else f"\n{ps[(ps.method == lab) & (ps.pair == pair[i]) & (ps.k == k[i])].psnr.item():.2f} dB"
        ax[2 * r, c].set_title(f"{lab}{s}" + (f"\n{pair[i]} ({terc[i]})" if c == 0 else ""), fontsize=8)
        if lab != "Y (clean)":
            ax[2 * r + 1, c].imshow(np.abs(img - Y[i]), cmap="magma", vmin=0, vmax=0.15)
            ax[2 * r + 1, c].set_title("|pred - Y|", fontsize=8)
for a in ax.flat: a.axis("off")
plt.tight_layout(); plt.show()"""))

cells.append(md(r"""## 6. Full results (held-out test set: 45 scans, 44 patients, 1,149 slices)

These come from the one-time final evaluation (`scripts/40_evaluate.py`, `scripts/41_evaluate_extra.py`) and are
stored in `results/`. Networks: per-slice scores averaged over 3 training seeds. 95% CIs from a patient-level
bootstrap; p-values from a paired Wilcoxon test over patients."""))

cells.append(code(r"""t = pd.read_csv(ROOT / "results/extra/test/table_all.csv").set_index("method")
main = t.loc[["input", "Gaussian blur", "M1 mean3", "M2 mean3", "M3 mean3", "M2+FFT s0", "M3+FFT s0"],
             ["psnr", "psnr_lo", "psnr_hi", "psnr_knee", "psnr_bg", "ssim"]]
main.index = ["input", "Gaussian blur", "M1 (3 seeds)", "M2 (3 seeds)", "M3 (3 seeds)", "M2 + FFT loss", "M3 + FFT loss"]
main"""))

cells.append(code(r"""tests = pd.read_csv(ROOT / "results/extra/test/tests_all.csv")
tests = tests[(tests.metric == "psnr") & tests.A.str.contains("mean3")]
tests[["A", "B", "A_better_by", "ci_lo", "ci_hi", "patients_A_better", "p_wilcoxon"]].rename(
    columns={"A_better_by": "A - B (dB)", "patients_A_better": "share of patients A better"})"""))

cells.append(code(r"""for f in ["results/test/methods_ci_3seed.png", "docs/figures/background_vs_knee.png"]:
    print(f); display(Image(filename=str(ROOT / f), width=900))"""))

cells.append(md(r"""### Ablations and controls (seed 0, test PSNR)

Remove hint groups, or replace the hints with random fixed filters or 15 freely learned filters. If the
hand-crafted hints mattered, the variants without them (and the controls) should fall behind M3 — none does."""))

cells.append(code(r"""a = pd.read_csv(ROOT / "results/test/table_all.csv").set_index("method")
a.loc[["M2", "M3", "abl G", "abl H", "abl D", "abl G+H", "abl G+D", "abl H+D", "ctrl random", "ctrl learnable"],
      ["psnr", "psnr_lo", "psnr_hi", "psnr_knee", "ssim"]]"""))

cells.append(md(r"""### Does M3 help when training data is scarce?

Criterion fixed before running: M3 − M2 ≥ +0.1 dB on average over 3 seeds and ahead in all 3 seed pairs.
Not met at 10% or 25% of the training patients. (Table: best validation PSNR per seed; the test set agrees.)"""))

cells.append(code(r"""print(pd.read_csv(ROOT / "results/small_data/m3_vs_m2.csv").to_string(index=False))
display(Image(filename=str(ROOT / "results/small_data/data_size.png"), width=700))"""))

cells.append(md(r"""## 7. Conclusions

1. **Networks vs filters.** All three networks beat the best classical filter (Gaussian blur) by +0.26 to +0.36 dB
   on the test set. Most of the gain is in the **background** (+3 dB: ghosts removed from the air); inside the knee
   the gain over the blur is small (+0.2 dB) and the networks are about as smooth as the blur there.
2. **Residual learning helps a little.** M2 (predict the correction) beats M1 (predict the whole image) by +0.10 dB
   [0.05, 0.16], p < 0.001.
3. **Frequency hints do not help.** M3 − M2 = −0.036 dB [−0.059, −0.014], p = 0.01 (3 seeds). No ablation, control,
   loss variant or small-data setting reverses this.
4. **A likely ceiling.** Every learned model lands near the same score. Y is a separate re-scan, so X and Y never
   show exactly the same anatomy (patient repositioning, through-plane offset) — part of the error cannot be
   removed by any method that only sees X.

Full write-up: `report/Do_Hand_Crafted_Frequency_Representations_Help_a_Residual_Network_Remove_Real_Motion_Artifacts_in_Knee_MRI.pdf`
and `docs/PROGRESS.md`."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
out = ROOT / "notebooks/demo.ipynb"
nbf.write(nb, out)
print("wrote", out)
