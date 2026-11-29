# Progress report: frequency-guided motion artifact reduction in knee MRI

*Simran Singh Sandral, Aashish Anand. DIP course project, IIIT-H. Status as of 26 Nov 2026 (deadline 1 Dec).*

This document records what has been done, why, and what came out of it, with the figures that back each step. **Sections 2–10 use the validation set only.** The test set was used once, at the end, for the final evaluation (Section 11); nothing was tuned on it. The extra seeds and frequency-loss runs (Section 11b) were trained afterwards and scored with the same code, without changing anything else.

---

## Contents
0. [The question and the short answer](#0-the-question-and-the-short-answer)
1. [Terms used in this document](#1-terms-used-in-this-document)
2. [Phase 1: data](#2-phase-1-data)
3. [Phase 2: what motion does to the image (frequency analysis)](#3-phase-2-what-motion-does-to-the-image)
4. [The models](#4-the-models)
5. [Phase 3: classical filters](#5-phase-3-classical-filters)
6. [Phase 4: networks M1 and M2, and the training setup](#6-phase-4-networks-m1-and-m2)
7. [Phase 5: M3, ablations and controls](#7-phase-5-m3-ablations-and-controls)
8. [Phase 5b: does M3 help when data is scarce?](#8-phase-5b-small-data-test)
9. [Why does everything stop at ~31.3 dB?](#9-why-does-everything-stop-at-313-db)
10. [Knee-mask fix](#10-knee-mask-fix)
11. [Phase 6: final evaluation on the test set](#11-phase-6-final-evaluation-on-the-test-set)
12. [How to reproduce](#12-how-to-reproduce)

---

## 0. The question and the short answer

**Question (from the proposal).** Do hand-made image-processing representations help a small residual network remove *real* motion artifacts from knee MRI? The representations are edges (G), frequency bands (H) and directional stripe detectors (D). The comparison is against classical filters and against the same network without these inputs.

**Answer (validation, confirmed on the held-out test set):**

| | val PSNR (dB) | **test PSNR (dB)** | test gain over input |
|---|---|---|---|
| Input, no correction | 29.97 | 28.15 | — |
| Best classical filter (Gaussian blur σ 0.6) | 30.89 | 28.89 | +0.74 |
| M1, plain U-Net | 31.28 | 29.15 | +1.00 |
| M2, residual U-Net | **31.32** | **29.25** | **+1.10** |
| M3, residual U-Net + 15 DIP hints | 31.30 | 29.21 | +1.07 |

*Networks: mean of 3 training runs with different random seeds (Section 11b); all numbers are means over patients. Test = 44 patients, 1,149 slices. Test scores are lower than val because the test cohort has more severe motion: 56% of its slices fall in the "severe" third as defined on val.*

![All methods on validation](figures/method_comparison.png)

- The networks beat every classical filter, by about 0.4 dB.
- **M3 does not beat M2.** It is slightly *behind* in all 3 seeds, on val and on test. The same holds for every combination of hint groups we tried, for random and learnable filter controls, with 10% or 25% of the training data (3 seeds each), and with an extra loss that asks the output to match the clean scan's frequency content.
- Most of the networks' advantage is in the **background**: they remove ghosts and noise from the air around the knee. **Inside the knee** they are only slightly better than a blur, and their output is about as smooth as the blur.
- Every learned model, whatever its input, stops at about 31.3 dB. Section 9 investigates why.

---

## 1. Terms used in this document

| Term | Meaning |
|---|---|
| **Slice** | One 2D image. An MRI scan (a *volume*) is a stack of ~20–25 slices about 4 mm apart. |
| **Plane** | The direction the slices are cut. **Transverse** (axial) slices cross the leg like cutting a carrot into coins; **sagittal** slices run side to side, and **coronal** slices front to back. See `knee_planes.png` below. |
| **PD-FS** | Proton-density, fat-suppressed: the most common knee MRI contrast, with fat dark and fluid bright. |
| **Pair** | The dataset gives each scan twice: **X**, taken while the patient moved, and **Y**, a rescan taken shortly after while they kept still. Y is the target. Because it is a *separate* acquisition, it is never pixel-perfectly the same anatomy as X. |
| **Ghosting** | The typical motion artifact in MRI: faint shifted copies ("ghosts") of the knee, smeared as stripes along one direction (the *phase-encode* direction). |
| **PSNR** | Peak signal-to-noise ratio, in dB: how close the output is to Y, pixel by pixel. Higher is better, and +1 dB means about 21% less squared error. |
| **SSIM** | Structural similarity, from 0 to 1: compares local structure, brightness and contrast. Higher is better. |
| **Knee / background PSNR** | PSNR computed only inside the knee outline, or only in the air outside it. |
| **NCC** | Normalised cross-correlation between X and Y. 1 means identical up to brightness; we use it to measure how well a pair lines up. |
| **Residual network** | A network that outputs only the *correction*, so the result is Ŷ = X + correction, instead of redrawing the whole image. |
| **Ablation** | Retraining with some inputs removed, to see which inputs matter. |
| **Seed** | The random-number start of a training run. Different seeds give slightly different results, so a real effect must hold across seeds. |

![Slice planes of the knee](../results/figures/knee_planes.png)

---

## 2. Phase 1: data

**Dataset.** KMAR-50K (Xi et al., *Sci Data* 2025): paired motion / rescanned knee MRI from 1,190 patients, downloaded in full from Mendeley (3,091 files, 20.7 GB, every file verified). The authors' 2023 cohort is their held-out set, and we use it as our test set. We split only their 2020–22 training cohort, into train and validation.

```mermaid
flowchart LR
    A["KMAR-50K download<br/>3,091 NIfTI files"] --> B["Inventory<br/>1,339 train pairs, 1,104 patients<br/>101 test pairs, 85 patients"]
    B --> C["Subset: PD-FS transverse,<br/>same shape: 414 train / 45 test pairs"]
    C --> D["Patient-level split 85/15<br/>data/splits.json (fixed)"]
    D --> E["Per pair: normalise, resample to 0.7 mm,<br/>crop/pad to 256x256,<br/>shift Y onto X"]
    E --> F{"median NCC<br/>after shift >= 0.8?"}
    F -- yes --> G["train 264 pairs / 6,469 slices<br/>val 49 pairs / 1,199 slices"]
    F -- no --> H["dropped (train/val only)"]
    E --> T["test: all 45 pairs kept<br/>1,120 slices (34 pass the cutoff)"]
```

**Decisions (signed off 24 Nov):**
- **Subset: PD-FS, transverse plane.** This is the largest single sequence and plane, and the paper's U-Net benchmark is on the same plane. It includes 41 pairs from a "q" protocol variant: despite the name it is not quantitative MRI, just one saved scanner protocol whose settings fall inside the normal PD-FS range. 26 pairs whose X and Y have different shapes are dropped; they turned out to be different acquisitions, not simple rotations.
- **Normalisation:** each volume is divided by its own 99.5th-percentile brightness, then clipped to [0, 1]. The training files are raw (values 0 to ~1500), not pre-normalised.
- **Size:** each slice is resampled to 0.7 mm pixels, then centre-cropped or padded to 256×256 (17.9 cm across). Source sizes ranged from 232×256 to 640×640.
- **Alignment:** many raw pairs are a few pixels apart. We shift Y onto X with one in-plane translation per pair (median 0.8 px, 90% ≤ 2.2 px), which raises median NCC from 0.84 to 0.91. X is never modified.
- **Quality cutoff:** train and val pairs are kept only if their median NCC after the shift is ≥ 0.8. All test pairs are kept, with a flag recording which pass.
- **Split:** by **patient**, so no person appears in both train and val. It is made once, with a fixed seed, and never reshuffled.
- **Augmentation:** horizontal flips and small rotations only. Vertical flips and 90° turns are not used, because they would change the direction of the ghost stripes.

![Alignment check: outlines before and after shifting Y onto X](../results/figures/phase1/alignment.png)

Other Phase 1 checks: `results/figures/phase1/resize.png` (whole knees fit at 0.7 mm), `ghosts.png`, and `mask_check.png` (the tissue mask problem, Section 10).

---

## 3. Phase 2: what motion does to the image

Before designing the hints, we measured on **training data only** what changes between X (motion) and Y (clean). There were 38 measurements: spectrum energy by frequency and by angle, edge strength, wavelet and pyramid band energy, and Gabor responses at 8 angles × 2 sizes. Each was compared per patient (261 patients), with a correction for testing many measurements at once (Holm).

**Findings:**
- **Motion adds fine detail, not blur.** High-frequency energy is +32% higher in X (92% of patients). The finest wavelet diagonal band is +129%, edge strength +11% (97% of patients), and narrow Gabor filters +10–14% at every angle. Coarse bands change by only about 2%. 34 of the 38 measurements change reproducibly.
- **No consistent direction across scans.** No direction's share of spectrum energy changes reproducibly. We also tried to detect each scan's ghost direction automatically, but a measure based on leakage into the air was fooled by other artifacts and by the other leg at the frame edge, so it was not used.
- The changes correlate only weakly with how bad the motion is (Spearman ρ ≤ 0.34).

**Decision (24 Nov):** keep the hints as configured (H: 3 bands + low-pass; D: 4 angles × 2 sizes). The directional classical baseline picks its axis on validation data.

![Every measured feature, motion vs clean](../results/analysis/4_effects.png)

More figures: `results/analysis/1_spectrum.png`, `2_direction.png`, `3_multiscale.png`, `5_ghost_examples.png`; numbers in `results/analysis/feature_stats.csv`.

---

## 4. The models

All three networks share the **same backbone** (4-level U-Net, base width 32, 9.42 M parameters), loss (L1 + 0.2·(1 − SSIM)), optimiser and step budget. **Only the input differs**, so any difference in results comes from the input.

```mermaid
flowchart TB
    subgraph M1["M1: plain U-Net"]
        x1["X"] --> u1["U-Net"] --> y1["Ŷ"]
    end
    subgraph M2["M2: residual U-Net"]
        x2["X"] --> u2["U-Net"] --> d2["correction ΔX"]
        x2 --> p2(("+"))
        d2 --> p2 --> y2["Ŷ = X + ΔX"]
    end
    subgraph M3["M3: FG-ResUNet (proposed)"]
        x3["X"] --> f3["fixed filters<br/>G: 3 edge maps<br/>H: 4 frequency bands<br/>D: 8 stripe detectors"]
        x3 --> c3["16 input channels<br/>[X, G, H, D]"]
        f3 --> c3 --> u3["U-Net<br/>(only first layer differs)"] --> d3["ΔX"]
        x3 --> p3(("+"))
        d3 --> p3 --> y3["Ŷ"]
    end
```

- **M1** redraws the whole clean image.
- **M2** outputs only the corrections. It is the baseline M3 must beat.
- **M3** is M2 plus 15 hint images computed from each slice itself: **G** (3 edge maps), **H** (4 detail levels from a Laplacian pyramid) and **D** (8 Gabor stripe detectors). Comparing M3 with M2 isolates the effect of the hints.

![The 15 hint images M3 receives](../results/figures/explainers/3_ghd_hints.png)

Background explainers: `results/figures/explainers/1_fourier.png` (what a spectrum is), `2_unet_training.png`, `4_metrics.png`.

---

## 5. Phase 3: classical filters

Seven filters were each tuned by grid search on validation data, keeping the setting with the best PSNR:

| Filter | Best setting | val PSNR | SSIM |
|---|---|---|---|
| Gaussian blur | σ 0.6 | **30.89** | 0.892 |
| Butterworth low-pass | cutoff 0.6, order 1 | 30.89 | 0.894 |
| Wiener | window 3, noise 0.01 | 30.75 | 0.897 |
| One-axis (directional) low-pass | axis chosen per scan, cutoff 0.6 | 30.66 | 0.883 |
| Non-local means | h 8 | 30.60 | 0.897 |
| Wavelet denoising | VisuShrink, db2 | 30.58 | 0.895 |
| Median | 3×3 | 30.50 | 0.892 |
| *No correction* | — | *29.97* | *0.863* |

**Reading:** the filters remove fine grain and noise. **The visible ghost bands stay in every classical output.** So their gain is mostly denoising, not artifact removal. The directional filter did not beat the plain blur, which fits the Phase 2 result that there is no consistent ghost direction.

![Classical filter outputs on validation examples](../results/classical/val_examples.png)

---

## 6. Phase 4: networks M1 and M2

**First run (original plan):** transverse slices only, 60,000 steps. M1 and M2 both peaked early, at 4,000 steps (M1 31.17, M2 31.26 dB). Validation then fell steadily while training loss kept falling. This is **overfitting**: the networks memorised the 6,469 training slices.

**Fix ("setup B", now standard):**
1. **Regularisation:** weight decay 0.05 (was 1e-4), plus random zoom (±10%) and brightness (±20%) changes, applied identically to X and Y.
2. **More data:** sagittal and coronal PD-FS slices were added to *training* (+8,508 slices; total 14,977 from 605 patients). Most of these come from patients with no usable transverse scan, so they are new knees, not repeats. Validation and test stay transverse only, and val patients' other planes are excluded.
3. **10,000 steps.**

Under setup B there is no overfitting (right panel below), but the best score is about the same, 31.30 dB. The overfitting was real, but it was not what held the score down.

![Validation PSNR during training](figures/training_curves.png)

---

## 7. Phase 5: M3, ablations and controls

**M3 vs M2 (setup B, seed 0):** 31.296 vs 31.303 dB, SSIM 0.9167 vs 0.9170. No difference.

**Is M3 ignoring its hints?** No. If the hints are replaced by their average value, M3 drops to 29.64 dB, and with hints taken from a different slice it drops to 29.14 dB, both below the input. So M3 *uses* the hints. It simply gets the same result from them that M2 gets from X alone.

**Ablations and controls** (setup B, one seed each): 6 runs with hint groups removed, plus 2 controls. The controls are 15 *random* fixed filters, which test whether channel count alone matters, and 15 *learnable* filters, which test whether the network could learn its own.

![Ablations and controls](figures/ablations.png)

No combination beats M2. There is a tentative pattern: edges without the frequency bands (G only, G+D) are about 0.08–0.10 dB *lower*. With only one seed this is not confirmed.

**Where do the networks win?** The val breakdown (`results/val_breakdown/`) splits PSNR into inside-the-knee and background:

![Background vs knee](figures/background_vs_knee.png)

- **Background:** networks reach about 45 dB, against 41.8 for the blur and 40.3 for the input. They clear ghosts and noise out of the air.
- **Inside the knee:** 26.14 vs 25.99 for the blur, a gain of only 0.15 dB.
- This holds at every severity level (mild, moderate and severe thirds of the data). M3 equals M2 everywhere.

**Reference-free scores**, which do not need Y (`results/reference_free/`), medians on val:

| | air ghosting (% of knee brightness) | sharpness inside the knee (relative to Y) |
|---|---|---|
| input X | 3.86 | 1.71 |
| blur | 3.87 | 0.59 |
| M1 / M2 / M3 | 3.44 / 3.46 / 3.46 | 0.60 / 0.67 / 0.66 |
| clean Y | 3.51 | 1.00 |

- The blur does **not** remove ghosts. The networks bring the air down to the clean scan's own level.
- Inside the knee the networks are **as smooth as the blur**: they lose about a third of the fine detail of the clean scan. This is typical of networks trained to minimise pixel error.

![Most severe validation slices](../results/val_breakdown/severe_examples.png)

---

## 8. Phase 5b: small-data test

**Idea:** fixed hints might matter more when the network has little data to learn from. **The success rule was fixed before running:** M3 − M2 ≥ +0.1 dB on average over 3 seeds, *and* M3 ahead in all 3 seeds.

Training subsets were 10% (61 patients, 1,477 slices) and 25% (152 patients, 3,648 slices), chosen by patient and nested (the 10% patients are inside the 25%).

| Data | M2 (3 seeds) | M3 (3 seeds) | M3 − M2 mean | Rule met? |
|---|---|---|---|---|
| 10% | 31.13 / 31.16 / 31.14 | 31.15 / 31.13 / 31.15 | +0.004 dB | no |
| 25% | 31.20 / 31.24 / 31.23 | 31.19 / 31.22 / 31.21 | −0.018 dB | no (M3 behind in 3/3) |

The per-patient test (Wilcoxon, 47 val patients) agrees: 10% p = 0.93, while at 25% M3 is very slightly *worse* (p = 0.03).

**Side result:** using 10× less data costs M2 only 0.16 dB (31.14 → 31.30).

![Effect of training-data size](../results/small_data/data_size.png)

---

## 9. Why does everything stop at ~31.3 dB?

Every learned model lands at 31.2–31.3 dB, whatever its input, size of training set or regularisation. Checks so far (`results/ceiling_debug/summary.json`):

- **Not a metric bug.** Our PSNR matches scikit-image exactly.
- **Not underfitting a hard training set.** Training PSNR is about the same as val (M2 31.62 vs 31.30), so the networks cannot fit the training data much better either.
- **Not grain in Y.** The noise in Y alone would allow about 43.8 dB; the models' error is about 22× larger than that noise.
- **Likely cause (not proven):** X and Y do not show exactly the same anatomy. They are two separate scans, so the patient's knee can sit slightly differently, including along the leg, between slices. For scale, two *neighbouring* clean slices (~4 mm apart) differ at 23.5 dB. Part of the X→Y difference is therefore unpredictable from X, and no network can learn it.

Our full-image PSNR is not comparable to the paper's 28.47 dB, because the preprocessing and normalisation differ.

---

## 10. Knee-mask fix

The original tissue mask is one brightness threshold per volume (Otsu). It misses dark tissue on about 7% of slices and fails on scans with a bright background. This matters for the knee-only scores, and for test slices that were wrongly dropped as "empty": test pair 2023_62 kept only 2 of 30 slices.

The new `knee_mask()` (`dipmri/data.py`) works like this:
1. Smooth the slice.
2. Estimate the background level from a band just inside the field of view.
3. Threshold relative to that background.
4. Clean up the shape by filling holes and keeping the largest region.

Script `scripts/08_knee_mask.py` adds the new mask to val (same slices) and re-selects test slices with it. **Training data is unchanged**, because the mask never enters the loss.

**Result (26 Nov, `results/knee_mask/summary.json`):**
- **Val:** same 1,199 slices. Mean knee coverage goes from 25% (old mask) to 31% (new). The new mask contains 99.99% of the old mask's pixels, so it only adds the missed dark tissue.
- **Test:** 1,120 → **1,149 slices** (+29, none removed). Only 2 of 45 pairs change: 2023_62 goes from 2/30 to 30/30 slices, and 2023_36 from 35/36 to 36/36. Every previously kept slice was re-extracted bit-identically.
- In the check figures, the new outline follows the skin edge on the hardest cases and on random slices, and the old mask has nothing outside it.
- **Reviewed and accepted 26 Nov.** Phase 6 uses the new mask. The old test file is kept as `data/processed/test_otsu.npz`.

![New knee mask on test: hardest cases (top) and random slices (bottom)](../results/knee_mask/check_test.png)

---

## 11. Phase 6: final evaluation on the test set

**What was done (26 Nov).** `scripts/40_evaluate.py` scored every method **once** on the test set: the authors' held-out 2023 cohort, 45 pairs, 44 patients, 1,149 slices, with the new knee mask.
- **Methods (31):** the input, the 7 classical filters at their val-chosen settings, M1/M2/M3, the 6 ablations and 2 controls, and the 12 small-data runs.
- **Nothing was chosen on test.** Filter settings and network checkpoints were picked on val. The severity thirds use val's cut points. The 8 example slices were picked by a fixed rule (8 patients spread from mildest to most severe input) before any output was looked at.
- **How numbers are averaged:** each patient's slices are averaged first, then the patients. Slices of one patient are not independent, so patients are the unit for the confidence intervals (bootstrap, 95%) and the paired Wilcoxon tests.
- The whole pipeline was first dry-run on 120 val slices; it reproduced the earlier val numbers exactly.

### Main result

![Test: gain over input with 95% CI, networks = mean of 3 seeds](../results/test/methods_ci_3seed.png)

| Test, 44 patients | PSNR | knee PSNR | background PSNR | SSIM | edge F1 | air ghosting % | sharpness vs Y |
|---|---|---|---|---|---|---|---|
| Input | 28.15 | 23.45 | 40.07 | 0.815 | 0.787 | 5.30 | 1.72 |
| Gaussian blur σ0.6 | 28.89 | 24.13 | 41.54 | 0.846 | 0.787 | 5.30 | 0.51 |
| M1 | 29.13 | 24.25 | 44.78 | 0.873 | 0.792 | 4.51 | 0.57 |
| **M2** | **29.25** | **24.37** | 44.77 | **0.874** | **0.794** | 4.53 | 0.64 |
| M3 | 29.22 | 24.34 | 44.72 | 0.873 | 0.793 | 4.51 | 0.62 |

All metrics, with confidence intervals: `results/test/table_all.csv`; only the 34 pairs that pass the alignment cutoff: `table_cutoff.csv`.

**1. The val findings hold on test.**
- Networks beat the best classical filter. M2 − blur = **+0.36 dB** (95% CI 0.23 to 0.50), better for 82% of patients. SSIM, edge F1, HFEN and ghosting are all better too (p < 0.001).
- Most of that gain is again in the **background**: +3.2 dB over the blur there, against only +0.24 dB inside the knee.
- The blur removes **no** ghosting (air ghosting 5.30% → 5.30%). The networks bring it down to 4.5%.
- Inside the knee, the networks are about as smooth as the blur (sharpness 0.57–0.64 of the clean scan).

**2. M3 does not beat M2. On test it is very slightly worse.**
- M3 − M2 = **−0.035 dB** PSNR (CI −0.067 to −0.010, p = 0.01), with M3 better for only 32% of patients. Knee PSNR, SSIM, GMSD and edge F1 lean the same way.
- The difference is about a tenth of the +0.1 dB we had set in advance as a meaningful gain, and it points the wrong way. **The hints neither help nor meaningfully hurt.**
- Restricting to the 34 well-aligned pairs gives the same picture (M3 − M2 = −0.044 dB).

**3. Ablations, controls and small data on test** (`table_all.csv`):
- Every hint combination, and both controls, land between 29.16 and 29.24 dB. None is above M2.
- The two edges-without-frequency-bands runs (G only 29.16, G+D 29.16) are again the lowest, as on val.
- Small-data M3 − M2 per seed: 10% data +0.005 / −0.089 / +0.012 dB, 25% data −0.032 / −0.082 / +0.006 dB. The pre-set rule (≥ +0.1 dB and ahead in all 3 seeds) is **not met** on test either.

**4. By motion severity** (val cut points; test has 224 mild / 279 moderate / 646 severe slices):

| PSNR | mild | moderate | severe |
|---|---|---|---|
| Input | 33.24 | 30.85 | 26.27 |
| Blur | 33.96 | 31.78 | 27.09 |
| M2 | 34.46 | 32.22 | 27.41 |
| M3 | 34.46 | 32.17 | 27.36 |

The networks' lead over the blur is about the same at every level (+0.3 to +0.5 dB). M3 = M2 for mild slices and is 0.05 dB lower for moderate and severe ones.

### Example slices

Rows go from mild (top) to severe (bottom); the number above each image is that slice's PSNR.

![Test panel](../results/test/panel_full.png)

- On rows 2–3 you can see the networks remove the horizontal ghost bands in the air, which the blur leaves in place.
- **Bottom row (2023_80):** this is not a motion problem. X and Y show **different anatomy**: Y's leg is smaller and at a different height. The pair's alignment score is 0.26, so it fails the cutoff. No method can do anything with it (all about 13.8 dB). It is a clear, visible example of the X/Y mismatch suspected in Section 9.

Zoomed views of the knee centre: `results/test/panel_zoom.png`. Error maps |prediction − Y|: `results/test/panel_error.png`.

### On the paper's benchmark
The KMAR-50K paper reports U-Net 28.47 dB / SSIM 0.927 on transverse slices. Our M1 gets 29.13 dB / 0.873 on test. The two are **not comparable**: preprocessing differs (we use raw files with our own normalisation, 0.7 mm resampling and a 256² crop), as does the choice of pairs.

### 11b. Extra seeds and the frequency loss (added 26 Nov, after the first test evaluation)

PLAN.md asked for 3 seeds of M1, M2 and M3; only seed 0 existed. A **seed** is the random starting point of training. Training the same model with another seed gives slightly different results, so 3 seeds show how much of a difference is just luck. We trained seeds 1 and 2 of M1, M2 and M3, and the optional **frequency loss** from PLAN.md §6.6: an extra training penalty when the output's Fourier spectrum (how much detail it has at each scale) differs from the clean scan's. It was added to M2 and M3, seed 0, with weight 1.0, which makes it about as large as the main pixel loss.

All 8 runs were scored on val and on test with the Phase 6 code (`scripts/41_evaluate_extra.py` → `results/extra/{val,test}/`). Phase 6 files were not changed. As a check, re-scoring the seed-0 models reproduced the Phase 6 numbers exactly.

**M3 − M2, PSNR in dB** (negative = M3 worse):

| | seed 0 | seed 1 | seed 2 | mean | 95% CI | p |
|---|---|---|---|---|---|---|
| val | −0.009 | −0.004 | −0.047 | −0.020 | [−0.047, 0.007] | 0.17 |
| test | −0.035 | −0.028 | −0.046 | −0.036 | [−0.059, −0.014] | 0.01 |

The "M3 helps" bar we set in advance (at least +0.1 dB, and ahead for every seed) is not met. M3 is behind for every seed. The seed-to-seed spread is small, about ±0.02 dB, so the earlier single-seed conclusions hold.

**Frequency loss** (test, same seed without it): PSNR M2 −0.015, M3 −0.003, i.e. no gain. The output does look **sharper**: detail inside the knee rises from 0.63–0.64 to 0.74 of the clean scan's (p < 1e-6). But the high-frequency error against the clean scan gets slightly *worse* (0.712 → 0.735). In plain words, the network adds the right *amount* of fine texture but not at the right *places*. This fits the explanation in Section 9: the clean rescan's fine detail cannot be predicted exactly from the motion scan.

### Remaining
- [x] 3 seeds for M1/M2/M3, frequency loss (Section 11b).
- [ ] Report write-up. Same question and structure as the proposal, with the honest answer: on real paired data the DIP hints do not help; the networks' advantage over filters is mostly background ghost removal; the ~31.3 dB (val) ceiling most likely comes from X and Y not showing exactly the same anatomy.
- [ ] Choose final figures for the report (candidates: method comparison, background vs knee, ablations, test panel, data-size curve).

---

## 12. How to reproduce

The environment is the `simran_kmar50` venv (torch 2.14, CUDA). Data, processed arrays and `runs/` are not in git.

| Step | Command / script | Output |
|---|---|---|
| Download | `scripts/download_kmar.py` | `data/raw/kmar50k/` |
| Inventory | `scripts/00_inventory.py` | `data/inventory.csv` |
| Preprocess + split | `scripts/01_preprocess.py`, `scripts/02_pair_quality.py` | `data/processed/{train,val,test}.npz`, `data/splits.json` |
| Extra planes (setup B) | `scripts/03_preprocess_extra_planes.py` | `data/processed/train_3plane.npz` |
| Phase 1 checks | `scripts/07_phase1_checks.py` | `results/figures/phase1/` |
| Knee mask | `scripts/08_knee_mask.py` | `results/knee_mask/` |
| Phase 2 analysis | `scripts/10_analysis.py`, `scripts/11_ghost_examples.py` | `results/analysis/` |
| Classical filters | `scripts/20_classical.py` | `results/classical/` |
| Training | `scripts/30_train.py configs/<cfg>.yaml --set name=<run> seed=<s>` | `runs/<run>/` |
| Setup B configs | `m{1,2,3}_reg_3plane.yaml`; ablations `abl_3plane.yaml` (`scripts/run_phase5_queue.sh`) | |
| Small-data test | `scripts/run_small_data_queue.sh`, then `24_small_data_eval.py`, `25_small_data_report.py` | `results/small_data/` |
| Val breakdown / ceiling / reference-free | `scripts/21_val_breakdown.py`, `22_ceiling_debug.py`, `23_reference_free.py` | `results/{val_breakdown,ceiling_debug,reference_free}/` |
| Final test evaluation (run once) | `CUDA_VISIBLE_DEVICES=1 python scripts/40_evaluate.py --wandb` (`--smoke N` = dry run on val) | `results/test/` |
| Figures in this document | `scripts/26_doc_figures.py` | `docs/figures/` |

Runs are logged to wandb (project `knee-mri-motion-dip`, groups `classical`, `small_data`).
