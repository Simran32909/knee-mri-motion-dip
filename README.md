# Do Hand-Crafted Frequency Representations Help a Residual Network Remove Real Motion Artifacts in Knee MRI?

Digital Image Processing course project, IIIT Hyderabad — Simran Singh Sandral, Aashish Anand.

**Question.** Patient motion during an MRI scan leaves *ghosts* (shifted, faint copies of the anatomy) and stripes.
Can explicit multi-scale and directional frequency representations — Sobel gradients (**G**), Laplacian-pyramid
bands (**H**) and Gabor responses (**D**) — help a lightweight residual U-Net remove *real* motion artifacts while
keeping genuine fine anatomy?

**Answer.** No. On real paired scans the networks beat the best classical filter, but the frequency hints add
nothing: the hinted model (M3) is slightly *worse* than the same network without hints (M2).

| Method (held-out test set: 44 patients, 1,149 slices) | PSNR (dB) [95% CI] | knee PSNR | background PSNR | SSIM |
|---|---|---|---|---|
| input (do nothing) | 28.15 [26.74, 29.49] | 23.45 | 40.07 | 0.815 |
| Gaussian blur σ 0.6 (best of 7 classical filters, tuned on val) | 28.89 [27.45, 30.21] | 24.13 | 41.54 | 0.846 |
| M1 U-Net (3 seeds) | 29.15 [27.70, 30.49] | 24.26 | 44.79 | 0.873 |
| **M2 residual U-Net (3 seeds)** | **29.25** [27.78, 30.62] | **24.37** | 44.77 | 0.873 |
| M3 = M2 + G/H/D hints (3 seeds) | 29.21 [27.75, 30.58] | 24.33 | 44.70 | 0.873 |

- M3 − M2 = **−0.036 dB** [−0.059, −0.014], paired Wilcoxon over patients p = 0.01; M3 is behind in all 3 seeds.
  6 ablations, 2 controls (random / learnable filters), a Fourier-magnitude loss and a small-data test (10% / 25% of
  the patients) do not change this.
- Networks vs blur: +0.26 to +0.36 dB, mostly from the **background** (+3 dB: ghosts in the air removed); inside the
  knee the gain is small and the outputs are about as smooth as the blur.
- M2 vs M1: +0.10 dB [0.05, 0.16] — predicting the correction beats predicting the whole image.

Full write-up: [report (PDF)](report/Do_Hand_Crafted_Frequency_Representations_Help_a_Residual_Network_Remove_Real_Motion_Artifacts_in_Knee_MRI.pdf) ·
plain-language progress log: [docs/PROGRESS.md](docs/PROGRESS.md).

## Run the demo (real data, no download needed)

[`notebooks/demo.ipynb`](notebooks/demo.ipynb) is committed **with its outputs**. It runs on 80 real test slices
shipped in `demo/` and the trained weights in `weights/`, on CPU in about a minute:

1. shows corrupted / clean pairs and M3's 15 hint maps,
2. runs the Gaussian blur and M1/M2/M3 on the sample and scores them (PSNR, knee / background PSNR, SSIM),
3. checks that these scores reproduce the saved full test-set evaluation for the same slices,
4. shows the full test results, ablations/controls and the small-data test from `results/`.

```bash
git clone https://github.com/Simran32909/knee-mri-motion-dip.git && cd knee-mri-motion-dip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook notebooks/demo.ipynb
```

## Data

KMAR-50K — Y. Wang, F. Shi, *KMAR-50K: A multi-view open-access dataset of paired knee MRI for motion artifact
removal*, Mendeley Data v6, 2025: [part 1](https://doi.org/10.17632/xw7mrg7ntg.6),
[part 2](https://doi.org/10.17632/95w9f5tzz8.6). Licence CC BY 4.0. Each pair = the same knee scanned with motion
(X) and re-scanned without (Y).

We use PD-weighted fat-suppressed **transverse** pairs (training also adds sagittal/coronal PD-FS): resampled to
0.7 mm pixels, 256×256 crop/pad, intensities normalised to [0, 1], Y shifted onto X, pairs with median NCC < 0.8 after
the shift dropped (train/val only). Train/val split 85/15 **by patient** (`data/splits.json`); the authors' 2023
cohort (45 pairs, 44 patients) is the test set, used once for the final evaluation.

`demo/sample_test_slices.npz` contains 80 of these preprocessed test slices (scans 2023_8, 2023_58, 2023_44 and the
8 qualitative-panel slices). It is a modified excerpt of KMAR-50K, redistributed under CC BY 4.0.

## Methods

| | input to the U-Net | output |
|---|---|---|
| M1 | X | Ŷ |
| M2 | X | ΔX, Ŷ = X + ΔX |
| M3 | X + G (3) + H (4) + D (8) hint channels | ΔX, Ŷ = X + ΔX |

Same 4-level U-Net (9.42 M parameters), loss (L1 + 0.2·(1 − SSIM)), augmentation (horizontal flip, rotation ±5°, zoom ±10%,
brightness ±20%; no vertical flips or 90° rotations, which would change the ghosting direction), AdamW (lr 2e-4, cosine), weight decay 0.05,
batch 16, 10k iterations; checkpoint picked on validation PSNR. Classical baselines: Gaussian, median, Wiener, Butterworth,
one-axis low-pass, wavelet (VisuShrink), non-local means — each grid-searched on validation.

## Reproduce from scratch

Needs the full dataset (~21 GB) and a GPU (one run ≈ 10 GB, ~13 min on an H100).

```bash
python scripts/download_kmar.py --workers 8          # KMAR-50K from Mendeley -> data/raw/
python scripts/00_inventory.py                       # pair files, metadata -> data/inventory.csv
python scripts/02_pair_quality.py                    # alignment quality per pair
python scripts/01_preprocess.py                      # -> data/processed/{train,val,test}.npz
python scripts/03_preprocess_extra_planes.py         # sagittal/coronal training slices
python scripts/08_knee_mask.py                       # knee masks for knee/background scores
python scripts/10_analysis.py                        # frequency analysis of motion (train only)
python scripts/20_classical.py                       # classical filters, tuned on val
python scripts/30_train.py configs/m2_reg_3plane.yaml --set name=m2_reg3p_s0 seed=0   # likewise m1_, m3_
python scripts/40_evaluate.py                        # final test evaluation (run once)
python scripts/41_evaluate_extra.py --split test     # extra seeds + FFT loss
python scripts/60_make_demo_sample.py && python scripts/61_build_demo_notebook.py
```

Ablations: `configs/abl_3plane.yaml` with `--set name=abl_G_3p seed=0 "model.inputs=[G]"` etc.;
queues in `scripts/run_*_queue.sh`.

## Layout

```
dipmri/      library: data (I/O, preprocessing, knee mask), features (G/H/D), models, classical, metrics, train
scripts/     numbered pipeline steps (see above)
configs/     experiment YAMLs
notebooks/   demo.ipynb (executed)
demo/        real sample slices for the demo
weights/     M1/M2/M3 seed-0 checkpoints (best on validation)
results/     all tables (CSV/JSON) and figures behind the report
report/      LaTeX source + PDF
docs/        PROGRESS.md + figures
viewer/      Streamlit dataset/results viewer
data/        inventory, pair quality, splits, preprocessing decisions (raw/processed data not versioned)
```
