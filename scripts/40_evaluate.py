"""Phase 6: FINAL evaluation on the TEST set (authors' 2023 cohort, 45 PD-FS transverse pairs, 1,149 slices).
Run ONCE. Nothing here is tuned on test: classical settings come from results/classical/val_best.json, network
checkpoints are each run's best.pt (chosen on val), severity cut points are val terciles, the qualitative panel
is chosen by a fixed rule (input severity) before any method output is looked at.

    CUDA_VISIBLE_DEVICES=1 python scripts/40_evaluate.py [--workers 32] [--wandb] [--force]
    -> results/test/   (predictions of the main methods: runs/test_eval/preds/, git-ignored)

Methods: input X, 7 classical filters (val-best settings), M1/M2/M3 (setup B, seed 0), 6 ablations + 2 controls,
and the 12 small-data runs (10% / 25% training data, M2/M3, seeds 0-2).

Per-slice metrics (prediction clipped to [0, 1]; knee = new knee mask from scripts/08_knee_mask.py):
  pixel      psnr, psnr_knee, psnr_bg (outside knee grown by 8 px), ssim, mae, nrmse (||P-Y|| / ||Y||)
  structure  hfen (LoG sigma 1.5, relative), gmsd, edge_f1 (Canny sigma 2 on P and Y inside the knee
             grown by 3 px, 1-px tolerance)
  frequency  spec_low / spec_mid / spec_high: relative Fourier error ||F(P)-F(Y)||² / ||F(Y)||² in radial bands
             (0-0.1 / 0.1-0.3 / 0.3-1 of Nyquist, as in Phase 2); spec_ud / spec_lr: same, in the high-frequency
             strip along the up-down / left-right axis (the phase-encode axis is not known per scan, so both);
             wav1 / wav2 / wav3: relative db2 wavelet detail error per level (1 = finest)
  reference-free (no Y needed)  ghost_pct, ghost_band_pct (air brightness as % of knee brightness),
             sharpness (Laplacian variance in the knee relative to Y's)
Aggregation: per-patient means, then the mean over patients (44 test patients) with a patient bootstrap 95% CI.
Subsets: all 45 pairs, and the 34 pairs that pass the train/val alignment cutoff (NCC ≥ 0.8).
Statistics: paired Wilcoxon over patients for M3 vs M2, M3 vs M1, M2 vs M1, each network vs the Gaussian blur.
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
import pywt
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.stats import wilcoxon
from skimage.feature import canny

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dipmri.classical import apply as classical_apply, hf_axis  # noqa: E402
from dipmri.data import patient_of  # noqa: E402
from dipmri.metrics import psnr, ssim  # noqa: E402
from dipmri.models import Restorer  # noqa: E402

OUT = ROOT / "results/test"
PRED = ROOT / "runs/test_eval/preds"
CLASSICAL = ["gaussian", "butterworth", "wiener", "directional", "nlm", "wavelet", "median"]
CL_LABEL = {"gaussian": "Gaussian blur", "butterworth": "Butterworth", "wiener": "Wiener", "directional": "one-axis low-pass",
            "nlm": "non-local means", "wavelet": "wavelet", "median": "median"}
NETS = {"M1": "m1_reg3p_s0", "M2": "m2_reg3p_s0", "M3": "m3_reg3p_s0",
        "abl G": "abl_G_3p", "abl H": "abl_H_3p", "abl D": "abl_D_3p", "abl G+H": "abl_GH_3p",
        "abl G+D": "abl_GD_3p", "abl H+D": "abl_HD_3p", "ctrl random": "ctrl_random_3p",
        "ctrl learnable": "ctrl_learnstem_3p"}
NETS.update({f"small{f} {m} s{s}": f"small{f}_{m.lower()}_s{s}" for f in (10, 25) for m in ("M2", "M3") for s in range(3)})
SAVE = {"input", "Gaussian blur", "M1", "M2", "M3"}  # predictions kept on disk for figures
HIGHER = dict(psnr=1, psnr_knee=1, psnr_bg=1, ssim=1, mae=0, nrmse=0, hfen=0, gmsd=0, edge_f1=1,
              spec_low=0, spec_mid=0, spec_high=0, spec_ud=0, spec_lr=0, wav1=0, wav2=0, wav3=0,
              ghost_pct=0, ghost_band_pct=0, sharpness=None)  # sharpness: closer to 1 is better
G = {}


# ---------------------------------------------------------------- GPU metrics
def log_kernel(sigma=1.5, device=None):
    r = int(np.ceil(4 * sigma)); t = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(t, t, indexing="ij"); r2 = xx ** 2 + yy ** 2
    k = (r2 - 2 * sigma ** 2) / sigma ** 4 * torch.exp(-r2 / (2 * sigma ** 2))
    return (k - k.mean()).view(1, 1, *k.shape)


def freq_masks(n, device):
    f = torch.fft.fftfreq(n, device=device) * 2
    fy, fx = f[:, None].expand(n, n), f[None, :].expand(n, n)
    r = torch.hypot(fy, fx)
    m = {"spec_low": r <= 0.1, "spec_mid": (r > 0.1) & (r <= 0.3), "spec_high": r > 0.3,
         "spec_ud": (fy.abs() > 0.3) & (fx.abs() <= 0.3), "spec_lr": (fx.abs() > 0.3) & (fy.abs() <= 0.3)}
    return {k: v.float() for k, v in m.items()}


@torch.no_grad()
def gpu_metrics(p, y, knee, bg, logk, fm):
    out = dict(psnr=psnr(p, y), psnr_knee=psnr(p, y, mask=knee), psnr_bg=psnr(p, y, mask=bg), ssim=ssim(p, y),
               mae=(p - y).abs().mean((1, 2, 3)),
               nrmse=(p - y).flatten(1).norm(dim=1) / y.flatten(1).norm(dim=1).clamp_min(1e-8))
    pad = logk.shape[-1] // 2
    lp = F.conv2d(F.pad(p, (pad,) * 4, mode="reflect"), logk)
    ly = F.conv2d(F.pad(y, (pad,) * 4, mode="reflect"), logk)
    out["hfen"] = (lp - ly).flatten(1).norm(dim=1) / ly.flatten(1).norm(dim=1).clamp_min(1e-8)
    pw = torch.tensor([[1., 0., -1.]] * 3, device=p.device) / 3
    w = torch.stack([pw, pw.T]).unsqueeze(1)
    gm = lambda t: F.conv2d(F.pad(t, (1,) * 4, mode="replicate"), w).norm(dim=1)
    gp, gy = gm(p), gm(y)
    c = 0.0026
    out["gmsd"] = ((2 * gp * gy + c) / (gp ** 2 + gy ** 2 + c)).flatten(1).std(dim=1)
    Fp, Fy = torch.fft.fft2(p[:, 0]), torch.fft.fft2(y[:, 0])
    d2, y2 = (Fp - Fy).abs() ** 2, Fy.abs() ** 2
    for k, m in fm.items():
        out[k] = (d2 * m).sum((1, 2)) / (y2 * m).sum((1, 2)).clamp_min(1e-12)
    return {k: v.float().cpu().numpy() for k, v in out.items()}


# ---------------------------------------------------------------- CPU metrics (forked workers read G)
def air_masks(x, knee):
    real = ndi.binary_erosion(x != 0, iterations=2)
    air = real & ~ndi.binary_dilation(knee, iterations=8)
    rows, cols = knee.any(1), knee.any(0)
    return air, air & (rows[:, None] | cols[None, :])


def lap_var(img, m):
    return float(ndi.laplace(img)[m].var()) if m.sum() > 50 else np.nan


def edge_f1(p, y, region):
    ep = canny(p, sigma=2, low_threshold=G["canny"][0], high_threshold=G["canny"][1]) & region
    ey = canny(y, sigma=2, low_threshold=G["canny"][0], high_threshold=G["canny"][1]) & region
    if ey.sum() < 20:
        return np.nan
    prec = (ep & ndi.binary_dilation(ey)).sum() / max(ep.sum(), 1)
    rec = (ey & ndi.binary_dilation(ep)).sum() / ey.sum()
    return 2 * prec * rec / max(prec + rec, 1e-12)


def wav_err(p, y):
    cp, cy = pywt.wavedec2(p, "db2", level=3), pywt.wavedec2(y, "db2", level=3)
    out = {}
    for lev in (1, 2, 3):  # coefficient list: [cA3, level3, level2, level1]
        a, b = cp[-lev], cy[-lev]
        num = sum(((u - v) ** 2).sum() for u, v in zip(a, b)); den = sum((v ** 2).sum() for v in b)
        out[f"wav{lev}"] = float(np.sqrt(num / max(den, 1e-12)))
    return out


def cpu_metrics(idx):
    rows = []
    for i in idx:
        p, y, x, kn = G["p"][i].astype(np.float64), G["y"][i].astype(np.float64), G["x"][i], G["knee"][i]
        air, band = G["air"][i]
        kb = p[kn].mean() if kn.any() else np.nan
        r = dict(edge_f1=edge_f1(p, y, G["edge_region"][i]),
                 ghost_pct=100 * p[air].mean() / kb if air.sum() > 50 else np.nan,
                 ghost_band_pct=100 * p[band].mean() / kb if band.sum() > 50 else np.nan,
                 sharpness=lap_var(p, kn) / G["ylap"][i])
        r.update(wav_err(p, y))
        rows.append(r)
    return idx, rows


def classical_job(args):
    method, params, idx = args
    return idx, np.stack([np.clip(classical_apply(method, G["x"][i].astype(np.float64), params,
                                                  axis_hint=G["axes"][G["pair"][i]]), 0, 1) for i in idx])


def chunks(n, size=24):
    return [np.arange(i, min(i + size, n)) for i in range(0, n, size)]


# ---------------------------------------------------------------- predictions
@torch.no_grad()
def predict(run, x, batch=64):
    ck = torch.load(ROOT / "runs" / run / "best.pt", map_location=x.device, weights_only=False)
    m = Restorer(**ck["cfg"]["model"]).to(x.device); m.load_state_dict(ck["model"]); m.eval()
    out = []
    for i in range(0, len(x), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(m(x[i:i + batch]).float().clamp(0, 1))
    return torch.cat(out)[:, 0].cpu().numpy(), int(ck["it"])


# ---------------------------------------------------------------- statistics
def boot_ci(v, n=2000, seed=0):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    rs = np.random.RandomState(seed)
    m = np.array([v[rs.randint(0, len(v), len(v))].mean() for _ in range(n)])
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compare(pat, A, B, metrics):
    rows = []
    for k in metrics:
        a, b = pat.loc[A][k], pat.loc[B][k].reindex(pat.loc[A].index)
        ok = a.notna() & b.notna(); a, b = a[ok], b[ok]
        if HIGHER[k] is None:
            diff = (b - 1).abs() - (a - 1).abs()
        else:
            diff = (a - b) if HIGHER[k] else (b - a)  # > 0 = A better
        mean, lo, hi = boot_ci(diff)
        p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
        rows.append(dict(A=A, B=B, metric=k, mean_A=a.mean(), mean_B=b.mean(), A_better_by=mean, ci_lo=lo, ci_hi=hi,
                         patients_A_better=float((diff > 0).mean()), n_patients=len(diff), p_wilcoxon=p))
    return rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing test evaluation")
    ap.add_argument("--smoke", type=int, default=0, help="dry run on the first N VAL slices -> scratch dir (no test)")
    ap.add_argument("--smoke-out", default="/tmp/dip_eval_smoke")
    a = ap.parse_args()
    global OUT, PRED
    split = "test"
    if a.smoke:
        OUT = Path(a.smoke_out); PRED = OUT / "preds"; split = "val"
    if (OUT / "per_slice.csv").exists() and not a.force:
        sys.exit(f"{OUT}/per_slice.csv exists: the test set has already been evaluated (use --force to redo).")
    OUT.mkdir(parents=True, exist_ok=True); PRED.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *s: print(f"[{time.time() - t0:6.0f}s]", *s, flush=True)
    dev = "cuda"

    d = np.load(ROOT / f"data/processed/{split}.npz")
    sl = slice(0, a.smoke or None)
    x, y, knee, pair, kk = (d["x"][sl].astype(np.float32), d["y"][sl].astype(np.float32), d["knee"][sl],
                            d["pair"][sl], d["k"][sl])
    n = len(x)
    patient = np.array([patient_of(p) for p in pair])
    man = pd.read_csv(ROOT / "data/processed/manifest.csv")
    passes = man[man.set == split].set_index("pair").passes_cutoff.to_dict()
    cutoff = np.array([bool(passes[p]) for p in pair])
    log(f"{split}: {n} slices, {len(set(pair))} pairs, {len(set(patient))} patients; "
        f"{cutoff.sum()} slices / {len(set(pair[cutoff]))} pairs pass the alignment cutoff")

    # fixed beforehand: severity cut points = val terciles of input NRMSE
    v = np.load(ROOT / "data/processed/val.npz")
    vx, vy = v["x"].astype(np.float32), v["y"].astype(np.float32)
    vsev = np.linalg.norm((vx - vy).reshape(len(vx), -1), axis=1) / np.linalg.norm(vy.reshape(len(vy), -1), axis=1)
    q = np.quantile(vsev, [1 / 3, 2 / 3]); del vx, vy, v
    sev = np.linalg.norm((x - y).reshape(n, -1), axis=1) / np.linalg.norm(y.reshape(n, -1), axis=1)
    tercile = np.where(sev <= q[0], "mild", np.where(sev <= q[1], "moderate", "severe"))
    log(f"severity cut points (val terciles) {np.round(q, 4)}; test counts {pd.Series(tercile).value_counts().to_dict()}")

    # masks shared by all methods
    bg = np.stack([~ndi.binary_dilation(m, iterations=8) for m in knee])
    G.update(x=x, y=y, knee=knee, pair=pair, canny=(0.04, 0.08),
             air=[air_masks(x[i], knee[i]) for i in range(n)],
             edge_region=np.stack([ndi.binary_dilation(m, iterations=3) for m in knee]),
             ylap=np.array([lap_var(y[i].astype(np.float64), knee[i]) for i in range(n)]))
    votes = {}
    for xi, pr in zip(x, pair):
        votes.setdefault(pr, []).append(hf_axis(xi.astype(np.float64)) == "ud")
    G["axes"] = {pr: ("ud" if np.mean(vv) >= 0.5 else "lr") for pr, vv in votes.items()}

    # ---- predictions
    best = {b["method"]: b for b in json.loads((ROOT / "results/classical/val_best.json").read_text())}
    preds, info = {"input": x}, {"input": dict(kind="input", source="X", setting="-")}
    with Pool(a.workers) as pool:
        for m in CLASSICAL:
            out = np.zeros_like(x)
            for idx, o in pool.imap_unordered(classical_job, [(m, best[m]["params"], c) for c in chunks(n)]):
                out[idx] = o
            preds[CL_LABEL[m]] = out
            info[CL_LABEL[m]] = dict(kind="classical", source=m, setting=best[m]["setting"])
            log(f"classical {m} ({best[m]['setting']}) done")
    xt = torch.from_numpy(x).unsqueeze(1).to(dev)
    for lab, run in NETS.items():
        if not (ROOT / "runs" / run / "best.pt").exists():
            log(f"SKIP {lab}: runs/{run}/best.pt missing"); continue
        preds[lab], it = predict(run, xt)
        kind = "network" if lab in ("M1", "M2", "M3") else ("ablation" if lab.startswith(("abl", "ctrl")) else "small_data")
        info[lab] = dict(kind=kind, source=run, setting=f"best.pt @ it {it}")
    del xt; torch.cuda.empty_cache()
    log(f"predicted {len(preds)} methods")
    for lab in SAVE & set(preds):
        np.save(PRED / f"{lab.replace(' ', '_')}.npy", preds[lab].astype(np.float16))

    # ---- metrics
    yt = torch.from_numpy(y).unsqueeze(1).to(dev)
    kt = torch.from_numpy(knee).unsqueeze(1).to(dev); bt = torch.from_numpy(bg).unsqueeze(1).to(dev)
    logk, fm = log_kernel(device=dev), freq_masks(256, dev)
    frames = []
    for lab, p in preds.items():
        pt = torch.from_numpy(p).unsqueeze(1).to(dev)
        gm = {}
        for i in range(0, n, 128):
            for k_, v_ in gpu_metrics(pt[i:i + 128], yt[i:i + 128], kt[i:i + 128], bt[i:i + 128], logk, fm).items():
                gm.setdefault(k_, []).append(v_)
        gm = {k_: np.concatenate(v_) for k_, v_ in gm.items()}
        G["p"] = p
        cm = [None] * n
        with Pool(a.workers) as pool:  # fork after G["p"] is set
            for idx, rows in pool.imap_unordered(cpu_metrics, chunks(n)):
                for i, r in zip(idx, rows):
                    cm[i] = r
        frames.append(pd.DataFrame(dict(method=lab, kind=info[lab]["kind"], pair=pair, patient=patient, k=kk,
                                        severity=sev, tercile=tercile, passes_cutoff=cutoff, **gm))
                      .join(pd.DataFrame(cm)))
        log(f"metrics {lab}: psnr {gm['psnr'].mean():.3f}")
    ps = pd.concat(frames, ignore_index=True)
    ps.to_csv(OUT / "per_slice.csv", index=False)
    (OUT / "methods.json").write_text(json.dumps(info, indent=2))

    # ---- aggregation: per-patient means, then mean over patients with bootstrap CI
    mets = list(HIGHER)
    order = list(preds)
    summary = {}
    for sub, mask in [("all", np.ones(len(ps), bool)), ("cutoff", ps.passes_cutoff.values)]:
        pat = ps[mask].groupby(["method", "patient"])[mets].mean()
        rows = []
        for mth in order:
            r = dict(method=mth, kind=info[mth]["kind"], setting=info[mth]["setting"],
                     n_patients=len(pat.loc[mth]), n_slices=int((ps[mask].method == mth).sum()))
            for k_ in mets:
                mean, lo, hi = boot_ci(pat.loc[mth][k_])
                r[k_], r[f"{k_}_lo"], r[f"{k_}_hi"] = mean, lo, hi
            rows.append(r)
        tab = pd.DataFrame(rows)
        tab.to_csv(OUT / f"table_{sub}.csv", index=False)
        tests = []
        for A, B in [("M3", "M2"), ("M3", "M1"), ("M2", "M1"), ("M1", "Gaussian blur"), ("M2", "Gaussian blur"),
                     ("M3", "Gaussian blur"), ("Gaussian blur", "input")]:
            if A in preds and B in preds:
                tests += compare(pat, A, B, mets)
        pd.DataFrame(tests).to_csv(OUT / f"tests_{sub}.csv", index=False)
        summary[sub] = {r["method"]: {k_: round(r[k_], 4) for k_ in ["psnr", "psnr_knee", "psnr_bg", "ssim", "edge_f1",
                                                                     "ghost_pct", "sharpness"]} for r in rows}
        summary[sub]["_n"] = dict(patients=int(rows[0]["n_patients"]), slices=int(rows[0]["n_slices"]))

    # severity (all pairs)
    byt = ps.groupby(["tercile", "method", "patient"])[["psnr", "psnr_knee", "psnr_bg", "ssim"]].mean() \
            .groupby(["tercile", "method"]).mean()
    byt.to_csv(OUT / "by_severity.csv")

    # small-data runs on test: M3 - M2 per seed (same rule as on val)
    pat_all = ps.groupby(["method", "patient"])["psnr"].mean()
    sd = {}
    for f in (10, 25):
        diffs = [pat_all.loc[f"small{f} M3 s{s}"].mean() - pat_all.loc[f"small{f} M2 s{s}"].mean()
                 for s in range(3) if f"small{f} M3 s{s}" in preds and f"small{f} M2 s{s}" in preds]
        sd[f"small{f}"] = dict(per_seed=[round(v_, 4) for v_ in diffs], mean=round(float(np.mean(diffs)), 4) if diffs else None,
                               criterion_met=bool(diffs and np.mean(diffs) >= 0.1 and all(v_ > 0 for v_ in diffs)))
    summary["small_data_m3_minus_m2_psnr"] = sd
    summary["severity_cutpoints_val"] = [float(v_) for v_ in q]
    summary["canny_thresholds"] = list(G["canny"])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # ---- figures
    figures(ps, preds, x, y, knee, pair, patient, sev, kk, order)

    pd.set_option("display.width", 220)
    t = pd.read_csv(OUT / "table_all.csv")
    print("\nTEST, all pairs (mean over patients)\n",
          t[["method", "psnr", "psnr_lo", "psnr_hi", "psnr_knee", "psnr_bg", "ssim", "hfen", "gmsd", "edge_f1",
             "ghost_pct", "sharpness"]].round(4).to_string(index=False))
    tt = pd.read_csv(OUT / "tests_all.csv")
    print("\nM3 vs M2 (A_better_by > 0 = M3 better)\n",
          tt[(tt.A == "M3") & (tt.B == "M2")][["metric", "A_better_by", "ci_lo", "ci_hi", "patients_A_better",
                                               "p_wilcoxon"]].round(4).to_string(index=False))
    print("\nsmall data:", json.dumps(sd, default=float))
    log(f"-> {OUT}")

    if a.wandb:
        log_wandb(ps, info, order)


def figures(ps, preds, x, y, knee, pair, patient, sev, kk, order):
    # panel rule (fixed before looking at outputs): rank patients by mean input severity, take 8 evenly spaced
    # from mildest to most severe; in each, the slice with the largest knee area (joint level).
    pat_sev = pd.Series(sev).groupby(patient).mean().sort_values()
    pick_p = pat_sev.index[np.linspace(0, len(pat_sev) - 1, 8).round().astype(int)]
    area = knee.sum((1, 2))
    idx = [int(np.where(patient == p_)[0][np.argmax(area[patient == p_])]) for p_ in pick_p]
    cols = [c for c in ["input", "Gaussian blur", "M1", "M2", "M3"] if c in preds]
    pd.DataFrame(dict(slot=range(8), patient=pick_p, pair=pair[idx], k=kk[idx], severity=sev[idx])) \
        .to_csv(OUT / "panel_slices.csv", index=False)

    def crop_box(i, s=96):
        cy, cx = ndi.center_of_mass(knee[i])
        y0 = int(np.clip(cy - s / 2, 0, 256 - s)); x0 = int(np.clip(cx - s / 2, 0, 256 - s))
        return y0, x0, s

    def ps_db(p_, i):
        return 10 * np.log10(1 / max(((p_ - y[i]) ** 2).mean(), 1e-12))

    for name, zoom, err in [("panel_full", False, False), ("panel_zoom", True, False), ("panel_error", False, True)]:
        cc = cols + ([] if err else ["Y"])
        fig, axs = plt.subplots(len(idx), len(cc), figsize=(2.1 * len(cc), 2.2 * len(idx)))
        for r, i in enumerate(idx):
            y0, x0, s = crop_box(i)
            for c, col in enumerate(cc):
                ax = axs[r, c]
                img = y[i] if col == "Y" else preds[col][i]
                if err:
                    ax.imshow(np.abs(img - y[i]), cmap="magma", vmin=0, vmax=0.15)
                else:
                    ax.imshow(img[y0:y0 + s, x0:x0 + s] if zoom else img, cmap="gray", vmin=0, vmax=1)
                    if not zoom and col == "input":
                        ax.add_patch(plt.Rectangle((x0, y0), s, s, fill=False, ec="yellow", lw=0.8))
                t = col if r == 0 else ""
                if col != "Y":
                    t = (t + "\n" if t else "") + f"{ps_db(img, i):.2f} dB"
                if c == 0:
                    ax.set_ylabel(f"{pair[i][:12]} k{kk[i]}\nsev {sev[i]:.2f}", fontsize=7)
                ax.set_title(t, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
        ttl = {"panel_full": "Test panel (8 patients, mild → severe by input error); yellow box = zoom region",
               "panel_zoom": "Same slices, 96×96 zoom on the knee centre (0.7 mm/px → 6.7 cm)",
               "panel_error": "|prediction − Y| (0 → 0.15); dB = full-image PSNR"}[name]
        fig.suptitle(ttl, fontsize=10); fig.tight_layout(rect=[0, 0, 1, 0.975]); fig.savefig(OUT / f"{name}.png", dpi=110); plt.close(fig)

    # main methods: paired gain over the input per patient, with 95% bootstrap CI
    pat = ps.groupby(["method", "patient"])[["psnr", "psnr_knee", "psnr_bg"]].mean()
    kinds = ps.groupby("method").kind.first()
    main_m = [m for m in ["median", "wavelet", "non-local means", "one-axis low-pass", "Wiener", "Butterworth",
                          "Gaussian blur", "M1", "M2", "M3"] if m in set(ps.method)]
    npat = ps.patient.nunique()
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    col = {"classical": "#f47230", "network": "#257de0"}
    rows = []
    for ax, k_, ttl in [(axs[0], "psnr", "full image"), (axs[1], "psnr_knee", "inside the knee"),
                        (axs[2], "psnr_bg", "background")]:
        for j, m in enumerate(main_m):
            mean, lo, hi = boot_ci(pat.loc[m][k_] - pat.loc["input"][k_].reindex(pat.loc[m].index))
            rows.append(dict(method=m, metric=k_, gain_over_input=mean, ci_lo=lo, ci_hi=hi))
            ax.errorbar(mean, j, xerr=[[mean - lo], [hi - mean]], fmt="o", ms=7, capsize=3,
                        color="#00b894" if m == "M3" else col[kinds[m]])
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_title(f"PSNR gain over input, {ttl} (dB)", loc="left", fontsize=10); ax.grid(axis="x", color="#eeeeee")
    axs[0].set_yticks(range(len(main_m)), main_m)
    pd.DataFrame(rows).to_csv(OUT / "gain_over_input.csv", index=False)
    fig.suptitle(f"Test set ({npat} patients): improvement over doing nothing, mean over patients with 95% bootstrap CI",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "methods_ci.png", dpi=130); plt.close(fig)


def log_wandb(ps, info, order):
    import wandb
    import yaml
    from dipmri.train import log_test
    tab = pd.read_csv(OUT / "table_all.csv").set_index("method")
    mets = [k for k in HIGHER]
    for lab in order:
        src = info[lab]
        vals = {k: float(tab.loc[lab, k]) for k in mets}
        try:
            if src["kind"] in ("network", "ablation", "small_data"):
                log_test(ROOT / "runs" / src["source"], vals)
            elif src["kind"] == "classical" or lab == "input":
                m = "identity" if lab == "input" else src["source"]
                wid = (ROOT / f"results/classical/wandb_id_{m}.txt").read_text().strip()
                w = yaml.safe_load((ROOT / "runs/m2_reg3p_s0/config.yaml").read_text())["wandb"]
                run = wandb.init(project=w["project"], entity=w["entity"], id=wid, resume="must", mode=w["mode"],
                                 dir=str(ROOT / "results/classical"))
                run.summary.update({f"test/{k}": v for k, v in vals.items()}); run.finish()
            print("wandb test/* logged:", lab, flush=True)
        except Exception as e:  # never lose the local results over a logging problem
            print(f"wandb FAILED for {lab}: {e}", flush=True)


if __name__ == "__main__":
    main()
