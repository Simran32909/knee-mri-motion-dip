"""Smoke test for the training code (PLAN.md §10). Uses ONLY the 2020-22 training cohort; never the test
cohort, never data/splits.json. Throwaway data goes to runs/smoke/data/.

    CUDA_VISIBLE_DEVICES=1 python scripts/29_smoke_test.py [--skip-units] [--rebuild]

1. unit checks: pyramid collapses back to the input, Gabor orientations, Gabor magnitude == skimage,
   PSNR/SSIM == skimage, augmentation with flip=off/angle=0 is the identity, parameter counts
2. build a tiny slice set from well-aligned PD-FS transverse training pairs (patient-disjoint train/val)
3. overfit 16 slices with M1, M2, M3 (target > 40 dB)
4. short M3 run with real settings (augmentation on), then stop/resume check
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dipmri.data import augment, pair_slices, save_split  # noqa: E402
from dipmri.features import DIPFeatures  # noqa: E402
from dipmri.metrics import psnr, ssim  # noqa: E402
from dipmri.models import Restorer, n_params  # noqa: E402
from dipmri.train import load_config, train  # noqa: E402

SMOKE = ROOT / "runs/smoke"
DATA = SMOKE / "data"
dev = "cuda"
results = {}


def check(name, ok, detail=""):
    results[name] = dict(ok=bool(ok), detail=detail)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def units():
    print("== 1. unit checks")
    from skimage.filters import gabor
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    rng = np.random.default_rng(0)
    f = DIPFeatures().to(dev)
    img = torch.from_numpy(rng.random((1, 1, 256, 256), dtype=np.float32)).to(dev)
    bands, low = f.pyramid(img)
    err = (f.collapse(bands, low) - img).abs().max().item()
    check("pyramid bands + low-pass rebuild the input", err < 1e-5, f"max err {err:.1e}")

    yy, xx = np.mgrid[:128, :128].astype(np.float32)
    want = {0: np.sin(2 * np.pi * 0.2 * xx), 90: np.sin(2 * np.pi * 0.2 * yy),     # | stripes, — stripes
            45: np.sin(2 * np.pi * 0.2 * (xx + yy) / np.sqrt(2)), 135: np.sin(2 * np.pi * 0.2 * (xx - yy) / np.sqrt(2))}
    ok = True
    for theta, s in want.items():
        d = f.D(torch.from_numpy(s.astype(np.float32)[None, None]).to(dev))[0, 4:8, 32:96, 32:96].mean((1, 2))  # narrow scale
        ok &= int(d.argmax()) == [0, 45, 90, 135].index(theta)
    check("Gabor: each stripe direction lights up its own filter", ok, "0°=| 45°=/ 90°=— 135°=\\ (skimage convention)")
    x = rng.random((96, 96)).astype(np.float32)
    re, im = gabor(x, frequency=0.2, theta=np.deg2rad(45), mode="reflect")
    ours = f.D(torch.from_numpy(x[None, None]).to(dev))[0, 5].cpu().numpy()
    e = np.abs(ours - np.hypot(re, im))[25:-25, 25:-25].max()
    check("Gabor magnitude equals skimage.filters.gabor (interior)", e < 1e-4, f"max err {e:.1e}")

    a = rng.random((4, 1, 128, 128)).astype(np.float32); b = np.clip(a + rng.normal(0, .05, a.shape), 0, 1).astype(np.float32)
    ta, tb = torch.from_numpy(a).to(dev), torch.from_numpy(b).to(dev)
    p_ref = [peak_signal_noise_ratio(a[i, 0], b[i, 0], data_range=1) for i in range(4)]
    s_ref = [structural_similarity(a[i, 0], b[i, 0], data_range=1, gaussian_weights=True, sigma=1.5,
                                   use_sample_covariance=False) for i in range(4)]
    ep = np.abs(psnr(tb, ta).cpu().numpy() - p_ref).max(); es = np.abs(ssim(tb, ta).cpu().numpy() - s_ref).max()
    check("PSNR / SSIM match skimage", ep < 1e-3 and es < 1e-3, f"PSNR err {ep:.1e}, SSIM err {es:.1e}")

    g = torch.Generator(device=dev).manual_seed(0)
    xo, yo, _ = augment(ta, tb, ta > 0.5, g, max_deg=0.0)
    # with max_deg=0 only flips happen: each sample equals itself or its left-right mirror
    same = [(torch.allclose(xo[i], ta[i], atol=1e-5) or torch.allclose(xo[i], ta[i].flip(-1), atol=1e-5)) and
            (torch.allclose(yo[i], tb[i], atol=1e-5) or torch.allclose(yo[i], tb[i].flip(-1), atol=1e-5)) for i in range(4)]
    check("augmentation: only left-right flips at 0°, same for X and Y", all(same))

    counts = {}
    for name, kw in {"M1": dict(residual=False), "M2": dict(), "M3": dict(inputs=["G", "H", "D"]),
                     "random-filter control": dict(inputs=["R"]), "learnable-stem control": dict(learn_stem=15)}.items():
        m = Restorer(**kw); counts[name] = n_params(m)
        print(f"     {name:24s} {counts[name]:,} params, {1 + (m.feats.n_channels if m.feats else 0) + (15 if kw.get('learn_stem') else 0)} input channels")
    d = (counts["M3"] - counts["M2"]) / counts["M2"]
    check("M3 differs from M2 only in the first conv (< 0.1% params)", d < 1e-3, f"+{d:.3%}")
    results["params"] = counts


def pick_pairs(n_needed=8, ncc_min=0.9):
    inv = pd.read_csv(ROOT / "data/inventory.csv")
    d = inv[(inv.split == "train") & inv.sequence.str.contains("pd_tse_fs", na=False) & (inv.plane == "transection")
            & inv.same_shape].sample(frac=1, random_state=7)
    got, seen_pat = [], set()
    for _, r in d.iterrows():
        if r.patient in seen_pat:
            continue
        x, y, fg, k = pair_slices(r.path_art, r.path_clean)
        if len(k) == 0:
            print(f"     {r.patient} series {r.series}: NO slice with ≥5% tissue — skipped "
                  f"(shape {r.shape_art}, voxel {r.zooms_art}) → check in pair-quality step", flush=True)
            continue
        mid = len(k) // 2
        a, b = x[mid][fg[mid]], y[mid][fg[mid]]
        ncc = float(np.corrcoef(a, b)[0, 1])
        print(f"     {r.patient} series {r.series}: {len(k)} slices kept, mid-slice NCC {ncc:.3f}", flush=True)
        if ncc >= ncc_min:
            got.append((f"{r.patient}_transection_{r.series}", x, y, fg, k)); seen_pat.add(r.patient)
        if len(got) == n_needed:
            return got
    return got


def build():
    print("== 2. build throwaway smoke data (training cohort only)")
    DATA.mkdir(parents=True, exist_ok=True)
    items = pick_pairs()
    mid = lambda it, n: tuple(v[len(it[4]) // 2 - n // 2: len(it[4]) // 2 - n // 2 + n] if i else v for i, v in enumerate(it))
    save_split(DATA / "overfit.npz", [mid(items[0], 8), mid(items[1], 8)])
    save_split(DATA / "train.npz", items[:6]); save_split(DATA / "val.npz", items[6:8])
    for s in ("overfit", "train", "val"):
        z = np.load(DATA / f"{s}.npz")
        print(f"     {s}: {len(z['k'])} slices from {len(set(z['pair']))} pairs, x range {z['x'].min():.2f}..{z['x'].max():.2f}")
    tr, va = set(np.load(DATA / "train.npz")["pair"]), set(np.load(DATA / "val.npz")["pair"])
    check("smoke train/val pairs are patient-disjoint", not ({p.split('_transection')[0] for p in tr} &
                                                           {p.split('_transection')[0] for p in va}))


def overfit():
    print("== 3. overfit 16 slices (target > 40 dB)")
    # M1 rebuilds the whole image from scratch (no identity start), so it needs a longer budget to reach 40 dB
    # on 16 slices; M2/M3 start as Ŷ = X and only learn the correction.
    for name, model, iters in [("M1", dict(inputs=[], residual=False), 6000), ("M2", dict(inputs=[], residual=True), 1500),
                               ("M3", dict(inputs=["G", "H", "D"], residual=True), 1500)]:
        cfg = load_config(ROOT / "configs/smoke_overfit.yaml", [f"name=overfit_{name}", f"train.iters={iters}",
                                                                 f"train.val_every={max(250, iters // 6)}"])
        cfg["model"].update(model)
        shutil.rmtree(SMOKE / cfg["name"], ignore_errors=True)
        t0 = time.time(); info = train(cfg, verbose=False)
        b = info["best"]
        check(f"{name} overfits 16 slices", b["psnr"] > 40,
              f"val PSNR {b['psnr_input']:.1f} → {b['psnr']:.1f} dB, SSIM {b['ssim']:.3f} @ it {b['it']}, "
              f"{info['it_per_s']:.1f} it/s, {time.time() - t0:.0f}s")
        results[f"overfit_{name}"] = info


def pipeline():
    print("== 4. short real-settings run (M3, augmentation on) + resume")
    shutil.rmtree(SMOKE / "pipeline", ignore_errors=True)
    cfg = load_config(ROOT / "configs/smoke_pipeline.yaml", ["name=pipeline", "train.iters=200"])
    info1 = train(cfg)
    cfg2 = load_config(ROOT / "configs/smoke_pipeline.yaml", ["name=pipeline", "train.iters=400"])
    info2 = train(cfg2)
    val = pd.read_csv(SMOKE / "pipeline/val.csv")
    files = sorted(p.name for p in (SMOKE / "pipeline").iterdir())
    check("resume continues from the saved iteration", list(val.it) == [200, 400], f"val rows at {list(val.it)}")
    check("run directory has config, logs, checkpoints, summary",
          {"config.yaml", "log.csv", "val.csv", "last.pt", "best.pt", "summary.json"} <= set(files), ", ".join(files))
    check("loss is finite", np.isfinite(pd.read_csv(SMOKE / "pipeline/log.csv").loss).all())
    ck = torch.load(SMOKE / "pipeline/best.pt", map_location="cpu", weights_only=False)
    check("feature normalisation stats are fitted and saved in the checkpoint",
          bool(ck["model"]["feats.fitted"]) and float(ck["model"]["feats.std"].min()) > 0)
    results["pipeline"] = info2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-units", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--skip-overfit", action="store_true")
    a = ap.parse_args()
    SMOKE.mkdir(parents=True, exist_ok=True)
    print("GPU:", torch.cuda.get_device_name(0))
    if not a.skip_units:
        units()
    if a.rebuild or not (DATA / "val.npz").exists():
        build()
    if not a.skip_overfit:
        overfit()
    pipeline()
    n_fail = sum(1 for v in results.values() if isinstance(v, dict) and v.get("ok") is False)
    print(f"\n== {n_fail} check(s) failed" if n_fail else "\n== all checks passed")
    (SMOKE / "smoke_report.json").write_text(json.dumps(results, indent=2, default=str))
