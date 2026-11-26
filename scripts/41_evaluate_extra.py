"""Extra seeds + FFT-loss runs (2026-11-26): score them with exactly the Phase 6 metrics (helpers imported from
scripts/40_evaluate.py), WITHOUT touching results/test/. User chose (2026-11-26) to evaluate these new runs on test too.

    CUDA_VISIBLE_DEVICES=3 python scripts/41_evaluate_extra.py --split val    -> results/extra/val/
    CUDA_VISIBLE_DEVICES=3 python scripts/41_evaluate_extra.py --split test   -> results/extra/test/

Methods: input, Gaussian blur (val-best setting), M1/M2/M3 seeds 0-2 (setup B), M2+FFT / M3+FFT (seed 0).
Seed means ("M2 mean3"): per-slice metrics averaged over the 3 seeds (NOT an ensemble of predictions).
Check (test): input, blur and the seed-0 models must reproduce results/test/per_slice.csv exactly.
Nothing is tuned here; checkpoints = each run's best.pt (chosen on val).
"""
import argparse
import importlib.util
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ev", ROOT / "scripts/40_evaluate.py")
E = importlib.util.module_from_spec(spec); sys.modules["ev"] = E; spec.loader.exec_module(E)

RUNS = {f"M{m} s{s}": f"m{m}_reg3p_s{s}" for m in (1, 2, 3) for s in (0, 1, 2)}
RUNS.update({"M2+FFT s0": "m2_fft3p_s0", "M3+FFT s0": "m3_fft3p_s0"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = ROOT / "results/extra" / a.split
    if (out / "per_slice.csv").exists() and not a.force:
        raise SystemExit(f"{out}/per_slice.csv exists (use --force)")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *s: print(f"[{time.time() - t0:6.0f}s]", *s, flush=True)
    dev, G = "cuda", E.G

    # ---- data + masks: identical to 40_evaluate.main
    d = np.load(ROOT / f"data/processed/{a.split}.npz")
    x, y, knee, pair, kk = d["x"].astype(np.float32), d["y"].astype(np.float32), d["knee"], d["pair"], d["k"]
    n = len(x)
    patient = np.array([E.patient_of(p) for p in pair])
    man = pd.read_csv(ROOT / "data/processed/manifest.csv")
    passes = man[man.set == a.split].set_index("pair").passes_cutoff.to_dict()
    cutoff = np.array([bool(passes.get(p, True)) for p in pair])
    v = np.load(ROOT / "data/processed/val.npz")
    vx, vy = v["x"].astype(np.float32), v["y"].astype(np.float32)
    vsev = np.linalg.norm((vx - vy).reshape(len(vx), -1), axis=1) / np.linalg.norm(vy.reshape(len(vy), -1), axis=1)
    q = np.quantile(vsev, [1 / 3, 2 / 3]); del vx, vy, v
    sev = np.linalg.norm((x - y).reshape(n, -1), axis=1) / np.linalg.norm(y.reshape(n, -1), axis=1)
    tercile = np.where(sev <= q[0], "mild", np.where(sev <= q[1], "moderate", "severe"))
    log(f"{a.split}: {n} slices, {len(set(pair))} pairs, {len(set(patient))} patients")
    bg = np.stack([~ndi.binary_dilation(m, iterations=8) for m in knee])
    G.update(x=x, y=y, knee=knee, pair=pair, canny=(0.04, 0.08),
             air=[E.air_masks(x[i], knee[i]) for i in range(n)],
             edge_region=np.stack([ndi.binary_dilation(m, iterations=3) for m in knee]),
             ylap=np.array([E.lap_var(y[i].astype(np.float64), knee[i]) for i in range(n)]))
    votes = {}
    for xi, pr in zip(x, pair):
        votes.setdefault(pr, []).append(E.hf_axis(xi.astype(np.float64)) == "ud")
    G["axes"] = {pr: ("ud" if np.mean(vv) >= 0.5 else "lr") for pr, vv in votes.items()}

    # ---- predictions
    best = {b["method"]: b for b in json.loads((ROOT / "results/classical/val_best.json").read_text())}
    preds, info = {"input": x}, {"input": dict(source="X", setting="-")}
    with Pool(a.workers) as pool:
        o = np.zeros_like(x)
        for idx, r in pool.imap_unordered(E.classical_job, [("gaussian", best["gaussian"]["params"], c) for c in E.chunks(n)]):
            o[idx] = r
    preds["Gaussian blur"] = o; info["Gaussian blur"] = dict(source="gaussian", setting=best["gaussian"]["setting"])
    xt = torch.from_numpy(x).unsqueeze(1).to(dev)
    for lab, run in RUNS.items():
        if not (ROOT / "runs" / run / "best.pt").exists():
            raise SystemExit(f"runs/{run}/best.pt missing")
        preds[lab], it = E.predict(run, xt)
        info[lab] = dict(source=run, setting=f"best.pt @ it {it}")
    del xt; torch.cuda.empty_cache()
    log(f"predicted {len(preds)} methods")

    # ---- metrics (same code path as Phase 6)
    yt = torch.from_numpy(y).unsqueeze(1).to(dev)
    kt = torch.from_numpy(knee).unsqueeze(1).to(dev); bt = torch.from_numpy(bg).unsqueeze(1).to(dev)
    logk, fm = E.log_kernel(device=dev), E.freq_masks(256, dev)
    frames = []
    for lab, p in preds.items():
        pt = torch.from_numpy(p).unsqueeze(1).to(dev)
        gm = {}
        for i in range(0, n, 128):
            for k_, v_ in E.gpu_metrics(pt[i:i + 128], yt[i:i + 128], kt[i:i + 128], bt[i:i + 128], logk, fm).items():
                gm.setdefault(k_, []).append(v_)
        gm = {k_: np.concatenate(v_) for k_, v_ in gm.items()}
        G["p"] = p
        cm = [None] * n
        with Pool(a.workers) as pool:
            for idx, rows in pool.imap_unordered(E.cpu_metrics, E.chunks(n)):
                for i, r in zip(idx, rows):
                    cm[i] = r
        frames.append(pd.DataFrame(dict(method=lab, pair=pair, patient=patient, k=kk, severity=sev, tercile=tercile,
                                        passes_cutoff=cutoff, **gm)).join(pd.DataFrame(cm)))
        log(f"metrics {lab}: psnr {gm['psnr'].mean():.3f}")
    ps = pd.concat(frames, ignore_index=True)
    mets = list(E.HIGHER)
    # seed means: per-slice metric averaged over seeds 0-2
    for m in (1, 2, 3):
        s3 = ps[ps.method.isin([f"M{m} s{s}" for s in range(3)])]
        mean3 = s3.groupby(["pair", "k"], sort=False)[mets].mean().reset_index()
        base = ps[ps.method == f"M{m} s0"].drop(columns=mets).merge(mean3, on=["pair", "k"])
        frames.append(base.assign(method=f"M{m} mean3"))
        info[f"M{m} mean3"] = dict(source=f"m{m}_reg3p_s0..2", setting="per-slice metrics averaged over 3 seeds")
    ps = pd.concat(frames, ignore_index=True)
    ps.to_csv(out / "per_slice.csv", index=False)
    (out / "methods.json").write_text(json.dumps(info, indent=2))

    # ---- check against Phase 6 (test only)
    summary = {}
    if a.split == "test":
        old = pd.read_csv(ROOT / "results/test/per_slice.csv")
        chk = {}
        for new_lab, old_lab in [("input", "input"), ("Gaussian blur", "Gaussian blur"), ("M1 s0", "M1"), ("M2 s0", "M2"), ("M3 s0", "M3")]:
            A = ps[ps.method == new_lab].set_index(["pair", "k"])[["psnr", "ssim", "edge_f1"]]
            B = old[old.method == old_lab].set_index(["pair", "k"])[["psnr", "ssim", "edge_f1"]].reindex(A.index)
            chk[new_lab] = float(np.nanmax(np.abs(A.values - B.values)))
        summary["max_abs_diff_vs_phase6"] = chk
        log("check vs Phase 6 (max |diff| psnr/ssim/edge_f1):", chk)

    # ---- aggregation + statistics (patient level, as in Phase 6)
    order = list(dict.fromkeys(ps.method))
    pairs = [(f"M3 s{s}", f"M2 s{s}") for s in range(3)] + [("M3 mean3", "M2 mean3"), ("M2 mean3", "M1 mean3"),
             ("M3 mean3", "M1 mean3"), ("M1 mean3", "Gaussian blur"), ("M2 mean3", "Gaussian blur"),
             ("M3 mean3", "Gaussian blur"), ("M2+FFT s0", "M2 s0"), ("M3+FFT s0", "M3 s0"), ("M3+FFT s0", "M2+FFT s0"),
             ("M2+FFT s0", "M2 mean3"), ("M3+FFT s0", "M3 mean3")]
    for sub, mask in [("all", np.ones(len(ps), bool)), ("cutoff", ps.passes_cutoff.values)]:
        pat = ps[mask].groupby(["method", "patient"])[mets].mean()
        rows = []
        for mth in order:
            r = dict(method=mth, setting=info[mth]["setting"], n_patients=len(pat.loc[mth]))
            for k_ in mets:
                r[k_], r[f"{k_}_lo"], r[f"{k_}_hi"] = E.boot_ci(pat.loc[mth][k_])
            rows.append(r)
        pd.DataFrame(rows).to_csv(out / f"table_{sub}.csv", index=False)
        tests = sum((E.compare(pat, A, B, mets) for A, B in pairs), [])
        pd.DataFrame(tests).to_csv(out / f"tests_{sub}.csv", index=False)
        summary[sub] = {r["method"]: {k_: round(r[k_], 4) for k_ in ["psnr", "psnr_knee", "psnr_bg", "ssim", "edge_f1",
                                                                     "ghost_pct", "sharpness"]} for r in rows}
        summary[sub]["tests_psnr"] = {f"{t['A']} - {t['B']}": dict(diff=round(t["A_better_by"], 4),
                                      ci=[round(t["ci_lo"], 4), round(t["ci_hi"], 4)],
                                      patients_A_better=round(t["patients_A_better"], 3), p=float(t["p_wilcoxon"]))
                                      for t in tests if t["metric"] == "psnr"}
    pat = ps.groupby(["method", "patient"])["psnr"].mean()
    d3 = [pat.loc[f"M3 s{s}"].mean() - pat.loc[f"M2 s{s}"].mean() for s in range(3)]
    summary["m3_minus_m2_psnr_per_seed"] = [round(v_, 4) for v_ in d3]
    summary["m3_minus_m2_criterion_met"] = bool(np.mean(d3) >= 0.1 and all(v_ > 0 for v_ in d3))
    byt = ps.groupby(["tercile", "method", "patient"])[["psnr", "psnr_knee", "psnr_bg", "ssim"]].mean() \
            .groupby(["tercile", "method"]).mean()
    byt.to_csv(out / "by_severity.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    t = pd.read_csv(out / "table_all.csv")
    pd.set_option("display.width", 220)
    print(t[["method", "psnr", "psnr_lo", "psnr_hi", "psnr_knee", "psnr_bg", "ssim", "edge_f1", "ghost_pct",
             "sharpness"]].round(4).to_string(index=False))
    print(json.dumps(summary["all"]["tests_psnr"], indent=1, default=float))
    print("M3-M2 per seed", summary["m3_minus_m2_psnr_per_seed"], "criterion met:", summary["m3_minus_m2_criterion_met"])
    log(f"-> {out}")


if __name__ == "__main__":
    main()
