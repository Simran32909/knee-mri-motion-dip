"""Pair-quality check: how well X (motion scan) and Y (rescan) line up, per training pair.
Training cohort only (test pairs are never read here). Candidate subset = PD-FS transverse (incl. q), same shape.

    python scripts/02_pair_quality.py [--workers 8]   ->  data/pair_quality.csv

Per pair: NCC (correlation inside the knee mask) on every slice with >=5% tissue -> median / min,
plus mid-slice NCC, number of usable slices, voxel size. NCC 1 = identical up to brightness;
motion lowers it a little, a shift between the two scans lowers it a lot.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dipmri.data import pair_slices  # noqa: E402


def score(r):
    try:
        x, y, fg, k = pair_slices(r["path_art"], r["path_clean"])
    except Exception as e:  # noqa: BLE001
        return dict(pair=r["pair"], error=str(e)[:200])
    if len(k) == 0:
        return dict(pair=r["pair"], n_slices=0)
    ncc = []
    for i in range(len(k)):
        a, b = x[i][fg[i]], y[i][fg[i]]
        ncc.append(float(np.corrcoef(a, b)[0, 1]))
    ncc = np.array(ncc)
    return dict(pair=r["pair"], n_slices=len(k), ncc_median=float(np.median(ncc)), ncc_min=float(ncc.min()),
                ncc_mid=float(ncc[len(ncc) // 2]), frac_slices_ncc_ge_0_9=float((ncc >= 0.9).mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    inv = pd.read_csv(ROOT / "data/inventory.csv", dtype={"series": str})
    d = inv[(inv.split == "train") & inv.sequence.str.contains("pd_tse_fs", na=False) & (inv.plane == "transection")
            & inv.same_shape].copy()
    d["pair"] = d.patient + "_transection_" + d.series
    rows = d[["pair", "patient", "path_art", "path_clean", "sequence", "shape_art", "zooms_art"]].to_dict("records")
    print(f"{len(rows)} candidate training pairs", flush=True)
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, res in enumerate(ex.map(score, rows, chunksize=4)):
            out.append(res)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(rows)}", flush=True)
    q = d[["pair", "patient", "sequence", "shape_art", "zooms_art"]].merge(pd.DataFrame(out), on="pair")
    q.to_csv(ROOT / "data/pair_quality.csv", index=False)
    s = q.ncc_median.dropna()
    print(f"wrote data/pair_quality.csv: {len(q)} pairs, {int((q.n_slices == 0).sum())} with no usable slice")
    for t in (0.95, 0.9, 0.85, 0.8, 0.7):
        keep = q[q.ncc_median >= t]
        print(f"  median NCC >= {t}: keep {len(keep)} pairs / {keep.patient.nunique()} patients / "
              f"{int(keep.n_slices.sum())} slices")
