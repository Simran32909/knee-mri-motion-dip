"""Test B (2026-11-25): add sagittal + coronal PD-FS (incl. q-variant) training-cohort pairs to the TRAINING set.
Same pipeline as scripts/01_preprocess.py (0.7 mm, 256² crop/pad, Y shifted onto X, keep pairs with median
NCC after shift >= 0.8). Validation and test are NOT changed (transverse only), so A/B compare on the same val.

Patient rule (data/splits.json is read, never modified):
    patient in splits 'train'      -> its sag/cor pairs go to training
    patient in splits 'val'        -> its sag/cor pairs are EXCLUDED (no val knee may be seen in training)
    patient not in splits.json     -> training (training-cohort patient without a transverse candidate)
Test-cohort (2023) files are never read.

    python scripts/03_preprocess_extra_planes.py [--workers 24]
Writes data/processed/train_3plane.npz (= train.npz slices + new sag/cor slices, with a 'plane' array)
and data/processed/manifest_extra_planes.csv. Existing files are not touched.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dipmri.data import pair_slices  # noqa: E402

CUTOFF = 0.8
OUT = ROOT / "data/processed"


def work(r):
    try:
        x, y, fg, k, info = pair_slices(r["path_art"], r["path_clean"], align=True)
    except Exception as e:  # noqa: BLE001
        return r["pair"], None, dict(error=str(e)[:200])
    border = float(np.mean([f[0].any() or f[-1].any() or f[:, 0].any() or f[:, -1].any() for f in fg])) if len(k) else np.nan
    return r["pair"], (x.astype(np.float16), y.astype(np.float16), fg, k), dict(n_slices=len(k),
                                                                                 border_frac=border, **info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    inv = pd.read_csv(ROOT / "data/inventory.csv", dtype={"series": str})
    d = inv[inv.sequence.str.contains("pd_tse_fs", na=False) & inv.plane.isin(["sagittal", "coronal"])
            & inv.same_shape & (inv.split == "train")].copy()
    d["pair"] = d.patient + "_" + d.plane + "_" + d.series
    assert d.pair.is_unique
    sp = json.loads((ROOT / "data/splits.json").read_text())
    tr, va = set(sp["train"]), set(sp["val"])
    d["set"] = np.where(d.patient.isin(va), "excluded_val_patient",
                        np.where(d.patient.isin(tr), "train", "train_new_patient"))
    print(d.groupby(["plane", "set"]).size().to_string(), flush=True)
    use = d[d.set != "excluded_val_patient"]
    assert not set(use.patient) & va

    rows = use[["pair", "path_art", "path_clean"]].to_dict("records")
    arrays, meta = {}, []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (pair, arr, info) in enumerate(ex.map(work, rows, chunksize=2)):
            arrays[pair] = arr
            meta.append(dict(pair=pair, **info))
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(rows)}", flush=True)
    m = d[["pair", "patient", "plane", "set", "sequence"]].merge(pd.DataFrame(meta), on="pair", how="left")
    m["kept"] = (m.set != "excluded_val_patient") & (m.ncc_after >= CUTOFF) & (m.n_slices > 0)
    m.to_csv(OUT / "manifest_extra_planes.csv", index=False)

    base = np.load(OUT / "train.npz")
    xs, ys, fgs, ks, ps = [base["x"]], [base["y"]], [base["fg"]], [base["k"]], [base["pair"]]
    planes = [np.array(["transection"] * len(base["k"]))]
    for p, pl in m[m.kept][["pair", "plane"]].itertuples(index=False):
        x, y, fg, k = arrays[p]
        xs.append(x); ys.append(y); fgs.append(fg); ks.append(k); ps.append(np.array([p] * len(k)))
        planes.append(np.array([pl] * len(k)))
    np.savez(OUT / "train_3plane.npz", x=np.concatenate(xs), y=np.concatenate(ys), fg=np.concatenate(fgs),
             k=np.concatenate(ks), pair=np.concatenate(ps), plane=np.concatenate(planes))
    pl = np.concatenate(planes)
    for plane in ("sagittal", "coronal"):
        s = m[(m.plane == plane) & (m.set != "excluded_val_patient")]
        k_ = s[s.kept]
        print(f"{plane:8s}: kept {len(k_)}/{len(s)} pairs ({k_.patient.nunique()} patients, "
              f"{int(k_.n_slices.sum())} slices); median NCC after shift {s.ncc_after.median():.3f}; "
              f"slices touching the crop border {np.average(k_.border_frac, weights=k_.n_slices):.1%}; "
              f"errors {int(s.get('error', pd.Series(dtype=str)).notna().sum())}")
    print(f"train_3plane: {len(pl)} slices = " + ", ".join(f"{v} {c}" for v, c in
                                                          zip(*np.unique(pl, return_counts=True))), flush=True)
