"""Phase 1 preprocessing (decisions in data/phase1_decisions.json, agreed 2026-11-24):
  subset   PD-FS transverse incl. q-variant, same-shape pairs; train cohort 2020-22, test cohort 2023 (raw)
  slices   each volume / its own 99.5th pct, clip [0,1]; resample to 0.7 mm; centre crop/pad 256²;
           drop slices with <5% tissue (Otsu on Y)
  align    shift Y onto X (one in-plane translation per pair; X untouched)
  cutoff   train/val pairs kept if median NCC after shift >= 0.8; test pairs ALL kept (flag recorded)
  split    85/15 train/val by patient over ALL candidate training-cohort patients (before the cutoff,
           so a later cutoff change cannot reshuffle patients), seed 0 -> data/splits.json, never regenerated

    python scripts/01_preprocess.py [--workers 12]
Writes data/splits.json (only if absent), data/processed/{train,val,test}.npz, data/processed/manifest.csv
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

CUTOFF, VAL_FRAC, SEED = 0.8, 0.15, 0
OUT = ROOT / "data/processed"


def work(r):
    try:
        x, y, fg, k, info = pair_slices(r["path_art"], r["path_clean"], align=True)
    except Exception as e:  # noqa: BLE001
        return r["pair"], None, dict(error=str(e)[:200])
    return r["pair"], (x.astype(np.float16), y.astype(np.float16), fg, k), dict(n_slices=len(k), **info)


def make_splits(train_patients):
    path = ROOT / "data/splits.json"
    if path.exists():
        print("data/splits.json exists — reusing it (never regenerated)")
        return json.loads(path.read_text())
    pats = sorted(train_patients)
    rng = np.random.default_rng(SEED)
    rng.shuffle(pats)
    n_val = int(round(VAL_FRAC * len(pats)))
    sp = dict(seed=SEED, val_frac=VAL_FRAC, note="patient-level split of the 2020-22 training cohort "
              "(PD-FS transverse incl. q candidates, before the pair-quality cutoff); test = 2023 cohort",
              train=sorted(pats[n_val:]), val=sorted(pats[:n_val]))
    assert not set(sp["train"]) & set(sp["val"])
    path.write_text(json.dumps(sp, indent=1))
    print(f"wrote data/splits.json: {len(sp['train'])} train / {len(sp['val'])} val patients")
    return sp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    inv = pd.read_csv(ROOT / "data/inventory.csv", dtype={"series": str})
    d = inv[inv.sequence.str.contains("pd_tse_fs", na=False) & (inv.plane == "transection") & inv.same_shape
            & ((inv.split == "train") | (inv.variant == "raw"))].copy()
    d["pair"] = d.patient + "_transection_" + d.series
    print(d.groupby("split").size().to_dict(), "candidate pairs")
    sp = make_splits(set(d[d.split == "train"].patient))
    which = {p: "train" for p in sp["train"]} | {p: "val" for p in sp["val"]}
    d["set"] = np.where(d.split == "test", "test", d.patient.map(which))
    assert d.set.notna().all(), "a training-cohort patient is missing from splits.json"
    assert not set(d[d.set == "test"].patient) & set(d[d.set != "test"].patient), "test/train patient overlap"

    rows = d[["pair", "patient", "set", "path_art", "path_clean", "sequence"]].to_dict("records")
    arrays, meta = {}, []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (pair, arr, info) in enumerate(ex.map(work, rows, chunksize=2)):
            arrays[pair] = arr
            meta.append(dict(pair=pair, **info))
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(rows)}", flush=True)
    m = d[["pair", "patient", "set", "sequence"]].merge(pd.DataFrame(meta), on="pair")
    m["passes_cutoff"] = (m.ncc_after >= CUTOFF) & (m.n_slices > 0)
    m["kept"] = np.where(m.set == "test", m.n_slices > 0, m.passes_cutoff)
    OUT.mkdir(parents=True, exist_ok=True)
    m.drop(columns=[c for c in ("path_art", "path_clean") if c in m]).to_csv(OUT / "manifest.csv", index=False)

    for s in ("train", "val", "test"):
        keep = m[(m.set == s) & m.kept].pair.tolist()
        xs, ys, fgs, ks, ps = [], [], [], [], []
        for p in keep:
            x, y, fg, k = arrays[p]
            xs.append(x); ys.append(y); fgs.append(fg); ks.append(k); ps += [p] * len(k)
        np.savez(OUT / f"{s}.npz", x=np.concatenate(xs), y=np.concatenate(ys), fg=np.concatenate(fgs),
                 k=np.concatenate(ks), pair=np.array(ps))
        sub = m[m.set == s]
        print(f"{s:5s}: kept {len(keep)}/{len(sub)} pairs, {sub[sub.kept].patient.nunique()} patients, "
              f"{len(ps)} slices; median NCC before {sub.ncc_before.median():.3f} -> after shift "
              f"{sub.ncc_after.median():.3f}; pass cutoff {int(sub.passes_cutoff.sum())}/{len(sub)}")
    dec = ROOT / "data/phase1_decisions.json"
    j = json.loads(dec.read_text())
    j["pair_quality_cutoff"] = (f"shift Y onto X (one in-plane translation per pair), keep train/val pairs with "
                                f"median NCC after shift >= {CUTOFF}; test pairs all kept, passes_cutoff flag in "
                                f"data/processed/manifest.csv")
    dec.write_text(json.dumps(j, indent=2))
