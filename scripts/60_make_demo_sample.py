"""Build the small real-data sample + weights used by notebooks/demo.ipynb (so it runs from a fresh clone).

Sample = every slice of three 2023 test scans (one per severity tercile: 2023_8 mild, 2023_58 moderate,
2023_44 severe) + the 8 slices of the report's qualitative panel (results/test/panel_slices.csv).
Data: KMAR-50K (Wang & Shi, Mendeley Data v6, CC BY 4.0), after our preprocessing (resampled to 0.7 mm,
256x256 crop/pad, intensities normalised to [0, 1], clean scan shifted onto the corrupted one).

Weights = best.pt (picked on validation) of M1, M2, M3, seed 0, setup B (runs/m{1,2,3}_reg3p_s0).
Writes demo/sample_test_slices.npz and weights/m{1,2,3}_s0.pt. CPU only.
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCANS = ["2023_8_transection_0.0", "2023_58_transection_0.0", "2023_44_transection_0.0"]

d = np.load(ROOT / "data/processed/test.npz")
panel = pd.read_csv(ROOT / "results/test/panel_slices.csv")
sev = pd.read_csv(ROOT / "results/test/per_slice.csv", usecols=["method", "pair", "k", "severity", "tercile"])
sev = sev[sev.method == "input"].set_index(["pair", "k"])

pairs, ks = d["pair"], d["k"]
keep = np.isin(pairs, SCANS)
for _, r in panel.iterrows():
    keep |= (pairs == r.pair) & (ks == r.k)
idx = np.flatnonzero(keep)
in_panel = np.array([((panel.pair == pairs[i]) & (panel.k == ks[i])).any() for i in idx])
s = sev.loc[list(zip(pairs[idx], ks[idx]))]

out = ROOT / "demo"
out.mkdir(exist_ok=True)
np.savez_compressed(out / "sample_test_slices.npz", x=d["x"][idx], y=d["y"][idx], knee=d["knee"][idx],
                    pair=pairs[idx], k=ks[idx], severity=s.severity.values.astype(np.float32),
                    tercile=s.tercile.values.astype(str), in_panel=in_panel)
print(f"{len(idx)} slices ({in_panel.sum()} panel) -> {out / 'sample_test_slices.npz'}",
      f"{(out / 'sample_test_slices.npz').stat().st_size / 1e6:.1f} MB")

w = ROOT / "weights"
w.mkdir(exist_ok=True)
for m in (1, 2, 3):
    shutil.copy(ROOT / f"runs/m{m}_reg3p_s0/best.pt", w / f"m{m}_s0.pt")
    print(f"weights/m{m}_s0.pt", f"{(w / f'm{m}_s0.pt').stat().st_size / 1e6:.1f} MB")
