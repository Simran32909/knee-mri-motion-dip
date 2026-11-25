"""Phase 5b small-data test, evaluation (val only, no test): per-slice scores on real val of
    small{10,25}_m{2,3}_s{0,1,2}  (trained on 10% / 25% of the training patients)
    m2_reg3p_s0, m3_reg3p_s0     (all training patients, setup B, seed 0)
plus do nothing (input) and the best classical filter (Gaussian sigma 0.6, tuned on val).
Per slice: PSNR (full image), knee PSNR (psnr_fg), SSIM; prediction clipped to [0, 1] as in training val.

    CUDA_VISIBLE_DEVICES=3 python scripts/24_small_data_eval.py   ->  results/small_data/per_slice.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dipmri.data import ROOT, patient_of  # noqa: E402
from dipmri.metrics import psnr, ssim  # noqa: E402
from dipmri.models import Restorer  # noqa: E402

OUT = ROOT / "results/small_data"
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda"


@torch.no_grad()
def predict(run, x, batch=32):
    ck = torch.load(ROOT / "runs" / run / "best.pt", map_location=dev, weights_only=False)
    m = Restorer(**ck["cfg"]["model"]).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    outs = []
    for i in range(0, len(x), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs.append(m(x[i:i + batch]).float().clamp(0, 1))
    return torch.cat(outs), ck["it"]


def scores(p, y, fg):
    P, Pf, S = [], [], []
    for i in range(0, len(p), 64):
        a, b, f = p[i:i + 64], y[i:i + 64], fg[i:i + 64]
        P.append(psnr(a, b)); Pf.append(psnr(a, b, mask=f)); S.append(ssim(a, b))
    c = lambda t: torch.cat(t).cpu().numpy()
    return c(P), c(Pf), c(S)


runs = [f"small{f}_m{m}_s{s}" for s in range(3) for m in (2, 3) for f in (10, 25)] + ["m2_reg3p_s0", "m3_reg3p_s0"]
d = np.load(ROOT / "data/processed/val.npz")
x = torch.from_numpy(d["x"]).to(dev).float()[:, None]
y = torch.from_numpy(d["y"]).to(dev).float()[:, None]
fg = torch.from_numpy(d["fg"]).to(dev)[:, None]
meta = dict(pair=d["pair"], patient=[patient_of(p) for p in d["pair"]], k=d["k"])
blur = torch.from_numpy(np.stack([ndi.gaussian_filter(s.astype(np.float64), 0.6)
                                  for s in d["x"].astype(np.float32)])).float().to(dev)[:, None].clamp(0, 1)
preds = {"input": (x.clamp(0, 1), 0), "blur_gauss0.6": (blur, 0)}
rows = []
for name in list(preds) + runs:
    p, it = preds[name] if name in preds else predict(name, x)
    P, Pf, S = scores(p, y, fg)
    rows.append(pd.DataFrame(dict(model=name, best_it=it, psnr=P, psnr_fg=Pf, ssim=S, **meta)))
    print(f"{name:16s} it {it:5d}  PSNR {P.mean():.3f}  knee {Pf.mean():.3f}  SSIM {S.mean():.4f}", flush=True)
pd.concat(rows, ignore_index=True).to_csv(OUT / "per_slice.csv", index=False)
print("wrote", OUT / "per_slice.csv")
