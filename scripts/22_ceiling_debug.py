"""Debug (2026-11-25): why do all learned models land at ~31.3 dB val PSNR?  VAL + a TRAIN subset; no test.

    CUDA_VISIBLE_DEVICES=0 python scripts/22_ceiling_debug.py   ->  results/ceiling_debug/

Checks
 1. Is M3 really different from M2?  mean |M3 - M2| per pixel, PSNR between the two predictions.
 2. Does M3 use its hints?  feature stats fitted; PSNR when the 15 hint channels are replaced by their
    training mean (= 0 after standardisation) or by the hints of a different slice.
 3. Train vs val: PSNR of each best.pt on 1,200 transverse TRAIN slices. Train ≈ val -> not overfitting,
    the models simply cannot get closer to Y.
 4. Noise floor: Y is a separate rescan with its own random noise. Noise sigma of Y per slice
    (MAD of finest Haar diagonal coefficients, knee and real background separately, padding excluded). Even a perfect, noise-free prediction of the true
    anatomy would have MSE ≈ sigma_Y² against Y -> ceiling PSNR = 10·log10(1 / mean sigma_Y²).
    Also: correlation between each model's per-slice MSE and sigma_Y².
 5. Sanity: the same val PSNR computed independently with skimage on the saved predictions.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from skimage.metrics import peak_signal_noise_ratio
import pywt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dipmri.metrics import psnr  # noqa: E402
from dipmri.models import Restorer  # noqa: E402

OUT = ROOT / "results/ceiling_debug"
RUNS = ["m1_reg3p_s0", "m2_reg3p_s0", "m3_reg3p_s0"]


def load(run, dev):
    ck = torch.load(ROOT / "runs" / run / "best.pt", map_location=dev, weights_only=False)
    m = Restorer(**ck["cfg"]["model"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
    return m, ck["it"]


@torch.no_grad()
def run_model(m, x, hint_mode=None, perm=None, batch=64):
    out = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if hint_mode is None or m.feats is None:
                p = m(xb)
            else:
                h = m.feats(xb)
                if hint_mode == "mean":
                    h = torch.zeros_like(h)
                elif hint_mode == "other_slice":
                    h = m.feats(x[perm[i:i + batch]])
                p = xb + m.net(torch.cat([xb, h.to(xb.dtype)], 1))
        out.append(p.float().clamp(0, 1))
    return torch.cat(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    res = {}
    v = np.load(ROOT / "data/processed/val.npz")
    xv = torch.from_numpy(v["x"]).float().unsqueeze(1).to(dev); yv = torch.from_numpy(v["y"]).float().unsqueeze(1).to(dev)
    t = np.load(ROOT / "data/processed/train.npz")
    idx = np.random.default_rng(0).choice(len(t["x"]), 1200, replace=False)
    xt = torch.from_numpy(t["x"][idx]).float().unsqueeze(1).to(dev); yt = torch.from_numpy(t["y"][idx]).float().unsqueeze(1).to(dev)

    res["input_psnr"] = dict(val=psnr(xv, yv).mean().item(), train=psnr(xt, yt).mean().item())
    preds, models = {}, {}
    for r in RUNS:
        if not (ROOT / "runs" / r / "best.pt").exists():
            print("skip", r); continue
        m, it = load(r, dev); models[r] = m
        pv, pt = run_model(m, xv), run_model(m, xt)
        preds[r] = pv
        res[r] = dict(best_it=it, val_psnr=psnr(pv, yv).mean().item(), train_psnr=psnr(pt, yt).mean().item(),
                      val_psnr_skimage=float(np.mean([peak_signal_noise_ratio(yv[i, 0].cpu().numpy(),
                                                                              pv[i, 0].cpu().numpy(), data_range=1)
                                                      for i in range(len(pv))])))
    # 1. M3 vs M2 predictions
    if "m2_reg3p_s0" in preds and "m3_reg3p_s0" in preds:
        a, b = preds["m2_reg3p_s0"], preds["m3_reg3p_s0"]
        res["m3_vs_m2"] = dict(mean_abs_diff=(a - b).abs().mean().item(),
                               mean_abs_correction_m2=(a - xv).abs().mean().item(),
                               psnr_between=psnr(a, b).mean().item(),
                               per_slice_psnr_corr=float(np.corrcoef(psnr(a, yv).cpu(), psnr(b, yv).cpu())[0, 1]),
                               slices_m3_better=float((psnr(b, yv) > psnr(a, yv)).float().mean()))
    if "m1_reg3p_s0" in preds and "m2_reg3p_s0" in preds:
        res["m1_vs_m2_psnr_between"] = psnr(preds["m1_reg3p_s0"], preds["m2_reg3p_s0"]).mean().item()
    # 2. hint ablation at inference
    if "m3_reg3p_s0" in models:
        m3 = models["m3_reg3p_s0"]
        perm = torch.from_numpy(np.random.default_rng(1).permutation(len(xv))).to(dev)
        res["m3_hints"] = dict(fitted=bool(m3.feats.fitted), n_hint_channels=m3.feats.n_channels,
                               std_min=m3.feats.std.min().item(), std_max=m3.feats.std.max().item(),
                               psnr_normal=psnr(preds["m3_reg3p_s0"], yv).mean().item(),
                               psnr_hints_at_mean=psnr(run_model(m3, xv, "mean"), yv).mean().item(),
                               psnr_hints_from_other_slice=psnr(run_model(m3, xv, "other_slice", perm), yv).mean().item())
        w = m3.net.inc[0].weight.detach()  # first conv: (32, 16, 3, 3)
        res["m3_hints"]["first_conv_weight_norm_X"] = w[:, 0].norm().item()
        res["m3_hints"]["first_conv_weight_norm_per_hint_mean"] = w[:, 1:].flatten(2).norm(dim=2).norm(dim=0).mean().item()
    # 4. noise floor of Y: MAD of finest diagonal Haar coefficients, separately in the knee and in the real
    #    (non-padded) background; zero padding (X = Y = 0) has no noise and is excluded. Expected MSE of a perfect
    #    noise-free prediction = sum over regions of (area fraction x sigma²). Rough: tissue texture inflates it.
    fgv = v["fg"]
    def noise(img, fg):
        hh = pywt.dwt2(img.astype(np.float64), "haar")[1][2]
        f2 = fg[::2, ::2][:hh.shape[0], :hh.shape[1]]; real = (img != 0)[::2, ::2][:hh.shape[0], :hh.shape[1]]
        mse = 0.0
        for reg in (f2, real & ~f2):
            if reg.sum() > 20:
                mse += reg.mean() * (np.median(np.abs(hh[reg])) / 0.6745) ** 2
        return np.sqrt(mse)
    sig = np.array([noise(yv[i, 0].cpu().numpy(), fgv[i]) for i in range(len(yv))])
    sig_x = np.array([noise(xv[i, 0].cpu().numpy(), fgv[i]) for i in range(len(xv))])
    res["noise"] = dict(sigma_Y_median=float(np.median(sig)), sigma_X_median=float(np.median(sig_x)),
                        ceiling_psnr_from_Y_noise=float(10 * np.log10(1 / np.mean(sig ** 2))),
                        ceiling_psnr_per_slice_mean=float(np.mean(10 * np.log10(1 / np.maximum(sig ** 2, 1e-12)))))
    for r, p in preds.items():
        mse = ((p - yv) ** 2).flatten(1).mean(1).cpu().numpy()
        res[r]["spearman_mse_vs_sigmaY2"] = float(spearmanr(mse, sig ** 2)[0])
        res[r]["median_mse_over_sigmaY2"] = float(np.median(mse / np.maximum(sig ** 2, 1e-12)))
    (OUT / "summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
