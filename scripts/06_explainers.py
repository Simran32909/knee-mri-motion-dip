"""Prerequisite explainer figures (Fourier, U-Net & training, G/H/D hints, metrics).

Uses ONLY the training cohort (2020-2022); the 2023 test cohort is never read.
Filters here are prototypes for explanation; the real ones live in dipmri/features.py later.

Usage: python scripts/06_explainers.py [--n 40] [--seed 0]
Writes results/figures/explainers/{1_fourier,2_unet_training,3_ghd_hints,4_metrics}.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import canny
from skimage.filters import gabor
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures/explainers"
# skimage gabor theta -> stripe orientation it responds to (checked on synthetic stripes)
STRIPE = {0: "vertical |", 45: "diagonal /", 90: "horizontal —", 135: "diagonal \\"}


# ---------------------------------------------------------------- data
def load_norm(path):
    vol = np.asarray(nib.load(ROOT / path).dataobj, dtype=np.float32)
    return np.clip(vol / np.percentile(vol, 99.5), 0, 1)


def mid(vol):
    return vol[:, :, vol.shape[2] // 2].T  # upright display convention


def pick_pairs(n, seed):
    inv = pd.read_csv(ROOT / "data/inventory.csv")
    d = inv[(inv.split == "train") & inv.sequence.str.startswith("pd_tse_fs")
            & (inv.plane == "transection") & inv.same_shape]
    d = d.sample(min(n, len(d)), random_state=seed)
    rows = []
    for _, r in d.iterrows():
        x, y = mid(load_norm(r.path_art)), mid(load_norm(r.path_clean))
        fg = y > 0.1
        a, b = x[fg] - x[fg].mean(), y[fg] - y[fg].mean()
        ncc = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
        nrmse = float(np.linalg.norm(x - y) / np.linalg.norm(y))
        rows.append(dict(patient=r.patient, x=x, y=y, ncc=ncc, nrmse=nrmse, shape=x.shape))
    ok = [r for r in rows if r["ncc"] > 0.85]
    ok.sort(key=lambda r: r["nrmse"])
    q = lambda f: ok[min(len(ok) - 1, int(round(f * (len(ok) - 1))))]
    print(f"scanned {len(rows)} pairs, {len(ok)} with NCC>0.85")
    return q(0.25), q(0.75), q(0.90)


# ---------------------------------------------------------------- helpers
def logmag(img):
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img))))


def low_high(img, frac=0.08):
    F = np.fft.fftshift(np.fft.fft2(img))
    h, w = img.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot((yy - h / 2) / h, (xx - w / 2) / w)
    m = r <= frac
    low = np.real(np.fft.ifft2(np.fft.ifftshift(F * m)))
    high = np.real(np.fft.ifft2(np.fft.ifftshift(F * ~m)))
    return low, high


def pyramid(img, sigmas=(1, 2, 4)):
    blurs = [img] + [ndi.gaussian_filter(img, s) for s in sigmas]
    bands = [blurs[i] - blurs[i + 1] for i in range(len(sigmas))]
    return bands, blurs[-1]


def sobel(img):
    gx, gy = ndi.sobel(img, axis=1), ndi.sobel(img, axis=0)
    return gx, gy, np.hypot(gx, gy)


def gabor_bank(img, freqs=(0.08, 0.2), thetas=(0, 45, 90, 135)):
    out = []
    for f in freqs:
        for t in thetas:
            re, im = gabor(img, frequency=f, theta=np.deg2rad(t))
            out.append(((f, t), np.hypot(re, im)))
    return out


def edge_f1(pred, ref, tol=2):
    ep, er = canny(pred, sigma=2), canny(ref, sigma=2)
    st = ndi.generate_binary_structure(2, 1)
    er_d, ep_d = ndi.binary_dilation(er, st, tol), ndi.binary_dilation(ep, st, tol)
    prec = (ep & er_d).sum() / max(ep.sum(), 1)
    rec = (er & ep_d).sum() / max(er.sum(), 1)
    return 2 * prec * rec / max(prec + rec, 1e-9)


def scores(pred, ref):
    pred = np.clip(pred, 0, 1)
    return psnr(ref, pred, data_range=1), ssim(ref, pred, data_range=1), edge_f1(pred, ref)


def show(ax, img, title, cmap="gray", vmin=None, vmax=None, fs=10):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=fs)
    ax.set_xticks([]); ax.set_yticks([])


# ---------------------------------------------------------------- figure 1
def fig_fourier(p):
    x, y = p["x"], p["y"]
    r = x - y
    lx, hx = low_high(x)
    err = np.abs(lx + hx - x).max()
    print(f"[fourier] low+high reconstruct X, max err {err:.2e}")
    # observation: which axis of the residual spectrum carries more energy (excluding centre)
    P = np.abs(np.fft.fftshift(np.fft.fft2(r))) ** 2
    h, w = P.shape
    c = 6
    vert = P[:, w // 2 - 1:w // 2 + 2].sum() - P[h // 2 - c:h // 2 + c, w // 2 - 1:w // 2 + 2].sum()
    horz = P[h // 2 - 1:h // 2 + 2, :].sum() - P[h // 2 - 1:h // 2 + 2, w // 2 - c:w // 2 + c].sum()
    axis_word = "up-down" if vert > horz else "left-right"
    stripe_word = "horizontal stripes repeating top-to-bottom" if vert > horz else "vertical stripes repeating left-to-right"
    inner = (lambda Q: Q[h // 4:3 * h // 4, w // 4:3 * w // 4].sum() / Q.sum())(np.abs(np.fft.fftshift(np.fft.fft2(x))) ** 2)
    print(f"[fourier] residual energy: vertical axis {vert:.3g}, horizontal axis {horz:.3g}")

    fig, ax = plt.subplots(3, 3, figsize=(15.5, 16))
    vr = np.percentile(np.abs(r), 99.5)
    show(ax[0, 0], x, "X: scan WITH motion", vmin=0, vmax=1, fs=13)
    show(ax[0, 1], y, "Y: rescan WITHOUT motion", vmin=0, vmax=1, fs=13)
    show(ax[0, 2], r, "R = X − Y: motion artifact + any shift between\nthe two scans (red = X brighter, blue = X darker)",
         cmap="RdBu_r", vmin=-vr, vmax=vr, fs=13)
    F = [logmag(x), logmag(y), logmag(r)]
    lo, hi = np.percentile(np.concatenate([f.ravel() for f in F]), [5, 99.9])
    for j, (f, n) in enumerate(zip(F, ["X", "Y", "R"])):
        show(ax[1, j], f, f"Frequency picture of {n}\n(brightness = how much of each wave pattern)",
             cmap="magma", vmin=lo, vmax=hi, fs=12)
        h, w = f.shape
        ax[1, j].add_patch(Circle((w / 2, h / 2), 0.08 * min(h, w), fill=False, ec="cyan", lw=2))
        ax[1, j].text(w / 2, h / 2 + 0.08 * min(h, w) + 8, "centre = low freq.\n(broad shapes)",
                      color="cyan", ha="center", va="top", fontsize=10)
        ax[1, j].text(4, 4, "outer region = finest detail\n(nearly empty in this scan)", color="white",
                      ha="left", va="top", fontsize=10)
    ax[1, 0].set_xlabel(f"{inner:.2%} of X's energy lies in the central half:\n"
                        "the scan holds almost no detail finer than that", fontsize=10.5)
    ax[1, 2].set_xlabel(f"Hint from this ONE slice: R has a bit more energy\nalong the {axis_word} axis of this picture\n"
                        f"= {stripe_word}.\nNot a finding yet: Phase 2 checks many slices.",
                        color="#b08800", fontsize=10.5, fontweight="bold")
    show(ax[2, 0], lx, "X rebuilt from ONLY low frequencies\n→ shapes survive, detail gone",
         vmin=0, vmax=1, fs=12)
    vh = np.percentile(np.abs(hx), 99.5)
    show(ax[2, 1], hx, "X rebuilt from ONLY high frequencies\n→ only edges and fine detail",
         cmap="gray", vmin=-vh, vmax=vh, fs=12)
    dF = F[0] - F[1]
    vd = np.percentile(np.abs(dF), 99)
    show(ax[2, 2], dF, "Difference of frequency pictures (X minus Y)\nred = stronger in X, blue = weaker in X\n(motion + any shift between scans)",
         cmap="RdBu_r", vmin=-vd, vmax=vd, fs=12)
    fig.suptitle(f"What 'frequency' means — one transverse PD-FS slice (patient {p['patient']}, "
                 f"training cohort)\nRow 3 left + middle add up exactly to X: every image is a sum of "
                 f"low- and high-frequency parts.", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "1_fourier.png", dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def box(ax, x, y, w, h, text, fc, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec="black", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, color="black", style="-|>", lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=16, color=color, lw=lw, ls=ls))


def fig_unet(p):
    fig = plt.figure(figsize=(17, 13))
    ax = fig.add_axes([0.02, 0.42, 0.96, 0.53]); ax.set_xlim(0, 17); ax.set_ylim(0, 9); ax.axis("off")
    sizes = ["256×256\n32 maps", "128×128\n64 maps", "64×64\n128 maps", "32×32\n256 maps", "16×16\n512 maps"]
    ys = [7.4, 6.0, 4.6, 3.2, 1.8]
    xs_enc, xs_dec = [1.5, 3.0, 4.5, 6.0, 7.5], [13.5, 12.0, 10.5, 9.0]
    hs = [1.1, 1.0, 0.9, 0.85, 0.85]
    for i in range(5):
        box(ax, xs_enc[i], ys[i], 2.0, hs[i], ("encoder\n" if i < 4 else "bottom\n") + sizes[i],
            "#d0ebff" if i < 4 else "#ffe8cc")
        if i < 4:
            arrow(ax, (xs_enc[i] + 1.0, ys[i]), (xs_enc[i + 1] + 1.0, ys[i + 1] + hs[i + 1]))
            box(ax, xs_dec[i], ys[i], 2.0, hs[i], "decoder\n" + sizes[i], "#d3f9d8")
            ax.annotate("", xy=(xs_dec[i], ys[i] + hs[i] / 2), xytext=(xs_enc[i] + 2.0, ys[i] + hs[i] / 2),
                        arrowprops=dict(arrowstyle="-|>", color="#c92a2a", lw=2, ls="--"))
            if xs_dec[i] - xs_enc[i] > 4:
                ax.text((xs_enc[i] + 2.0 + xs_dec[i]) / 2, ys[i] + hs[i] / 2 + 0.15,
                        "skip connection: copy fine detail across", color="#c92a2a", ha="center", fontsize=9.5)
    arrow(ax, (xs_enc[4] + 2.0, ys[4] + 0.45), (xs_dec[3] + 1.0, ys[3]))
    for i in (3, 2, 1):
        arrow(ax, (xs_dec[i] + 1.0, ys[i] + hs[i]), (xs_dec[i - 1] + 1.0, ys[i - 1]))
    box(ax, 0.1, 7.45, 1.1, 1.0, "input\nimage(s)", "#f1f3f5")
    arrow(ax, (1.2, 7.95), (1.5, 7.95))
    box(ax, 15.6, 7.45, 1.3, 1.0, "output\nimage", "#f1f3f5")
    arrow(ax, (15.5, 7.95), (15.6, 7.95))
    ax.text(3.3, 0.5, "LEFT half shrinks the image step by step\n→ sees the big picture (where the knee and ghosts are)",
            fontsize=11, ha="center", color="#1864ab")
    ax.text(12.0, 0.5, "RIGHT half grows it back to full size\n→ paints the corrected image",
            fontsize=11, ha="center", color="#2b8a3e")
    ax.text(8.5, 8.85, "The U-Net (~8 million learnable numbers; exact count once the model code exists). "
            "Each box = 2 convolution layers (small sliding windows that detect patterns).", ha="center", fontsize=13, fontweight="bold")

    # training-step strip with real thumbnails
    x, y = p["x"], p["y"]
    yhat = ndi.gaussian_filter(x, 1.0)  # illustrative stand-in for an untrained-ish prediction
    strip = fig.add_axes([0.02, 0.02, 0.96, 0.38]); strip.set_xlim(0, 17); strip.set_ylim(0, 6); strip.axis("off")
    strip.text(8.5, 5.7, "One training step (repeated ~tens of thousands of times)", ha="center",
               fontsize=13, fontweight="bold")

    def thumb(xpos, img, label, cmap="gray", v=(0, 1)):
        a = fig.add_axes([0.02 + 0.96 * xpos / 17, 0.02 + 0.38 * 1.3 / 6, 0.96 * 2.1 / 17, 0.38 * 3.2 / 6])
        a.imshow(img, cmap=cmap, vmin=v[0], vmax=v[1]); a.set_xticks([]); a.set_yticks([])
        a.set_title(label, fontsize=10.5)
    thumb(0.1, x, "① X (motion slice)")
    box(strip, 2.7, 2.4, 2.1, 1.2, "② U-Net\npredicts the\ncorrection ΔX", "#d0ebff")
    d = yhat - x; vd = np.percentile(np.abs(d), 99.5) + 1e-6
    thumb(5.2, d, "③ ΔX (correction)", cmap="RdBu_r", v=(-vd, vd))
    thumb(7.7, yhat, "④ Ŷ = X + ΔX")
    thumb(10.2, y, "⑤ Y (true clean)")
    box(strip, 12.6, 2.2, 2.2, 1.6, "⑥ loss = how wrong\nL1 + 0.2·(1−SSIM)", "#ffe3e3")
    box(strip, 15.0, 2.2, 1.9, 1.6, "⑦ optimizer\nnudges all\nweights a bit", "#fff3bf")
    for a_, b_ in [((2.25, 3.0), (2.7, 3.0)), ((4.8, 3.0), (5.2, 3.0)), ((7.3, 3.0), (7.7, 3.0)),
                   ((12.3, 3.0), (12.6, 3.0)), ((14.8, 3.0), (15.0, 3.0))]:
        arrow(strip, a_, b_)
    strip.plot([15.95, 15.95, 3.75], [2.2, 1.05, 1.05], color="#868e96", ls="--", lw=1.6)
    arrow(strip, (3.75, 1.05), (3.75, 2.4), color="#868e96", ls="--")
    strip.text(9.8, 0.55, "⑧ repeat with the next batch of 16 slices — the network slowly gets better",
               ha="center", fontsize=11, color="#495057")
    strip.text(8.5, 0.05,
               "M1: input X, outputs Ŷ directly   |   M2: input X, outputs ΔX (shown here)   |   "
               "M3: input X + 15 hint images (G, H, D), outputs ΔX.   Same U-Net for all three.",
               ha="center", fontsize=11, fontweight="bold")
    fig.text(0.5, 0.405, "(Ŷ here is a placeholder blur of X, only to show the flow — no network has been trained yet.)",
             ha="center", fontsize=9.5, style="italic", color="#868e96")
    fig.savefig(OUT / "2_unet_training.png", dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def fig_ghd(p):
    x, y = p["x"], p["y"]
    fig, ax = plt.subplots(5, 8, figsize=(24, 19.5))
    gbs = {}
    for row, (img, name) in enumerate([(x, "X (motion)"), (y, "Y (clean)")]):
        gx, gy, gm = sobel(img)
        bands, low = pyramid(img)
        err = np.abs(sum(bands) + low - img).max()
        print(f"[ghd] pyramid bands + low-pass rebuild {name}, max err {err:.2e}")
        vg = np.percentile(np.abs(np.stack([gx, gy])), 99.5)
        show(ax[row, 0], img, f"{name}", vmin=0, vmax=1, fs=11)
        show(ax[row, 1], gx, "G: left↔right change", "RdBu_r", -vg, vg, fs=11)
        show(ax[row, 2], gy, "G: up↕down change", "RdBu_r", -vg, vg, fs=11)
        show(ax[row, 3], gm, "G: edge strength", "gray", 0, np.percentile(gm, 99.5), fs=11)
        for i, b in enumerate(bands):
            vb = np.percentile(np.abs(b), 99.5)
            show(ax[row, 4 + i], b, f"H: band {i} ({['finest', 'medium', 'coarse'][i]})", "gray", -vb, vb, fs=11)
        show(ax[row, 7], low, "H: low-pass (blurry rest)", vmin=0, vmax=1, fs=11)
        gb = gabor_bank(img)
        gbs[row] = gb
        vmax = np.percentile(np.stack([m for _, m in gabor_bank(x)]), 99.5)  # same scale for X and Y rows
        for i, ((f, t), m) in enumerate(gb):
            show(ax[row + 2, i], m, f"D on {name.split()[0]}: {STRIPE[t]} stripes, "
                 f"{'wide' if f < 0.1 else 'narrow'}", "inferno", 0, vmax, fs=10.5)
    diffs = [mx - my for (_, mx), (_, my) in zip(gbs[0], gbs[1])]
    vd = np.percentile(np.abs(np.stack(diffs)), 99.5)
    for i, (((f, t), _), dm) in enumerate(zip(gbs[0], diffs)):
        show(ax[4, i], dm, f"D(X) − D(Y): {STRIPE[t]}, {'wide' if f < 0.1 else 'narrow'}", "RdBu_r", -vd, vd, fs=10.5)
    fig.text(0.5, 0.005, "Row 5: red = the stripe detector fires MORE on the motion scan, blue = less. "
             "This is a mildly affected slice, so rows 1–4 look alike; row 5 shows where they differ. "
             "Some red/blue also comes from small shifts between the two scans.", ha="center", fontsize=13)
    fig.suptitle("The 15 'hint' images M3 receives, computed from X (rows 1 & 3).  Same filters on Y (rows 2 & 4) "
                 "show what they look like without motion.\nG = gradients (edges, 3 images) · H = frequency bands "
                 "(coarse-to-fine, 4 images) · D = directional stripe detectors (4 angles × 2 sizes, 8 images)",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95), h_pad=2.0)
    fig.savefig(OUT / "3_ghd_hints.png", dpi=80)
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
def fig_metrics(mild, severe, seed):
    y = mild["y"]
    rng = np.random.default_rng(seed)
    cases = [("mild blur", ndi.gaussian_filter(y, 1.5), y),
             ("strong blur", ndi.gaussian_filter(y, 4.0), y),
             ("added noise", y + rng.normal(0, 0.05, y.shape), y),
             (f"real motion — mild\n(patient {mild['patient'][:8]})", mild["x"], y),
             (f"real motion — stronger\n(patient {severe['patient'][:8]}, scored vs its OWN clean scan;\n"
              "part of this error is a small shift between scans)", severe["x"], severe["y"])]
    fig, ax = plt.subplots(2, 6, figsize=(28, 11.5), gridspec_kw=dict(hspace=0.35, wspace=0.08))
    show(ax[0, 0], y, "Y: clean reference for\ncolumns 2–5", vmin=0, vmax=1, fs=12)
    show(ax[1, 0], severe["y"], "clean reference for\ncolumn 6 (different patient)", vmin=0, vmax=1, fs=12)
    for j, (name, img, ref) in enumerate(cases, start=1):
        P, S, E = scores(img, ref)
        print(f"[metrics] {name.splitlines()[0]:22s} PSNR {P:5.2f}  SSIM {S:.3f}  edgeF1 {E:.3f}")
        show(ax[0, j], np.clip(img, 0, 1), f"{name}\nPSNR {P:.1f} dB · SSIM {S:.2f} · edge F1 {E:.2f}",
             vmin=0, vmax=1, fs=12)
        show(ax[1, j], np.abs(np.clip(img, 0, 1) - ref), "|error| vs clean (brighter = worse)",
             "inferno", 0, 0.3, fs=12)
    fig.suptitle("What the scores look like.  PSNR (dB) and SSIM (0–1): higher = closer to clean.  "
                 "Edge F1 (0–1): are the edges in the same places?\nEach score catches a different kind of damage: "
                 "noise barely moves the edges (high F1) but SSIM drops sharply; strong blur loses the edges (low F1). "
                 "That's why we report several metrics.",
                 fontsize=14)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.02)
    fig.savefig(OUT / "4_metrics.png", dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    mild, main_p, severe = pick_pairs(a.n, a.seed)
    for tag, p in [("mild", mild), ("main", main_p), ("severe", severe)]:
        print(f"{tag:6s} {p['patient']}  shape {p['shape']}  NCC {p['ncc']:.3f}  NRMSE {p['nrmse']:.3f}")
    # figs 1-3 use the best-aligned pair so X - Y shows motion, not misalignment
    fig_fourier(mild)
    fig_unet(mild)
    fig_ghd(mild)
    fig_metrics(mild, severe, a.seed)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
