"""'Visual explainers' page: plain-language pictures for pixel size, stripes, the 7 filters, M1/M2/M3 outputs,
why X and Y still differ after alignment, and knee vs background.

Images come from results/viewer_examples/ (made by scripts/50_viewer_examples.py; VAL slices only, CPU).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from skimage.filters import gabor_kernel

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "results" / "viewer_examples"
PX_MM = 0.7
STRIPE = {0: "vertical stripes |", 45: "diagonal stripes /", 90: "horizontal stripes —", 135: "diagonal stripes \\"}
NICE = {"gaussian": "Gaussian blur", "median": "Median filter", "wiener": "Wiener filter",
        "butterworth": "Butterworth low-pass", "directional": "One-axis low-pass", "wavelet": "Wavelet denoising",
        "nlm": "Non-local means"}


@st.cache_data
def load():
    import json
    d = dict(np.load(EX / "examples.npz"))
    return d, json.load(open(EX / "examples.json"))


def psnr(a, b, m=None):
    e = (np.clip(a, 0, 1) - b) ** 2
    e = e[m] if m is not None else e
    return 10 * np.log10(1 / max(float(e.mean()), 1e-12))


def disp(img, boost):
    """boost = brighten dark areas (gamma 0.4) so faint ghosts in the air become visible."""
    img = np.clip(img, 0, 1)
    return img ** 0.4 if boost else img


def grid(images, titles, ncol, size=3.3, cmap="gray", vmin=0, vmax=1):
    n = len(images); nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(size * ncol, size * nrow + 0.3 * nrow))
    axs = np.atleast_1d(axs).ravel()
    for a in axs:
        a.axis("off")
    for a, im, t in zip(axs, images, titles):
        a.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        a.set_title(t, fontsize=10)
    fig.tight_layout()
    return fig


def crop(img, z):
    if not z:
        return img
    c = 128 - 48
    return img[c:c + 96, c:c + 96]


def page_explainers():
    st.title("Visual explainers")
    st.caption("All examples are validation slices (never the test set), chosen by a fixed rule: one slice from "
               "each sixth of the severity range (mildest → most severe motion), plus the worst-matching pair. "
               "Network outputs come from the first training run (seed 0).")
    if not (EX / "examples.npz").exists():
        st.error("Example images not found. Create them first (CPU, ~1 min): "
                 "`python scripts/50_viewer_examples.py` → results/viewer_examples/")
        return
    d, meta = load()
    sb = st.sidebar
    labels = [f"{l}: {p[:14]}… slice {k}" for l, p, k in zip(meta["labels"], d["pair"], d["k"])]
    j = sb.selectbox("Example slice", range(len(labels)), format_func=lambda i: labels[i])
    boost = sb.checkbox("Brighten dark areas (shows faint ghosts in the air)", value=True)
    zoom = sb.checkbox("Zoom into the knee centre (96×96 px = 6.7 cm)", value=False)
    x, y, knee = d["x"][j], d["y"][j], d["knee"][j]

    tabs = st.tabs(["1 · Pixel size", "2 · Stripes", "3 · The 7 filters", "4 · M1 / M2 / M3",
                    "5 · Why X and Y still differ", "6 · Knee vs background"])

    # ------------------------------------------------------------------ 1 pixel size
    with tabs[0]:
        st.markdown(
            "A digital image is a grid of tiny squares called **pixels**. Each pixel covers a patch of the real "
            "knee. **Pixel size 0.7 mm** means each square covers 0.7 mm × 0.7 mm of tissue.\n\n"
            "The original scans came from different scanners with different pixel sizes (0.27 mm to 0.7 mm). "
            "A 640-pixel-wide image with 0.27 mm pixels and a 256-pixel-wide image with 0.7 mm pixels can show "
            "the same knee at different zoom levels. We **resampled** every scan to 0.7 mm pixels, so the same "
            "knee is always the same size on screen, and then cut out the central 256 × 256 pixels "
            "(256 × 0.7 mm ≈ 18 cm, enough for a whole knee).")
        fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))
        axs[0].imshow(disp(y, False), cmap="gray", vmin=0, vmax=1)
        bar = 10 / PX_MM  # 1 cm in pixels
        axs[0].plot([15, 15 + bar], [240, 240], color="yellow", lw=4)
        axs[0].text(15, 232, "1 cm = 14 pixels", color="yellow", fontsize=10)
        r0, c0 = 118, 118
        axs[0].add_patch(plt.Rectangle((c0 - .5, r0 - .5), 20, 20, fill=False, ec="cyan", lw=1.5))
        axs[0].set_title("Clean slice, 256 × 256 pixels (≈ 18 × 18 cm)"); axs[0].axis("off")
        axs[1].imshow(y[r0:r0 + 20, c0:c0 + 20], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for t in np.arange(-.5, 20, 1):
            axs[1].axhline(t, color="cyan", lw=0.3); axs[1].axvline(t, color="cyan", lw=0.3)
        axs[1].set_title("Cyan box enlarged: 20 × 20 pixels = 14 × 14 mm\neach small square = one pixel = 0.7 × 0.7 mm")
        axs[1].axis("off")
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)

    # ------------------------------------------------------------------ 2 stripes
    with tabs[1]:
        st.markdown(
            "A **stripe** here means a repeating pattern of light and dark lines running in one direction, "
            "like a zebra crossing. When the patient moves during the scan, the scanner places some signal in "
            "the wrong place. Copies of the knee's edges then repeat across the image as faint parallel lines "
            "or bands: these are **ghosts**. They mostly run in one direction, because the scanner records the "
            "image one line at a time.\n\n"
            "M3's **stripe detectors** (the 8 'D' hint images) are filters that light up wherever the image "
            "contains stripes of one direction and one width: 4 directions × 2 widths (fine and wide).")
        st.subheader("a) What stripes look like (made-up patterns)")
        yy, xx = np.mgrid[0:128, 0:128]
        pats = [(np.sin(2 * np.pi * xx / 8) > 0), (np.sin(2 * np.pi * yy / 8) > 0),
                (np.sin(2 * np.pi * (xx + yy) / 11) > 0), (np.sin(2 * np.pi * xx / 24) > 0)]
        st.pyplot(grid([p.astype(float) for p in pats], ["vertical, fine", "horizontal, fine", "diagonal, fine",
                                                         "vertical, wide"], 4, size=2.6)); plt.close("all")
        st.subheader("b) The 8 stripe detectors M3 uses")
        st.markdown("Each small picture is one detector filter, enlarged. It looks for stripes matching its own "
                    "pattern. Top row: wide stripes. Bottom row: fine stripes.")
        ks, ts = [], []
        for g in meta["gabor"]:
            k = np.real(gabor_kernel(g["freq"], theta=np.deg2rad(g["theta"])))
            ks.append(k / np.abs(k).max()); ts.append(f"{STRIPE[g['theta']]}\n{'fine' if g['freq'] > .1 else 'wide'}")
        st.pyplot(grid(ks, ts, 4, size=2.4, cmap="RdBu_r", vmin=-1, vmax=1)); plt.close("all")
        st.subheader("c) Real ghosts in this slice")
        st.markdown("Left: the motion-corrupted image X. Middle: the clean rescan Y. Right: **X − Y**: "
                    "what motion added (red = X brighter, blue = X darker). Look for repeated parallel bands "
                    "in the air around the knee: those are the ghosts. The clean rescan Y is not perfect either: "
                    "with brightening on, it can show a few faint lines too, but far fewer than X.")
        lim = 0.15
        fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
        for a, im, t in [(axs[0], disp(crop(x, zoom), boost), "X (motion)"), (axs[1], disp(crop(y, zoom), boost), "Y (clean)")]:
            a.imshow(im, cmap="gray", vmin=0, vmax=1); a.set_title(t); a.axis("off")
        axs[2].imshow(crop(x - y, zoom), cmap="RdBu_r", vmin=-lim, vmax=lim); axs[2].set_title("X − Y (what motion added)")
        axs[2].axis("off"); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.subheader("d) What the 8 detectors see in this slice (X)")
        st.markdown("Bright = strong stripes of that kind at that spot. Each picture uses its own brightness "
                    "scale.")
        D = d["D"][j]
        st.pyplot(grid([crop(D[i] / max(np.percentile(D[i], 99.5), 1e-6), zoom) for i in range(8)], ts, 4, size=3.0,
                       cmap="magma")); plt.close("all")

    # ------------------------------------------------------------------ 3 filters
    with tabs[2]:
        st.markdown(
            "The 7 classical filters, each at the setting that scored best on the validation set. The number "
            "above each image is its **PSNR** against the clean scan Y: higher = closer to Y. "
            "\n\nWhat to look for: the filters make the image softer and remove fine grain, but the **ghost "
            "bands in the air stay**. Turn on 'Brighten dark areas' in the sidebar to see this clearly.")
        show_err = st.checkbox("Show error maps |image − Y| instead (bright = wrong)", key="f_err")
        ims = [x] + [d[f"pred_{m}"][j] for m in meta["methods"]] + [y]
        tt = [f"Input X (do nothing)\n{psnr(x, y):.2f} dB"] + \
             [f"{NICE[m]}\n{meta['method_info'][m]['setting']} · {psnr(d[f'pred_{m}'][j], y):.2f} dB"
              for m in meta["methods"]] + ["Clean Y (target)"]
        if show_err:
            st.pyplot(grid([crop(np.abs(i - y), zoom) for i in ims[:-1]], tt[:-1], 4, cmap="magma", vmin=0, vmax=.15))
        else:
            st.pyplot(grid([disp(crop(i, zoom), boost) for i in ims], tt, 3, size=4.0))
        plt.close("all")

    # ------------------------------------------------------------------ 4 networks
    with tabs[3]:
        st.markdown(
            "- **M1** looks at X and redraws the whole clean image.\n"
            "- **M2** looks at X and outputs only a **correction**, which is added to X.\n"
            "- **M3** is M2 plus the 15 hint images (edges, detail levels, stripe detectors).\n\n"
            "The bottom row shows what each network changed (output − X): red = made brighter, blue = made "
            "darker. Most changes are in the air around the knee (ghosts removed) and along edges.")
        nets = ["M1", "M2", "M3"]
        ims = [x] + [d[f"pred_{m}"][j] for m in nets] + [y]
        tt = [f"Input X\n{psnr(x, y):.2f} dB"] + [f"{m} output\n{psnr(d[f'pred_{m}'][j], y):.2f} dB" for m in nets] + ["Clean Y (target)"]
        st.pyplot(grid([disp(crop(i, zoom), boost) for i in ims], tt, 5, size=3.4)); plt.close("all")
        lim = 0.1
        st.pyplot(grid([crop(x - y, zoom)] + [crop(d[f"pred_{m}"][j] - x, zoom) for m in nets],
                       ["what motion added (X − Y)"] + [f"what {m} changed" for m in nets], 5, size=3.4,
                       cmap="RdBu_r", vmin=-lim, vmax=lim)); plt.close("all")
        g = d["pred_gaussian"][j]
        st.markdown(f"For comparison on this slice: Gaussian blur {psnr(g, y):.2f} dB.")

    # ------------------------------------------------------------------ 5 X vs Y
    with tabs[4]:
        st.markdown(
            "**What alignment fixed.** X and Y are two separate recordings: the motion scan and a rescan made a "
            "few minutes later. Between them, the knee shifted slightly. In Phase 1 we **slid Y left/right and "
            "up/down** (within the flat slice) until it lined up with X.\n\n"
            "**What alignment cannot fix.** Each slice is a thin cut through the knee, about 4 mm thick, with "
            "the next cut about 4 mm further along the leg. If the knee sat 1–2 mm higher or lower in the "
            "scanner during the rescan, slice 12 of Y cuts the knee at a slightly different height than slice "
            "12 of X. That is a shift **along the leg** (up/down the stack), not within the picture. Sliding "
            "the picture sideways cannot undo it, because the tissue in between was never recorded. The two "
            "slices then show slightly different anatomy, and no cleaning method can make X equal Y.\n\n"
            "This is our *likely* explanation for the ceiling at about 31.3 dB. It fits the evidence but is not "
            "proven.")
        fig, ax = plt.subplots(figsize=(9, 3.2))
        leg = plt.Rectangle((0.5, 0), 3.0, 10, color="#f0d9c8"); ax.add_patch(leg)
        for i, h in enumerate(np.arange(1, 10, 2.0)):
            ax.plot([0.3, 3.7], [h, h], color="#257de0", lw=2.5)
            ax.plot([5.3, 8.7], [h + 0.8, h + 0.8], color="#f47230", lw=2.5)
        ax.add_patch(plt.Rectangle((5.5, 0), 3.0, 10, color="#f0d9c8", zorder=0))
        ax.text(2, -1.2, "Motion scan X:\ncuts at these heights", ha="center", color="#257de0")
        ax.text(7, -1.2, "Rescan Y: knee sat ~1–2 mm differently,\nso the cuts land at slightly different heights",
                ha="center", color="#f47230")
        ax.annotate("", xy=(9.2, 3.8), xytext=(9.2, 3.0), arrowprops=dict(arrowstyle="<->"))
        ax.text(9.4, 3.3, "offset along the leg", fontsize=9)
        ax.set_xlim(0, 11.5); ax.set_ylim(-2.6, 10.5); ax.axis("off")
        ax.set_title("Side view of the leg (beige) with the slice positions (lines), not to scale", fontsize=10)
        st.pyplot(fig); plt.close(fig)
        st.subheader("This slice and its clean neighbours")
        st.markdown("Neighbouring clean slices are about 4 mm away. If X and Y were cut at slightly different "
                    "heights, X may resemble a neighbour about as much as its own Y. The number under each "
                    "image is its PSNR against X.")
        ims, tt = [x, y], ["X (motion), slice k", f"Y slice k · {psnr(y, x):.2f} dB vs X"]
        for s, name in enumerate(["k − 1", "k + 1"]):
            if d["has_nb"][j, s]:
                nb = d["y_nb"][j, s]; ims.append(nb); tt.append(f"Y slice {name} · {psnr(nb, x):.2f} dB vs X")
        st.pyplot(grid([disp(crop(i, zoom), boost) for i in ims], tt, len(ims), size=3.6)); plt.close("all")
        ncc = meta["ncc_after"][str(d["pair"][j])]
        st.markdown(f"Match score of this pair after alignment (NCC, 1 = identical): **{ncc:.2f}**. "
                    "Pairs below 0.8 were dropped from training. The 'worst-matching val pair' example shows "
                    "the lowest score we kept.")

    # ------------------------------------------------------------------ 6 knee vs background
    with tabs[5]:
        st.markdown(
            "We split each image into two regions:\n"
            "- **knee** (inside the yellow outline): the actual tissue a doctor looks at;\n"
            "- **background** (outside it): the air around the leg, which should be black.\n\n"
            "Motion ghosts spread into the air, where they are easy to spot because the air should be empty. "
            "The networks are good at erasing them. Inside the knee they improve only a little over the simple "
            "blur. That is what '*the networks win mostly in the background*' means.")
        mk = knee.astype(bool)
        meths = [("Input X", x), ("Gaussian blur", d["pred_gaussian"][j]), ("M2", d["pred_M2"][j])]
        fig, axs = plt.subplots(2, 3, figsize=(13, 9))
        for c, (n, im) in enumerate(meths):
            axs[0, c].imshow(disp(im, boost), cmap="gray", vmin=0, vmax=1)
            axs[0, c].contour(mk, levels=[0.5], colors="yellow", linewidths=0.8)
            axs[0, c].set_title(f"{n}\nknee {psnr(im, y, mk):.1f} dB · background {psnr(im, y, ~mk):.1f} dB", fontsize=10)
            axs[1, c].imshow(np.abs(np.clip(im, 0, 1) - y), cmap="magma", vmin=0, vmax=0.1)
            axs[1, c].contour(mk, levels=[0.5], colors="yellow", linewidths=0.6)
            axs[1, c].set_title(f"{n}: error |image − Y| (bright = wrong)", fontsize=10)
            for a in axs[:, c]:
                a.axis("off")
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.markdown("In the error maps, look at the **air**: the input and the blur still have bright ghost "
                    "speckle there, while M2's air is almost black. Inside the outline, all three look similar. "
                    "PSNR values in the background are much higher than in the knee, because the background is "
                    "mostly empty and easy to get right.")
