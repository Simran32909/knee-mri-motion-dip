"""Classical (non-learned) baselines, PLAN §5. Every method maps one 2-D slice X (float, [0, 1]) to a
prediction of Y; outputs are clipped to [0, 1] by the caller. Hyper-parameters are grid-searched on VAL
(scripts/20_classical.py); test is only touched at final evaluation.

Methods
    identity     do nothing (the "uncorrected" row)
    gaussian     Gaussian blur, sigma in px
    median       median filter, k x k window
    wiener       scipy.signal.wiener, window size, noise power (None = estimated from the slice)
    butterworth  isotropic Butterworth low-pass in the Fourier domain, cutoff as fraction of Nyquist, order
    directional  ONE-AXIS Butterworth low-pass: smooths only along one image axis (the assumed phase-encode
                 axis, where motion ghosts are repeated). axis = 'ud' (up-down), 'lr' (left-right) or
                 'auto' (per scan, the axis along which X has relatively more high-frequency energy).
                 Phase 2 could not determine the ghost direction reliably per scan, so the axis is a
                 hyper-parameter chosen on val.
    wavelet      skimage.restoration.denoise_wavelet (BayesShrink / VisuShrink, soft threshold)
    nlm          skimage.restoration.denoise_nl_means (fast mode), h = multiple of the estimated noise sigma
"""
import itertools

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import wiener as _wiener
from skimage.restoration import denoise_nl_means, denoise_wavelet, estimate_sigma


def _freq(h, w):
    """Frequency coordinates as a fraction of Nyquist (−1..1), fft2 layout."""
    return np.fft.fftfreq(h)[:, None] * 2, np.fft.fftfreq(w)[None, :] * 2


def butter_mask(h, w, cutoff, order, axis=None):
    fy, fx = _freq(h, w)
    r = {None: np.hypot(fy, fx), "ud": np.abs(fy) + 0 * fx, "lr": np.abs(fx) + 0 * fy}[axis]
    return 1.0 / (1.0 + (r / cutoff) ** (2 * order))


def fourier_filter(x, mask):
    return np.real(np.fft.ifft2(np.fft.fft2(x) * mask))


def hf_axis(x, thr=0.3):
    """'ud' or 'lr': the axis along which X has more Fourier energy beyond thr·Nyquist (excluding the other
    axis' own high band, so a single bright edge does not decide it)."""
    p = np.abs(np.fft.fft2(x)) ** 2
    fy, fx = _freq(*x.shape)
    ud = p[(np.abs(fy) > thr) & (np.abs(fx) <= thr)].sum()
    lr = p[(np.abs(fx) > thr) & (np.abs(fy) <= thr)].sum()
    return "ud" if ud >= lr else "lr"


def apply(method, x, p, axis_hint=None):
    """x: 2-D float64 slice. p: dict of hyper-parameters. axis_hint: per-scan axis for directional/auto."""
    if method == "identity":
        return x
    if method == "gaussian":
        return ndi.gaussian_filter(x, p["sigma"])
    if method == "median":
        return ndi.median_filter(x, size=p["k"])
    if method == "wiener":
        with np.errstate(divide="ignore", invalid="ignore"):
            out = _wiener(x, p["win"], p["noise"])
        return np.where(np.isfinite(out), out, x)  # flat (zero-variance) background: keep X
    if method == "butterworth":
        return fourier_filter(x, butter_mask(*x.shape, p["cutoff"], p["order"]))
    if method == "directional":
        ax = p["axis"] if p["axis"] != "auto" else (axis_hint or hf_axis(x))
        return fourier_filter(x, butter_mask(*x.shape, p["cutoff"], p["order"], axis=ax))
    if method == "wavelet":
        return denoise_wavelet(x, method=p["method"], wavelet=p["wavelet"], mode="soft",
                               rescale_sigma=True, sigma=p["sigma"])
    if method == "nlm":
        s = float(estimate_sigma(x))
        return denoise_nl_means(x, h=p["h"] * max(s, 1e-4), sigma=s, patch_size=5, patch_distance=6,
                                fast_mode=True)
    raise ValueError(method)


def _grid(**kv):
    keys = list(kv)
    return [dict(zip(keys, v)) for v in itertools.product(*kv.values())]


GRIDS = {
    "identity": [{}],
    "gaussian": _grid(sigma=[0.3, 0.4, 0.5, 0.6, 0.7, 1.0, 1.5]),
    "median": _grid(k=[3, 5, 7]),
    "wiener": _grid(win=[3, 5, 7, 9], noise=[None, 1e-4, 1e-3, 3e-3, 1e-2]),
    "butterworth": _grid(cutoff=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5], order=[1, 2, 4]),
    "directional": _grid(axis=["ud", "lr", "auto"], cutoff=[0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5], order=[1, 2, 4]),
    "wavelet": _grid(method=["BayesShrink", "VisuShrink"], wavelet=["db1", "db2", "sym4"],
                     sigma=[None, 0.01, 0.02, 0.04]),
    "nlm": _grid(h=[1.0, 2.0, 3.0, 4.0, 6.0, 8.0]),
}
