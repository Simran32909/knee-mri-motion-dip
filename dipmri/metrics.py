"""Torch PSNR / SSIM used for the training loss and validation (data range 1).
The full evaluation metric suite (HFEN, GMSD, edge F1, spectral errors, per-patient aggregation) lives in
scripts/40_evaluate.py later. SSIM = Gaussian window 11, sigma 1.5 (Wang et al.), matches
skimage.metrics.structural_similarity(gaussian_weights=True, sigma=1.5, use_sample_covariance=False).
"""
import torch
import torch.nn.functional as F


def _gauss(sigma=1.5, size=11, device=None):
    t = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return torch.outer(g, g).view(1, 1, size, size)


def ssim_map(a, b, data_range=1.0):
    w = _gauss(device=a.device)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    f = lambda t: F.conv2d(t, w)  # 'valid' — same as skimage, which crops the border
    ma, mb = f(a), f(b)
    va, vb, cov = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    return ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))


def ssim(a, b, data_range=1.0):
    """Per-image SSIM, shape (B,)."""
    return ssim_map(a, b, data_range).mean((1, 2, 3))


def psnr(a, b, data_range=1.0, mask=None):
    """Per-image PSNR in dB, shape (B,). With mask: MSE only inside the mask."""
    se = (a - b) ** 2
    if mask is None:
        mse = se.mean((1, 2, 3))
    else:
        m = mask.float()
        mse = (se * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp_min(1)
    return 10 * torch.log10(data_range ** 2 / mse.clamp_min(1e-12))


def loss_fn(pred, y, ssim_w=0.2):
    return F.l1_loss(pred, y) + ssim_w * (1 - ssim(pred, y).mean())
