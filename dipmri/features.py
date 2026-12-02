"""Fixed (non-learnable) DIP representations computed on the GPU: G (gradients), H (Laplacian pyramid),
D (Gabor magnitudes), plus the R control (15 fixed random filters). See PLAN.md §3 and §6.

Each channel is standardised with a mean/std measured on the training set (`fit_stats`); the stats are
buffers, so they are saved inside every checkpoint.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.filters import gabor_kernel

# skimage theta -> stripe orientation the filter responds to (checked on synthetic stripe images during development)
STRIPE = {0: "vertical", 45: "diagonal /", 90: "horizontal", 135: "diagonal \\"}


def _conv(x, w):
    p = w.shape[-1] // 2
    return F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), w)


def _fftconv(x, w):
    """Same result as _conv (reflect padding, cross-correlation) via FFT — ~100× faster for 45×45 kernels.
    x: (B,1,H,W), w: (C,1,k,k) -> (B,C,H,W)."""
    k = w.shape[-1]; p = k // 2
    xp = F.pad(x, (p, p, p, p), mode="reflect")
    hp, wp = xp.shape[-2:]
    W = torch.fft.rfft2(w.flip(-2, -1)[:, 0], s=(hp, wp))           # flip: correlation via convolution
    y = torch.fft.irfft2(torch.fft.rfft2(xp[:, 0])[:, None] * W[None], s=(hp, wp))
    return y[..., 2 * p:2 * p + x.shape[-2], 2 * p:2 * p + x.shape[-1]]


class DIPFeatures(nn.Module):
    def __init__(self, blocks=("G", "H", "D"), pyr_levels=3, gabor_freqs=(0.08, 0.2),
                 gabor_thetas=(0, 45, 90, 135), n_random=15, random_ksize=7, random_seed=1234):
        super().__init__()
        self.blocks = tuple(blocks)
        self.pyr_levels = pyr_levels
        sob = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        self.register_buffer("sobel", torch.stack([sob, sob.T]).unsqueeze(1))       # gx, gy
        b = torch.tensor([1., 4., 6., 4., 1.])
        self.register_buffer("binom", (torch.outer(b, b) / 256).view(1, 1, 5, 5))
        # Gabor: one (real, imag) pair per (freq, theta); kernels grouped by size (one per freq)
        self.gabor_meta = [(f, t) for f in gabor_freqs for t in gabor_thetas]
        self._gabor_names = []
        for i, f in enumerate(gabor_freqs):
            ks = [gabor_kernel(f, theta=np.deg2rad(t)) for t in gabor_thetas]
            s = max(k.shape[0] for k in ks)  # skimage sizes vary with angle: zero-pad to a common centred size
            ks = [np.pad(k, [((s - k.shape[0]) // 2,) * 2, ((s - k.shape[1]) // 2,) * 2]) for k in ks]
            w = torch.stack([torch.from_numpy(np.stack([k.real, k.imag])).float() for k in ks])
            self.register_buffer(f"gabor{i}", w.reshape(-1, 1, *w.shape[-2:]))  # (2T,1,k,k)
            self._gabor_names.append(f"gabor{i}")
        g = torch.Generator().manual_seed(random_seed)
        r = torch.randn(n_random, 1, random_ksize, random_ksize, generator=g)
        r = r / r.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        self.register_buffer("rand", r)
        n = self.n_channels
        self.register_buffer("mean", torch.zeros(1, n, 1, 1))
        self.register_buffer("std", torch.ones(1, n, 1, 1))
        self.register_buffer("fitted", torch.tensor(False))

    @property
    def n_channels(self):
        return sum({"G": 3, "H": self.pyr_levels + 1, "D": len(self.gabor_meta), "R": self.rand.shape[0]
                    if hasattr(self, "rand") else 15}[b] for b in self.blocks)

    # ---- individual blocks (input x: (B,1,H,W) float32)
    def G(self, x):
        g = _conv(x, self.sobel)
        return torch.cat([g, g.norm(dim=1, keepdim=True)], 1)

    def pyramid(self, x):
        bands, cur = [], x
        for _ in range(self.pyr_levels):
            down = _conv(cur, self.binom)[..., ::2, ::2]
            up = F.interpolate(down, size=cur.shape[-2:], mode="bilinear", align_corners=False)
            bands.append(cur - up)
            cur = down
        return bands, cur

    @staticmethod
    def collapse(bands, low):
        rec = low
        for b in reversed(bands):
            rec = F.interpolate(rec, size=b.shape[-2:], mode="bilinear", align_corners=False) + b
        return rec

    def H(self, x):
        bands, low = self.pyramid(x)
        size = x.shape[-2:]
        up = lambda t: t if t.shape[-2:] == size else F.interpolate(t, size=size, mode="bilinear",
                                                                     align_corners=False)
        return torch.cat([up(b) for b in bands] + [up(low)], 1)

    def D(self, x):
        out = []
        for name in self._gabor_names:
            r = _fftconv(x, getattr(self, name))              # (B, 2T, H, W): re0, im0, re1, im1, ...
            r = r.view(r.shape[0], -1, 2, *r.shape[-2:])
            out.append(r.norm(dim=2))
        return torch.cat(out, 1)

    def R(self, x):
        return _conv(x, self.rand)

    def raw(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            return torch.cat([getattr(self, b)(x) for b in self.blocks], 1)

    def forward(self, x):
        return (self.raw(x) - self.mean) / self.std

    @torch.no_grad()
    def fit_stats(self, batches):
        s = s2 = n = 0
        for x in batches:
            f = self.raw(x).double()
            s = s + f.sum((0, 2, 3)); s2 = s2 + (f * f).sum((0, 2, 3)); n += f[:, 0].numel()
        m = s / n
        sd = (s2 / n - m * m).clamp_min(1e-12).sqrt()
        self.mean.copy_(m.view(1, -1, 1, 1).float()); self.std.copy_(sd.view(1, -1, 1, 1).float())
        self.fitted.fill_(True)
