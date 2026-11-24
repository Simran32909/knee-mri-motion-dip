"""Shared U-Net backbone and the restorers built on it (PLAN.md §4, §6).

All learned models share the same 4-level U-Net (base width 32, Conv-GroupNorm-SiLU ×2 blocks, strided-
conv down, bilinear+conv up); only the input stem differs:
    M1  direct     inputs=[]            residual=False
    M2  residual   inputs=[]            residual=True
    M3  FG-ResUNet inputs=[G,H,D]       residual=True   (1+3+4+8 = 16 input channels)
    ablations      inputs=any subset of G/H/D
    random control inputs=[R]           (X + 15 fixed random filters)
    learnable stem learn_stem=15        (X + 15 channels from a learnable 7×7 conv)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import DIPFeatures


def gn(c):
    return nn.GroupNorm(min(8, c), c)


class Block(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1), gn(cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), gn(cout), nn.SiLU())


class Up(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.block = Block(2 * cout, cout)

    def forward(self, x, skip):
        x = self.conv(F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False))
        return self.block(torch.cat([x, skip], 1))


class UNet(nn.Module):
    def __init__(self, cin, cout=1, base=32, levels=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(levels + 1)]  # 32 64 128 256 512
        self.inc = Block(cin, ch[0])
        self.downs = nn.ModuleList(nn.Sequential(nn.Conv2d(ch[i], ch[i], 3, stride=2, padding=1),
                                                 Block(ch[i], ch[i + 1])) for i in range(levels))
        self.ups = nn.ModuleList(Up(ch[i + 1], ch[i]) for i in reversed(range(levels)))
        self.head = nn.Conv2d(ch[0], cout, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(skips[-1]))
        h = skips.pop()
        for u in self.ups:
            h = u(h, skips.pop())
        return self.head(h)


class Restorer(nn.Module):
    def __init__(self, inputs=(), residual=True, learn_stem=0, base=32, levels=4, features=None):
        super().__init__()
        self.residual = residual
        self.feats = DIPFeatures(blocks=inputs, **(features or {})) if inputs else None
        self.stem = nn.Conv2d(1, learn_stem, 7, padding=3) if learn_stem else None
        cin = 1 + (self.feats.n_channels if self.feats else 0) + learn_stem
        self.net = UNet(cin, 1, base, levels)
        if residual:  # start as the identity map: Ŷ = X
            nn.init.zeros_(self.net.head.weight); nn.init.zeros_(self.net.head.bias)

    def forward(self, x):
        z = [x]
        if self.feats is not None:
            z.append(self.feats(x).to(x.dtype))
        if self.stem is not None:
            z.append(self.stem(x))
        out = self.net(torch.cat(z, 1) if len(z) > 1 else x)
        return x + out if self.residual else out


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
