"""Restoration architectures for joint denoising + 2x super-resolution.

All models are fully convolutional and shape-agnostic (any HxW input, output
2Hx2W), so the same checkpoint handles 128->256 and 256->512.

Design constraints driven by the problem:
  * NoisyLR may lie outside [0,1] -> no input clamping / sigmoid on the input.
  * Fidelity-critical domain -> deterministic feed-forward models only.
  * Scored on H100 end-to-end throughput -> compact, fusable operators.
"""
from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #


class SimpleGate(nn.Module):
    """NAFNet's activation-free gate: split channels, multiply."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        return a * b


class LayerNorm2d(nn.Module):
    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(1, keepdim=True)
        var = x.var(1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class NAFBlock(nn.Module):
    """NAFNet block: LN -> 1x1 -> 3x3 dw -> SimpleGate -> SCA -> 1x1  (+ FFN)."""

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2,
                 use_sca: bool = True):
        super().__init__()
        dw = c * dw_expand
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.sg = SimpleGate()
        self.use_sca = use_sca
        if use_sca:
            self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                     nn.Conv2d(dw // 2, dw // 2, 1))
        self.conv3 = nn.Conv2d(dw // 2, c, 1)

        ffn = c * ffn_expand
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn, 1)
        self.conv5 = nn.Conv2d(ffn // 2, c, 1)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.conv2(self.conv1(self.norm1(inp)))
        x = self.sg(x)
        if self.use_sca:
            x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class ResBlock(nn.Module):
    """EDSR-style residual block (no normalisation)."""

    def __init__(self, c: int, act: str = "relu", res_scale: float = 1.0):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.act = {"relu": nn.ReLU(True), "gelu": nn.GELU(),
                    "silu": nn.SiLU(True), "lrelu": nn.LeakyReLU(0.1, True)}[act]
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.c2(self.act(self.c1(x))) * self.res_scale


class FreqBlock(nn.Module):
    """Global spectral mixing: 1x1 convs on the real/imag parts of the rFFT.

    Gives a full-image receptive field at O(N log N) with very few parameters,
    which is attractive for separating band-limited structure from broadband
    speckle.  Uses a residual formulation so it degrades gracefully to identity.
    """

    def __init__(self, c: int):
        super().__init__()
        self.fc1 = nn.Conv2d(c * 2, c * 2, 1)
        self.fc2 = nn.Conv2d(c * 2, c * 2, 1)
        self.act = nn.ReLU(True)
        self.spatial = nn.Conv2d(c, c, 3, padding=1)
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        B, C, H, W = x.shape
        f = torch.fft.rfft2(x.float(), norm="ortho")
        z = torch.cat([f.real, f.imag], dim=1)
        z = self.fc2(self.act(self.fc1(z)))
        r, i = z.chunk(2, dim=1)
        y = torch.fft.irfft2(torch.complex(r, i), s=(H, W), norm="ortho").to(x.dtype)
        return x + self.gamma * (y + self.spatial(x))


class ESA(nn.Module):
    """Enhanced Spatial Attention (RFDN/RLFN): cheap large-receptive-field gate."""

    def __init__(self, c: int, f: int = 16):
        super().__init__()
        self.c1 = nn.Conv2d(c, f, 1)
        self.c2 = nn.Conv2d(f, f, 3, stride=2, padding=0)
        self.c3 = nn.Conv2d(f, f, 3, padding=1)
        self.c4 = nn.Conv2d(f, c, 1)

    def forward(self, x):
        y = self.c1(x)
        z = F.max_pool2d(self.c2(y), 7, 3)
        z = F.relu(self.c3(z), inplace=True)
        z = F.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x * torch.sigmoid(self.c4(z + y))


class RLFB(nn.Module):
    """Residual Local Feature Block (RLFN, NTIRE-2022 efficient-SR winner)."""

    def __init__(self, c: int, mid: int | None = None, use_esa: bool = True):
        super().__init__()
        mid = mid or c
        self.c1 = nn.Conv2d(c, mid, 3, padding=1)
        self.c2 = nn.Conv2d(mid, mid, 3, padding=1)
        self.c3 = nn.Conv2d(mid, c, 3, padding=1)
        self.c5 = nn.Conv2d(c, c, 1)
        self.esa = ESA(c) if use_esa else nn.Identity()
        self.act = nn.LeakyReLU(0.05, inplace=True)

    def forward(self, x):
        y = self.act(self.c1(x))
        y = self.act(self.c2(y))
        y = self.act(self.c3(y))
        return self.esa(self.c5(y + x))


class CALayer(nn.Module):
    """Squeeze-excite channel attention (cheap: global pool + two 1x1)."""

    def __init__(self, c: int, r: int = 8):
        super().__init__()
        self.f = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, max(c // r, 4), 1),
                               nn.ReLU(True), nn.Conv2d(max(c // r, 4), c, 1),
                               nn.Sigmoid())

    def forward(self, x):
        return x * self.f(x)


class RCABlock(nn.Module):
    """Residual block with channel attention (RCAN-style, plain convs)."""

    def __init__(self, c: int, act: str = "relu", res_scale: float = 1.0):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.ca = CALayer(c)
        self.act = {"relu": nn.ReLU(True), "gelu": nn.GELU(),
                    "silu": nn.SiLU(True), "lrelu": nn.LeakyReLU(0.1, True)}[act]
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.ca(self.c2(self.act(self.c1(x)))) * self.res_scale


class PixelShuffleUp(nn.Module):
    def __init__(self, c: int, out_ch: int = 1, scale: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(c, out_ch * scale * scale, 3, padding=1)
        self.ps = nn.PixelShuffle(scale)

    def forward(self, x):
        return self.ps(self.conv(x))


# --------------------------------------------------------------------------- #
# full architectures
# --------------------------------------------------------------------------- #
class _Base(nn.Module):
    """Shared input handling, skip connection and output policy."""

    def __init__(self, scale: int = 2, in_ch: int = 1,
                 skip: Literal["none", "bicubic", "nearest"] = "bicubic",
                 shift: float = 0.5, vst: bool = False):
        super().__init__()
        self.scale = scale
        self.in_ch = in_ch
        self.skip = skip
        self.shift = shift
        # Variance-stabilising second input channel.  The measured noise is
        # multiplicative (var ~ x^2), so a log-type compression turns it into
        # approximately homoscedastic noise - the classic homomorphic
        # despeckling trick, supplied as an *extra* channel rather than a
        # replacement so no information is destroyed.
        self.vst = vst
        self.stem_ch = in_ch * (2 if vst else 1)

    def _vst(self, x):
        return torch.log1p(torch.clamp(x, min=0.0) * 8.0) / math.log(9.0) - 0.5

    def _pre(self, x):
        z = x - self.shift
        return torch.cat([z, self._vst(x)], dim=1) if self.vst else z

    def _post(self, y, x):
        if self.skip == "bicubic":
            up = F.interpolate(x, scale_factor=self.scale, mode="bicubic",
                               align_corners=False)
            y = y + up
        elif self.skip == "nearest":
            y = y + F.interpolate(x, scale_factor=self.scale, mode="nearest")
        else:
            y = y + self.shift
        return y


class SimpleCNN(_Base):
    """Minimal FSRCNN-style baseline: cheap, sets the learned lower bound."""

    def __init__(self, width: int = 48, depth: int = 6, **kw):
        super().__init__(**kw)
        layers = [nn.Conv2d(self.stem_ch, width, 3, padding=1), nn.ReLU(True)]
        for _ in range(depth):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.ReLU(True)]
        self.body = nn.Sequential(*layers)
        self.up = PixelShuffleUp(width, self.in_ch, self.scale)

    def forward(self, x):
        return self._post(self.up(self.body(self._pre(x))), x)


class EDSRLite(_Base):
    """Plain residual CNN (EDSR family) with pixel-shuffle upsampling."""

    def __init__(self, width: int = 64, n_blocks: int = 8, act: str = "relu",
                 res_scale: float = 1.0, **kw):
        super().__init__(**kw)
        self.head = nn.Conv2d(self.stem_ch, width, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(width, act, res_scale)
                                    for _ in range(n_blocks)])
        self.body_tail = nn.Conv2d(width, width, 3, padding=1)
        self.up = PixelShuffleUp(width, self.in_ch, self.scale)

    def forward(self, x):
        f = self.head(self._pre(x))
        f = f + self.body_tail(self.body(f))
        return self._post(self.up(f), x)


class NAFSR(_Base):
    """Plain (single-resolution) NAFNet body + pixel-shuffle upsampler."""

    def __init__(self, width: int = 48, n_blocks: int = 10, **kw):
        super().__init__(**kw)
        self.head = nn.Conv2d(self.stem_ch, width, 3, padding=1)
        self.body = nn.Sequential(*[NAFBlock(width) for _ in range(n_blocks)])
        self.body_tail = nn.Conv2d(width, width, 3, padding=1)
        self.up = PixelShuffleUp(width, self.in_ch, self.scale)

    def forward(self, x):
        f = self.head(self._pre(x))
        f = f + self.body_tail(self.body(f))
        return self._post(self.up(f), x)


class NAFUNetSR(_Base):
    """Compact NAFNet U-Net: multi-scale context, then 2x pixel-shuffle head.

    Padding to a multiple of 2**levels is handled internally so arbitrary input
    sizes work at inference.
    """

    def __init__(self, width: int = 32, enc: tuple = (1, 1, 2),
                 mid: int = 2, dec: tuple = (1, 1, 1), freq_mid: bool = False, **kw):
        super().__init__(**kw)
        self.levels = len(enc)
        self.head = nn.Conv2d(self.stem_ch, width, 3, padding=1)
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        c = width
        for n in enc:
            self.encoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, c * 2, 2, stride=2))
            c *= 2
        mids = [NAFBlock(c) for _ in range(mid)]
        if freq_mid:
            mids.insert(len(mids) // 2, FreqBlock(c))
        self.middle = nn.Sequential(*mids)
        self.decoders, self.ups = nn.ModuleList(), nn.ModuleList()
        for n in dec:
            self.ups.append(nn.Sequential(nn.Conv2d(c, c * 2, 1, bias=False),
                                          nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
        self.up = PixelShuffleUp(c, self.in_ch, self.scale)

    def forward(self, x):
        m = 2 ** self.levels
        H, W = x.shape[-2:]
        ph, pw = (-H) % m, (-W) % m
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x

        f = self.head(self._pre(xp))
        skips = []
        for e, d in zip(self.encoders, self.downs):
            f = e(f)
            skips.append(f)
            f = d(f)
        f = self.middle(f)
        for u, dec, s in zip(self.ups, self.decoders, reversed(skips)):
            f = u(f) + s
            f = dec(f)
        y = self.up(f)
        if ph or pw:
            y = y[..., : H * self.scale, : W * self.scale]
        return self._post(y, x)


class FreqNAFSR(_Base):
    """NAF body with interleaved global spectral blocks."""

    def __init__(self, width: int = 48, n_blocks: int = 8, freq_every: int = 4, **kw):
        super().__init__(**kw)
        self.head = nn.Conv2d(self.stem_ch, width, 3, padding=1)
        body = []
        for i in range(n_blocks):
            body.append(NAFBlock(width))
            if (i + 1) % freq_every == 0:
                body.append(FreqBlock(width))
        self.body = nn.Sequential(*body)
        self.body_tail = nn.Conv2d(width, width, 3, padding=1)
        self.up = PixelShuffleUp(width, self.in_ch, self.scale)

    def forward(self, x):
        f = self.head(self._pre(x))
        f = f + self.body_tail(self.body(f))
        return self._post(self.up(f), x)


class TwoStageSR(_Base):
    """Explicit denoise-at-LR then super-resolve, with a deep-supervision hook."""

    def __init__(self, width: int = 40, n_dn: int = 5, n_sr: int = 5, **kw):
        super().__init__(**kw)
        self.dn_head = nn.Conv2d(self.stem_ch, width, 3, padding=1)
        self.dn_body = nn.Sequential(*[NAFBlock(width) for _ in range(n_dn)])
        self.dn_tail = nn.Conv2d(width, self.in_ch, 3, padding=1)
        self.sr_head = nn.Conv2d(self.in_ch + width, width, 3, padding=1)
        self.sr_body = nn.Sequential(*[NAFBlock(width) for _ in range(n_sr)])
        self.up = PixelShuffleUp(width, self.in_ch, self.scale)
        self.lr_out: torch.Tensor | None = None

    def forward(self, x):
        f = self.dn_body(self.dn_head(self._pre(x)))
        lr_clean = x + self.dn_tail(f)
        self.lr_out = lr_clean
        g = self.sr_body(self.sr_head(torch.cat([lr_clean - self.shift, f], 1)))
        if self.skip == "bicubic":
            up = F.interpolate(lr_clean, scale_factor=self.scale, mode="bicubic",
                               align_corners=False)
            return self.up(g) + up
        return self._post(self.up(g), x)


# --------------------------------------------------------------------------- #
class RLFNSR(_Base):
    """RLFN backbone: plain-conv residual local feature blocks + ESA."""

    def __init__(self, width: int = 48, n_blocks: int = 6, use_esa: bool = True, **kw):
        super().__init__(**kw)
        self.head = nn.Conv2d(self.stem_ch, width, 3, padding=1)
        self.body = nn.Sequential(*[RLFB(width, use_esa=use_esa)
                                    for _ in range(n_blocks)])
        self.body_tail = nn.Conv2d(width, width, 3, padding=1)
        self.up = PixelShuffleUp(width, self.in_ch, self.scale)

    def forward(self, x):
        f = self.head(self._pre(x))
        f = f + self.body_tail(self.body(f))
        return self._post(self.up(f), x)


class RCANLite(_Base):
    """Residual channel-attention CNN: EDSR body + squeeze-excite."""

    def __init__(self, width: int = 48, n_blocks: int = 8, act: str = "relu",
                 res_scale: float = 1.0, **kw):
        super().__init__(**kw)
        self.head = nn.Conv2d(self.stem_ch, width, 3, padding=1)
        self.body = nn.Sequential(*[RCABlock(width, act, res_scale)
                                    for _ in range(n_blocks)])
        self.body_tail = nn.Conv2d(width, width, 3, padding=1)
        self.up = PixelShuffleUp(width, self.in_ch, self.scale)

    def forward(self, x):
        f = self.head(self._pre(x))
        f = f + self.body_tail(self.body(f))
        return self._post(self.up(f), x)


class EDSRFreq(_Base):
    """EDSR body with a single global spectral block in the middle."""

    def __init__(self, width: int = 48, n_blocks: int = 8, act: str = "relu",
                 n_freq: int = 1, **kw):
        super().__init__(**kw)
        self.head = nn.Conv2d(self.stem_ch, width, 3, padding=1)
        blocks, step = [], max(n_blocks // (n_freq + 1), 1)
        for i in range(n_blocks):
            blocks.append(ResBlock(width, act))
            if n_freq and (i + 1) % step == 0 and sum(
                    isinstance(b, FreqBlock) for b in blocks) < n_freq:
                blocks.append(FreqBlock(width))
        self.body = nn.Sequential(*blocks)
        self.body_tail = nn.Conv2d(width, width, 3, padding=1)
        self.up = PixelShuffleUp(width, self.in_ch, self.scale)

    def forward(self, x):
        f = self.head(self._pre(x))
        f = f + self.body_tail(self.body(f))
        return self._post(self.up(f), x)


class EDSRUNet(_Base):
    """Multi-scale plain-conv encoder/decoder + 2x pixel-shuffle head.

    Gives a wide receptive field far more cheaply than stacking 3x3 blocks at
    full resolution, which matters for separating broadband speckle from
    genuine periodic structure.
    """

    def __init__(self, width: int = 40, enc: tuple = (2, 2), mid: int = 3,
                 dec: tuple = (2, 2), act: str = "relu", **kw):
        super().__init__(**kw)
        self.levels = len(enc)
        self.head = nn.Conv2d(self.stem_ch, width, 3, padding=1)
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        c = width
        for n in enc:
            self.encoders.append(nn.Sequential(*[ResBlock(c, act) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, int(c * 1.5), 3, stride=2, padding=1))
            c = int(c * 1.5)
        self.middle = nn.Sequential(*[ResBlock(c, act) for _ in range(mid)])
        self.ups, self.decoders, self.fuse = (nn.ModuleList(), nn.ModuleList(),
                                              nn.ModuleList())
        for n in dec:
            nc = int(c / 1.5)
            self.ups.append(nn.Sequential(nn.Conv2d(c, nc * 4, 1), nn.PixelShuffle(2)))
            self.fuse.append(nn.Conv2d(nc * 2, nc, 1))
            self.decoders.append(nn.Sequential(*[ResBlock(nc, act) for _ in range(n)]))
            c = nc
        self.up = PixelShuffleUp(c, self.in_ch, self.scale)

    def forward(self, x):
        m = 2 ** self.levels
        H, W = x.shape[-2:]
        ph, pw = (-H) % m, (-W) % m
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        f = self.head(self._pre(xp))
        skips = []
        for e, d in zip(self.encoders, self.downs):
            f = e(f)
            skips.append(f)
            f = d(f)
        f = self.middle(f)
        for u, fu, dec, s in zip(self.ups, self.fuse, self.decoders, reversed(skips)):
            f = dec(fu(torch.cat([u(f), s], 1)))
        y = self.up(f)
        if ph or pw:
            y = y[..., : H * self.scale, : W * self.scale]
        return self._post(y, x)


class SPAB(nn.Module):
    """Swift Parameter-free Attention Block (Wan et al., SPAN, arXiv:2311.12770).

    Three 3x3 convolutions produce a feature map; an activation that is
    *symmetric about the origin* (shifted sigmoid) turns that same map into an
    attention mask at zero parameter cost.  All-plain convolutions, so it is
    fast both on CPU (MKL-DNN) and on H100 tensor cores.
    """

    def __init__(self, c: int, mid: int | None = None):
        super().__init__()
        mid = mid or c
        self.c1 = nn.Conv2d(c, mid, 3, padding=1)
        self.c2 = nn.Conv2d(mid, mid, 3, padding=1)
        self.c3 = nn.Conv2d(mid, c, 3, padding=1)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        o1 = self.act(self.c1(x))
        o2 = self.act(self.c2(o1))
        o3 = self.c3(o2)
        att = torch.sigmoid(o3) - 0.5          # symmetric about the origin
        return (o3 + x) * att, o1


class SPANSR(_Base):
    """SPAN backbone with hierarchical feature aggregation."""

    def __init__(self, width: int = 48, n_blocks: int = 6, **kw):
        super().__init__(**kw)
        self.head = nn.Conv2d(self.stem_ch, width, 3, padding=1)
        self.blocks = nn.ModuleList([SPAB(width) for _ in range(n_blocks)])
        self.cat = nn.Conv2d(width * 4, width, 1)
        self.up = PixelShuffleUp(width, self.in_ch, self.scale)

    def forward(self, x):
        f0 = self.head(self._pre(x))
        f = f0
        first = last_mid = None
        for i, b in enumerate(self.blocks):
            f, mid = b(f)
            if i == 0:
                first = f
            if i == len(self.blocks) - 2:
                last_mid = mid
        f = self.cat(torch.cat([f0, f, first, last_mid], 1))
        return self._post(self.up(f), x)


REGISTRY = {
    "simple_cnn": SimpleCNN,
    "span_sr": SPANSR,
    "edsr_lite": EDSRLite,
    "rlfn_sr": RLFNSR,
    "rcan_lite": RCANLite,
    "edsr_freq": EDSRFreq,
    "edsr_unet": EDSRUNet,
    "naf_sr": NAFSR,
    "naf_unet_sr": NAFUNetSR,
    "freq_naf_sr": FreqNAFSR,
    "two_stage": TwoStageSR,
}


def build_model(name: str, **kwargs) -> nn.Module:
    if name not in REGISTRY:
        raise KeyError(f"unknown model '{name}'; have {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
