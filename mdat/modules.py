"""MDAT-YOLO building blocks in plain PyTorch.

Built from what the paper states (Biswas et al., Sci Rep 16, 12624, 2026). The paper
leaves several details open (kernel counts, heads, controller sizes), so the choices below
are marked "ASSUMPTION" and exposed as constructor arguments.

* DWConv_O - depthwise conv -> channel attention (ECA or SE) -> 1x1 pointwise conv.
* ODConv2d / ODConvBlock - omni-dimensional dynamic convolution with the "++" changes:
  one shared controller feeds four attention heads (input channel, output filter, spatial,
  kernel) and the heads are conditioned on the channel attention (cross-dimension fusion).
* C3TR - a C3 block whose bottlenecks are replaced by a transformer block.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # Use Ultralytics' Conv so BatchNorm folding (model.fuse()) treats our layers like the baseline's.
    from ultralytics.nn.modules import Conv
except Exception:  # pragma: no cover - only used when ultralytics is absent (unit tests)
    def _autopad(k, p=None, d=1):
        if d > 1:
            k = d * (k - 1) + 1
        return k // 2 if p is None else p

    class Conv(nn.Module):  # minimal stand-in with the same signature
        def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
            super().__init__()
            self.conv = nn.Conv2d(c1, c2, k, s, _autopad(k, p, d), groups=g, dilation=d, bias=False)
            self.bn = nn.BatchNorm2d(c2)
            self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

        def forward(self, x):
            return self.act(self.bn(self.conv(x)))


# ============================================================================ DWConv_O
class ECA(nn.Module):
    """Efficient channel attention: 1-D conv over the channel descriptor."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = max(t if t % 2 else t + 1, 3)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        y = self.pool(x).squeeze(-1).transpose(-1, -2)          # B,1,C
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)         # B,C,1,1
        return x * torch.sigmoid(y)


class SE(nn.Module):
    """Squeeze-and-excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(self.pool(x))


class DWConv_O(nn.Module):
    """Optimised depthwise-separable convolution.

    depthwise kxk (stride s) + BN + act  ->  channel attention  ->  pointwise 1x1 + BN + act.
    Drop-in replacement for ``Conv(c1, c2, k, s)``. The paper mentions fusing adjacent
    depthwise layers at inference; here BN folding happens through ``model.fuse()``.
    """

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1, attention: str = "eca", act=True):
        super().__init__()
        self.dw = Conv(c1, c1, k, s, g=c1, act=act)
        self.att = ECA(c1) if attention == "eca" else SE(c1) if attention == "se" else nn.Identity()
        self.pw = Conv(c1, c2, 1, 1, act=act)

    def forward(self, x):
        return self.pw(self.att(self.dw(x)))


# ============================================================================ ODConv++
class OmniAttention(nn.Module):
    """Shared controller + four attention heads (channel, filter, spatial, kernel).

    ASSUMPTION (paper is vague): the global descriptor is avg-pool + max-pool; GroupNorm
    replaces BatchNorm so a batch of 1 works in training; the spatial/filter/kernel heads
    see the controller state plus a projection of the channel attention ("cross-dimension
    fusion"). Set ``plus=False`` to get plain ODConv attention.
    """

    def __init__(self, c1, c2, k, groups=1, kernel_num=4, reduction=1 / 16, min_channel=16, temperature=1.0, plus=True):
        super().__init__()
        hidden = max(int(c1 * reduction), min_channel)
        self.plus, self.temperature, self.k, self.kernel_num = plus, temperature, k, kernel_num
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1) if plus else None
        self.fc = nn.Conv2d(c1, hidden, 1, bias=False)
        self.norm = nn.GroupNorm(1, hidden)
        self.act = nn.ReLU(inplace=True)
        self.channel_fc = nn.Conv2d(hidden, c1, 1)
        self.mix = nn.Conv2d(c1, hidden, 1, bias=False) if plus else None
        depthwise = c1 == groups and c1 == c2
        self.filter_fc = None if depthwise else nn.Conv2d(hidden, c2, 1)
        self.spatial_fc = None if k == 1 else nn.Conv2d(hidden, k * k, 1)
        self.kernel_fc = None if kernel_num == 1 else nn.Conv2d(hidden, kernel_num, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        b = x.shape[0]
        d = self.avg(x)
        if self.plus:
            d = d + self.max(x)
        h = self.act(self.norm(self.fc(d)))
        ca = torch.sigmoid(self.channel_fc(h) / self.temperature)             # B,C1,1,1
        if self.plus:
            h = self.act(h + self.mix(ca))                                    # cross-dimension fusion
        fa = 1.0 if self.filter_fc is None else torch.sigmoid(self.filter_fc(h) / self.temperature)   # B,C2,1,1
        sa = 1.0 if self.spatial_fc is None else torch.sigmoid(
            self.spatial_fc(h).reshape(b, 1, 1, 1, self.k, self.k) / self.temperature)                # B,1,1,1,k,k
        ka = 1.0 if self.kernel_fc is None else F.softmax(
            self.kernel_fc(h).reshape(b, self.kernel_num, 1, 1, 1, 1) / self.temperature, dim=1)       # B,K,1,1,1,1
        return ca, fa, sa, ka


class ODConv2d(nn.Module):
    """Omni-dimensional dynamic convolution (Li et al., ICLR 2022) with optional '++' attention."""

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, kernel_num=4, plus=True):
        super().__init__()
        self.c1, self.c2, self.k, self.s, self.g, self.d, self.kernel_num = c1, c2, k, s, g, d, kernel_num
        self.p = d * (k - 1) // 2 if p is None else p
        # Stored 4-D on purpose: Module.to(memory_format=torch.channels_last), which Ultralytics uses,
        # raises "required rank 4 tensor" on 5-D parameters. forward() reshapes to (K, O, I, k, k).
        self.weight = nn.Parameter(torch.empty(kernel_num * c2, c1 // g, k, k))
        for i in range(kernel_num):
            nn.init.kaiming_normal_(self.weight[i * c2:(i + 1) * c2], mode="fan_out", nonlinearity="relu")
        self.attention = OmniAttention(c1, c2, k, g, kernel_num, plus=plus)

    def forward(self, x):
        b, c, h, w = x.shape
        ca, fa, sa, ka = self.attention(x)
        x = (x * ca).reshape(1, b * c, h, w)
        w = self.weight.reshape(self.kernel_num, self.c2, self.c1 // self.g, self.k, self.k)
        agg = sa * ka * w.unsqueeze(0)                            # B,K,O,I,k,k (batch dim may be 1)
        if agg.shape[0] != b:
            agg = agg.expand(b, *agg.shape[1:])
        agg = agg.sum(dim=1).reshape(b * self.c2, self.c1 // self.g, self.k, self.k)
        out = F.conv2d(x, agg, None, self.s, self.p, self.d, groups=self.g * b)
        out = out.reshape(b, self.c2, out.shape[-2], out.shape[-1])
        return out * fa


class ODConvBlock(nn.Module):
    """ODConv++ + BN + SiLU: replaces the 3x3 ``Conv`` inside a bottleneck."""

    def __init__(self, c1, c2, k=3, s=1, g=1, kernel_num=4, plus=True, act=True):
        super().__init__()
        self.od = ODConv2d(c1, c2, k, s, g=g, kernel_num=kernel_num, plus=plus)
        self.norm = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.norm(self.od(x)))


# ============================================================================ C3TR
class TransformerLayer(nn.Module):
    """Original YOLOv5 layer (post-residual, no normalisation). ``stable=True`` makes it trainable from
    random init: pre-LayerNorm on both branches and zero-initialised output projections, so the block
    starts as an identity map (standard fix; the paper does not specify this detail)."""

    def __init__(self, c, num_heads, stable=False):
        super().__init__()
        self.stable = stable
        self.q = nn.Linear(c, c, bias=False)
        self.k = nn.Linear(c, c, bias=False)
        self.v = nn.Linear(c, c, bias=False)
        self.ma = nn.MultiheadAttention(embed_dim=c, num_heads=num_heads)
        self.fc1 = nn.Linear(c, c, bias=False)
        self.fc2 = nn.Linear(c, c, bias=False)
        if stable:
            self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
            nn.init.zeros_(self.ma.out_proj.weight)
            nn.init.zeros_(self.ma.out_proj.bias)
            nn.init.zeros_(self.fc2.weight)

    def forward(self, x):                                          # x: (L, B, C)
        if self.stable:
            y = self.n1(x)
            x = self.ma(self.q(y), self.k(y), self.v(y))[0] + x
            return self.fc2(self.fc1(self.n2(x))) + x
        x = self.ma(self.q(x), self.k(x), self.v(x))[0] + x
        return self.fc2(self.fc1(x)) + x


class TransformerBlock(nn.Module):
    def __init__(self, c1, c2, num_heads, num_layers, stable=False):
        super().__init__()
        self.conv = Conv(c1, c2) if c1 != c2 else None
        self.linear = nn.Linear(c2, c2)                            # learnable position embedding
        self.tr = nn.Sequential(*(TransformerLayer(c2, num_heads, stable) for _ in range(num_layers)))
        self.c2 = c2

    def forward(self, x):
        if self.conv is not None:
            x = self.conv(x)
        b, _, h, w = x.shape
        p = x.flatten(2).permute(2, 0, 1)                          # (H*W, B, C)
        p = self.tr(p + self.linear(p))
        return p.permute(1, 2, 0).reshape(b, self.c2, h, w)


class C3TR(nn.Module):
    """C3 block with a transformer block in place of the bottleneck stack.

    Same cv1/cv2/cv3 shapes as Ultralytics' ``C3`` (so those weights transfer from a
    pretrained checkpoint); only ``m`` is new. ``heads`` must divide ``int(c2 * e)``.
    """

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, heads=4, stable=False):
        super().__init__()
        c_ = int(c2 * e)
        if c_ % heads:
            raise ValueError(f"C3TR hidden width {c_} is not divisible by heads={heads}")
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = TransformerBlock(c_, c_, heads, n, stable)

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))
