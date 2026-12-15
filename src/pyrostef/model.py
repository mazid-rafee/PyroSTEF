"""PyroSTEF: spatial encoder-decoder with global learned temporal fusion.

The encoder-decoder uses temporal kernel size 1 everywhere, so every observation
is processed with shared weights and the decoder returns one feature map per
observation, shaped (B, C, T, H, W). A temporal pooling step collapses T, and a
2D head predicts the progression logit map.

``SpatialEncoderDecoder`` pools with an arithmetic mean over T (the TS2
configuration). ``PyroSTEF`` replaces that mean with

    w_t = softmax(l_t + s * p_t),   Z = sum_t w_t F_t

where l are trainable logits, s is a trainable scalar and p is a fixed linear
prior that increases toward the most recent observation.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock3D(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool3d(1)
        mid = max(ch // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(ch, mid, bias=False),
            nn.ReLU(True),
            nn.Linear(mid, ch, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        return x * self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1, 1)


class ResBlock3D(nn.Module):
    def __init__(self, ic: int, oc: int, se_reduction: int = 8):
        super().__init__()
        self.conv1 = nn.Conv3d(ic, oc, (1, 3, 3), padding=(0, 1, 1), bias=False)
        self.bn1 = nn.BatchNorm3d(oc)
        self.conv2 = nn.Conv3d(oc, oc, (1, 3, 3), padding=(0, 1, 1), bias=False)
        self.bn2 = nn.BatchNorm3d(oc)
        self.se = SEBlock3D(oc, se_reduction)
        self.skip = nn.Conv3d(ic, oc, 1, bias=False) if ic != oc else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.skip(x)
        o = self.act(self.bn1(self.conv1(x)))
        o = self.bn2(self.conv2(o))
        return self.act(self.se(o) + r)


class ASPP3D(nn.Module):
    def __init__(self, ic: int, oc: int, dils: tuple[int, ...] = (1, 6, 12)):
        super().__init__()
        bc = oc // len(dils)
        self.br = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(ic, bc, (1, 3, 3), padding=(0, d, d), dilation=(1, d, d), bias=False),
                    nn.BatchNorm3d(bc),
                    nn.GELU(),
                )
                for d in dils
            ]
        )
        self.gp = nn.Sequential(
            nn.AdaptiveAvgPool3d((None, 1, 1)),
            nn.Conv3d(ic, bc, 1, bias=False),
            nn.BatchNorm3d(bc),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(bc * (len(dils) + 1), oc, 1, bias=False),
            nn.BatchNorm3d(oc),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [b(x) for b in self.br]
        g = self.gp(x).expand(-1, -1, x.shape[2], x.shape[3], x.shape[4])
        parts.append(g)
        return self.fuse(torch.cat(parts, 1))


class SpatialEncoderDecoder(nn.Module):
    """SE U-Net with an ASPP bottleneck, mean temporal pooling and a 2D head."""

    def __init__(
        self,
        in_ch: int = 27,
        enc: tuple[int, ...] = (64, 128, 256, 512),
        bneck: int = 1024,
        se_reduction: int = 8,
    ):
        super().__init__()
        self.enc_channels = tuple(enc)
        self.inp = nn.Sequential(
            nn.Conv3d(in_ch, enc[0], (1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(enc[0]),
            nn.GELU(),
        )
        self.encs = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev = enc[0]
        for c in enc:
            self.encs.append(ResBlock3D(prev, c, se_reduction))
            self.pools.append(nn.MaxPool3d((1, 2, 2)))
            prev = c
        self.bneck = ASPP3D(enc[-1], bneck)
        self.ups = nn.ModuleList()
        self.decs = nn.ModuleList()
        prev = bneck
        for c in reversed(enc):
            self.ups.append(nn.ConvTranspose3d(prev, c, (1, 2, 2), stride=(1, 2, 2)))
            self.decs.append(ResBlock3D(c * 2, c, se_reduction))
            prev = c
        self.head = nn.Sequential(
            nn.Conv2d(enc[0], 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm3d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def encode_decode(self, x: torch.Tensor) -> torch.Tensor:
        """Per-observation decoder features, shaped (B, C, T, H, W)."""
        x = self.inp(x)
        skips = []
        for enc, pool in zip(self.encs, self.pools):
            x = enc(x)
            skips.append(x)
            x = pool(x)
        x = self.bneck(x)
        for up, dec, sk in zip(self.ups, self.decs, reversed(skips)):
            x = up(x)
            d = [sk.shape[i] - x.shape[i] for i in range(2, 5)]
            if any(di != 0 for di in d):
                x = F.pad(x, [0, d[2], 0, d[1], 0, d[0]])
            x = dec(torch.cat([x, sk], 1))
        return x

    def temporal_pool(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.temporal_pool(self.encode_decode(x)))


class GlobalTemporalFusion(nn.Module):
    """Dataset-level learned temporal weights with an additive recency prior."""

    def __init__(self, max_t: int = 6, init_recency_scale: float = 0.0):
        super().__init__()
        if max_t < 2:
            raise ValueError("max_t must be >= 2")
        self.max_t = max_t
        self.logits = nn.Parameter(torch.zeros(max_t))
        self.recency_scale = nn.Parameter(torch.tensor(float(init_recency_scale)))
        self.register_buffer("prior", torch.linspace(-1.0, 1.0, steps=max_t), persistent=False)

    def weights(self, t: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if t > self.max_t:
            raise ValueError(f"T={t} exceeds max_t={self.max_t}")
        logits = self.logits[:t] + self.recency_scale * self.prior[:t]
        return torch.softmax(logits, dim=0).to(device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T, H, W) -> (B, C, H, W)"""
        if x.ndim != 5:
            raise ValueError(f"expected 5D (B,C,T,H,W), got {tuple(x.shape)}")
        t = x.shape[2]
        w = self.weights(t, x.device, x.dtype).view(1, 1, t, 1, 1)
        return (x * w).sum(dim=2)


class PyroSTEF(SpatialEncoderDecoder):
    """Spatial encoder-decoder followed by global learned temporal fusion."""

    def __init__(
        self,
        in_ch: int = 27,
        enc: tuple[int, ...] = (64, 128, 256, 512),
        bneck: int = 1024,
        se_reduction: int = 8,
        max_t: int = 6,
        init_recency_scale: float = 0.0,
    ):
        super().__init__(in_ch=in_ch, enc=enc, bneck=bneck, se_reduction=se_reduction)
        self.temporal_fusion = GlobalTemporalFusion(max_t=max_t, init_recency_scale=init_recency_scale)

    def temporal_pool(self, x: torch.Tensor) -> torch.Tensor:
        return self.temporal_fusion(x)

    def fusion_weights(self, t: Optional[int] = None) -> torch.Tensor:
        fusion = self.temporal_fusion
        t = fusion.max_t if t is None else t
        return fusion.weights(t, fusion.logits.device, fusion.logits.dtype)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def freeze_fusion_uniform(model: PyroSTEF) -> list[float]:
    """Fix the fusion weights at 1/T and exclude them from training (UNIFORM)."""
    if not isinstance(model, PyroSTEF):
        raise TypeError(f"expected PyroSTEF, got {type(model).__name__}")
    with torch.no_grad():
        model.temporal_fusion.logits.zero_()
        model.temporal_fusion.recency_scale.zero_()
    model.temporal_fusion.logits.requires_grad_(False)
    model.temporal_fusion.recency_scale.requires_grad_(False)
    return model.fusion_weights().detach().cpu().tolist()


def backbone_state_dict(model: nn.Module) -> dict:
    """Encoder-decoder and head weights, without the temporal fusion parameters."""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("temporal_fusion.")
    }


def load_backbone_state_dict(model: nn.Module, state: dict) -> list[str]:
    """Load encoder-decoder and head weights; leave fusion parameters untouched."""
    cur = model.state_dict()
    cur.update({k: v for k, v in state.items() if not k.startswith("temporal_fusion.")})
    missing, _ = model.load_state_dict(cur, strict=False)
    return list(missing)


def build_model(fusion: str, ts: int, in_ch: int = 27) -> nn.Module:
    """``fusion``: "learned" (PyroSTEF), "uniform" (frozen 1/T) or "mean" (arithmetic mean)."""
    if fusion == "mean":
        return SpatialEncoderDecoder(in_ch=in_ch)
    if fusion in ("learned", "uniform"):
        model = PyroSTEF(in_ch=in_ch, max_t=ts)
        if fusion == "uniform":
            freeze_fusion_uniform(model)
        return model
    raise ValueError(f"unknown fusion '{fusion}'")
