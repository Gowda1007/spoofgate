"""SpoofGate Unified Multi-Task Biometric Model.

Combines Central Difference Convolutions (CDC), Squeeze-and-Excitation (SE),
and Multi-Task Heads into a SINGLE forward pass:
  1. Liveness (PAD) classification logits: [spoof, live]
  2. Biometric identity feature embedding: 128-d L2-normalized vector
  3. Presentation quality score: scalar in [0.0, 1.0]

Ultra-fast execution on CPU (~2ms per frame).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv2dCDC(nn.Module):
    """Central Difference Convolution with learnable gradient contrast."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, dilation: int = 1,
                 groups: int = 1, bias: bool = False, theta: float = 0.65):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                              stride=stride, padding=padding, dilation=dilation,
                              groups=groups, bias=bias)
        self.theta = theta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_normal = self.conv(x)
        if math.isclose(self.theta, 0.0):
            return out_normal
        kernel_diff = self.conv.weight.sum(dim=(2, 3), keepdim=True)
        out_diff = F.conv2d(x, kernel_diff, stride=self.conv.stride,
                            padding=0, groups=self.conv.groups)
        if out_diff.shape[-2:] != out_normal.shape[-2:]:
            out_diff = F.interpolate(out_diff, size=out_normal.shape[-2:], mode="nearest")
        return out_normal - self.theta * out_diff


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        reduced = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, kernel_size=1, bias=False),
            nn.Hardswish(inplace=True),
            nn.Conv2d(reduced, channels, kernel_size=1, bias=False),
            nn.Hardsigmoid(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class CDCBottleneck(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 expand_ratio: int = 2, use_cdc: bool = True):
        super().__init__()
        self.stride = stride
        self.use_residual = (self.stride == 1 and in_channels == out_channels)
        hidden_dim = in_channels * expand_ratio

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.Hardswish(inplace=True),
            ])

        if use_cdc:
            layers.append(Conv2dCDC(hidden_dim, hidden_dim, kernel_size=3, stride=stride,
                                    padding=1, groups=hidden_dim, bias=False, theta=0.65))
        else:
            layers.append(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride,
                                    padding=1, groups=hidden_dim, bias=False))

        layers.extend([
            nn.BatchNorm2d(hidden_dim),
            nn.Hardswish(inplace=True),
            SqueezeExcitation(hidden_dim),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.block(x)
        return self.block(x)


class SpoofGateUnified(nn.Module):
    """Single Unified Multi-Task Biometric Model for Liveness + Identity + Quality."""

    def __init__(self, emb_dim: int = 128):
        super().__init__()
        self.emb_dim = emb_dim

        # Backbone CDC Stem: (B, 3, 112, 112) -> (B, 32, 56, 56)
        self.stem = nn.Sequential(
            Conv2dCDC(3, 32, kernel_size=3, stride=2, padding=1, bias=False, theta=0.65),
            nn.BatchNorm2d(32),
            nn.Hardswish(inplace=True),
        )

        # Stage 1: Fine texture & skin pores (56x56 -> 28x28)
        self.stage1 = nn.Sequential(
            CDCBottleneck(32, 32, stride=1, expand_ratio=2, use_cdc=True),
            CDCBottleneck(32, 48, stride=2, expand_ratio=2, use_cdc=True),
        )

        # Stage 2: Geometric features & facial landmarks (28x28 -> 14x14)
        self.stage2 = nn.Sequential(
            CDCBottleneck(48, 64, stride=2, expand_ratio=3, use_cdc=True),
            CDCBottleneck(64, 64, stride=1, expand_ratio=2, use_cdc=True),
            CDCBottleneck(64, 96, stride=1, expand_ratio=2, use_cdc=True),
        )

        # Stage 3: High-level semantic embedding (14x14 -> 7x7)
        self.stage3 = nn.Sequential(
            CDCBottleneck(96, 128, stride=2, expand_ratio=3, use_cdc=True),
            CDCBottleneck(128, 160, stride=1, expand_ratio=2, use_cdc=False),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        # Multi-Task Head 1: Liveness / PAD
        self.head_liveness = nn.Sequential(
            nn.Linear(160, 64),
            nn.Hardswish(inplace=True),
            nn.Linear(64, 2)
        )

        # Multi-Task Head 2: 128-d L2-Normalized Identity Embedding
        self.head_identity = nn.Sequential(
            nn.Linear(160, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim)
        )

        # Multi-Task Head 3: Face Quality Score (0.0 to 1.0)
        self.head_quality = nn.Sequential(
            nn.Linear(160, 32),
            nn.Hardswish(inplace=True),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor):
        feat = self.stem(x)
        feat = self.stage1(feat)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        pooled = self.pool(feat).flatten(1)

        liveness = self.head_liveness(pooled)
        emb = self.head_identity(pooled)
        emb_norm = emb / (torch.norm(emb, p=2, dim=1, keepdim=True) + 1e-9)
        quality = self.head_quality(pooled)

        return liveness, emb_norm, quality
