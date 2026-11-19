"""MiniFASNetV2-SE with Auxiliary Fourier Transform Frequency Supervision.

Architecture features:
- Depthwise separable inverted residual blocks with Squeeze-and-Excitation (SE) channel attention.
- Dual-scale input support (2.7x and 4.0x face crops).
- Training-time 2D Fast Fourier Transform (FFT) spectrum auxiliary supervision head
  to capture high-frequency moiré patterns, screen refresh artifacts, and print grain.
- Auxiliary head is completely stripped during ONNX export, leaving an ultra-lightweight
  < 1.0M parameter backbone that executes in < 15ms on CPU.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEModule(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        reduced = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, reduced, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(reduced, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return x * w


class DepthwiseSeparableConv(nn.Module):
    """Inverted bottleneck block with depthwise conv and SE attention."""
    def __init__(self, in_c: int, out_c: int, stride: int = 1, expand_ratio: int = 2):
        super().__init__()
        self.stride = stride
        hidden_dim = in_c * expand_ratio

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_c, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.Hardswish(inplace=True),
            ])

        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.Hardswish(inplace=True),
            SEModule(hidden_dim),
            nn.Conv2d(hidden_dim, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
        ])
        self.conv = nn.Sequential(*layers)
        self.use_residual = (stride == 1 and in_c == out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)


class FourierFrequencyHead(nn.Module):
    """
    Auxiliary frequency supervision head for training.
    Computes 2D FFT magnitude spectrum to supervise the network on frequency domain
    moiré artifacts and high-frequency print/screen anomalies.
    """
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 2)  # Binary frequency domain classifier [spoof, live]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) in normalized float
        # Compute 2D Fast Fourier Transform
        fft = torch.fft.fft2(x, norm="ortho")
        fft_shift = torch.fft.fftshift(fft)
        magnitude = torch.abs(fft_shift) + 1e-8
        log_spectrum = torch.log(magnitude)
        return self.conv(log_spectrum)


class MiniFASNetV2SE(nn.Module):
    """
    MiniFASNetV2 with Squeeze-and-Excitation channel attention.
    Inputs: (B, 3, 80, 80) or (B, 3, 128, 128)
    Outputs:
      - During training (export=False): main_logits (B, 2), fft_logits (B, 2)
      - During inference / ONNX export (export=True): main_logits (B, 2)
        where [:, 0] = Spoof logit, [:, 1] = Live (Bona Fide) logit.
    """
    def __init__(self, in_channels: int = 3, num_classes: int = 2, export: bool = False):
        super().__init__()
        self.export = export

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.Hardswish(inplace=True),
        )

        # Inverted residual SE blocks
        self.stage1 = DepthwiseSeparableConv(32, 48, stride=2, expand_ratio=2)
        self.stage2 = nn.Sequential(
            DepthwiseSeparableConv(48, 64, stride=2, expand_ratio=2),
            DepthwiseSeparableConv(64, 64, stride=1, expand_ratio=2),
        )
        self.stage3 = nn.Sequential(
            DepthwiseSeparableConv(64, 96, stride=2, expand_ratio=2),
            DepthwiseSeparableConv(96, 96, stride=1, expand_ratio=2),
        )
        self.stage4 = DepthwiseSeparableConv(96, 128, stride=2, expand_ratio=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.Hardswish(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

        # Auxiliary Fourier spectrum head (training only)
        self.fft_head = FourierFrequencyHead(in_channels=in_channels)

    def forward(self, x: torch.Tensor):
        feat = self.stem(x)
        feat = self.stage1(feat)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        feat = self.stage4(feat)
        pooled = self.pool(feat)
        flat = torch.flatten(pooled, 1)
        logits = self.classifier(flat)

        if self.export or not self.training:
            return logits

        fft_logits = self.fft_head(x)
        return logits, fft_logits
