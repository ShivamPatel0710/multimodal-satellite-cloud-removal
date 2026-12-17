"""Shared building blocks for Baseline U-Net and Multimodal Dual-Branch U-Net."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two 3x3 Conv-BatchNorm-GELU layers with optional residual shortcut."""

    def __init__(self, in_ch: int, out_ch: int, residual: bool = True) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.act = nn.GELU()
        self.residual = residual
        if residual:
            self.skip = (
                nn.Identity()
                if in_ch == out_ch
                else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            )
        else:
            self.skip = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if self.skip is not None:
            out = out + self.skip(x)
        return self.act(out)


class DownBlock(nn.Module):
    """Spatial 2x downsampling via MaxPool followed by DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int, residual: bool = True) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch, residual=residual)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    """Bilinear upsampling + skip concatenation + DoubleConv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, residual: bool = True) -> None:
        super().__init__()
        self.conv = DoubleConv(in_ch + skip_ch, out_ch, residual=residual)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation channel attention for multimodal feature reweighting."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class MultimodalFusionBlock(nn.Module):
    """Fuses optical and SAR feature maps via concatenation, conv projection, and channel attention."""

    def __init__(self, opt_ch: int, sar_ch: int, out_ch: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(opt_ch + sar_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        self.ca = ChannelAttention(out_ch)
        self.refine = DoubleConv(out_ch, out_ch, residual=True)

    def forward(self, opt_feat: torch.Tensor, sar_feat: torch.Tensor) -> torch.Tensor:
        fused = self.proj(torch.cat([opt_feat, sar_feat], dim=1))
        fused = self.ca(fused)
        return self.refine(fused)
