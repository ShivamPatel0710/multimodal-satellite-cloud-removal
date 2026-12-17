"""Baseline single-branch U-Net for 13-band Sentinel-2 cloud removal."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import DoubleConv, DownBlock, UpBlock


class UNetBaseline(nn.Module):
    """Conventional U-Net baseline mapping 13-band cloudy S2 -> 13-band clear S2."""

    def __init__(self, in_channels: int = 13, out_channels: int = 13, base_channels: int = 32) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 12,
        )

        self.inc = DoubleConv(in_channels, c1, residual=False)
        self.down1 = DownBlock(c1, c2, residual=False)
        self.down2 = DownBlock(c2, c3, residual=False)
        self.down3 = DownBlock(c3, c4, residual=False)
        self.down4 = DownBlock(c4, c5, residual=False)

        self.up1 = UpBlock(c5, c4, c4, residual=False)
        self.up2 = UpBlock(c4, c3, c3, residual=False)
        self.up3 = UpBlock(c3, c2, c2, residual=False)
        self.up4 = UpBlock(c2, c1, c1, residual=False)

        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, cloudy_s2: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(cloudy_s2)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        d4 = self.up1(x5, x4)
        d3 = self.up2(d4, x3)
        d2 = self.up3(d3, x2)
        d1 = self.up4(d2, x1)
        return self.out_conv(d1)
