"""Multimodal Dual-Branch U-Net fusing Cloudy Sentinel-2 (13 ch) and Sentinel-1 SAR (2 ch)."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import DoubleConv, DownBlock, MultimodalFusionBlock, UpBlock


class MultimodalUNet(nn.Module):
    """Dual-branch encoder with multi-scale SE-fusion and U-Net decoder.

    Branch A encodes 13-band cloudy Sentinel-2 optical features.
    Branch B encodes 2-band Sentinel-1 SAR (VV, VH) structural features.
    Multi-scale fusion blocks combine both modalities at all 5 resolution levels
    (256, 128, 64, 32, 16) before decoding to the 13-band reconstructed S2 image.
    """

    def __init__(
        self,
        optical_channels: int = 13,
        sar_channels: int = 2,
        out_channels: int = 13,
        opt_base: int = 32,
        sar_base: int = 16,
    ) -> None:
        super().__init__()
        oc = [opt_base, opt_base * 2, opt_base * 4, opt_base * 8, opt_base * 12]
        sc = [sar_base, sar_base * 2, sar_base * 4, sar_base * 8, sar_base * 12]

        # Optical encoder
        self.opt_inc = DoubleConv(optical_channels, oc[0], residual=True)
        self.opt_down1 = DownBlock(oc[0], oc[1], residual=True)
        self.opt_down2 = DownBlock(oc[1], oc[2], residual=True)
        self.opt_down3 = DownBlock(oc[2], oc[3], residual=True)
        self.opt_down4 = DownBlock(oc[3], oc[4], residual=True)

        # SAR encoder
        self.sar_inc = DoubleConv(sar_channels, sc[0], residual=True)
        self.sar_down1 = DownBlock(sc[0], sc[1], residual=True)
        self.sar_down2 = DownBlock(sc[1], sc[2], residual=True)
        self.sar_down3 = DownBlock(sc[2], sc[3], residual=True)
        self.sar_down4 = DownBlock(sc[3], sc[4], residual=True)

        # Multi-scale optical + SAR fusion blocks
        self.fuse1 = MultimodalFusionBlock(oc[0], sc[0], oc[0])
        self.fuse2 = MultimodalFusionBlock(oc[1], sc[1], oc[1])
        self.fuse3 = MultimodalFusionBlock(oc[2], sc[2], oc[2])
        self.fuse4 = MultimodalFusionBlock(oc[3], sc[3], oc[3])
        self.fuse5 = MultimodalFusionBlock(oc[4], sc[4], oc[4])

        # Decoder with fused skip connections
        self.up1 = UpBlock(oc[4], oc[3], oc[3], residual=True)
        self.up2 = UpBlock(oc[3], oc[2], oc[2], residual=True)
        self.up3 = UpBlock(oc[2], oc[1], oc[1], residual=True)
        self.up4 = UpBlock(oc[1], oc[0], oc[0], residual=True)

        self.out_conv = nn.Conv2d(oc[0], out_channels, kernel_size=1)

    def forward(self, cloudy_s2: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        # Optical branch
        o1 = self.opt_inc(cloudy_s2)
        o2 = self.opt_down1(o1)
        o3 = self.opt_down2(o2)
        o4 = self.opt_down3(o3)
        o5 = self.opt_down4(o4)

        # SAR branch
        s1 = self.sar_inc(sar)
        s2 = self.sar_down1(s1)
        s3 = self.sar_down2(s2)
        s4 = self.sar_down3(s3)
        s5 = self.sar_down4(s4)

        # Multi-scale fusion
        f1 = self.fuse1(o1, s1)
        f2 = self.fuse2(o2, s2)
        f3 = self.fuse3(o3, s3)
        f4 = self.fuse4(o4, s4)
        f5 = self.fuse5(o5, s5)

        # Decode
        d4 = self.up1(f5, f4)
        d3 = self.up2(d4, f3)
        d2 = self.up3(d3, f2)
        d1 = self.up4(d2, f1)
        return self.out_conv(d1)
