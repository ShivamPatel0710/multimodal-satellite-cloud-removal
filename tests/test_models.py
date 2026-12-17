"""Unit tests for Baseline U-Net and Multimodal Dual-Branch U-Net (CPU + CUDA)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.multimodal_unet import MultimodalUNet
from models.unet_baseline import UNetBaseline


class TestModels(unittest.TestCase):
    def test_cpu_forward_shapes(self) -> None:
        s2 = torch.randn(2, 13, 256, 256)
        sar = torch.randn(2, 2, 256, 256)

        baseline = UNetBaseline()
        out_b = baseline(s2)
        self.assertEqual(tuple(out_b.shape), (2, 13, 256, 256))
        self.assertTrue(torch.all(torch.isfinite(out_b)))

        multimodal = MultimodalUNet()
        out_m = multimodal(s2, sar)
        self.assertEqual(tuple(out_m.shape), (2, 13, 256, 256))
        self.assertTrue(torch.all(torch.isfinite(out_m)))

    def test_cuda_forward_and_vram_budget(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        device = torch.device("cuda")
        s2 = torch.randn(4, 13, 256, 256, device=device)
        sar = torch.randn(4, 2, 256, 256, device=device)

        for name, model, args in [
            ("UNetBaseline", UNetBaseline().to(device), (s2,)),
            ("MultimodalUNet", MultimodalUNet().to(device), (s2, sar)),
        ]:
            torch.cuda.reset_peak_memory_stats(device)
            out = model(*args)
            loss = out.abs().mean()
            loss.backward()
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            self.assertEqual(tuple(out.shape), (4, 13, 256, 256), msg=name)
            self.assertTrue(torch.all(torch.isfinite(out)), msg=f"{name} produced non-finite output")
            self.assertLess(peak_mb, 3500.0, msg=f"{name} exceeded 3.5 GB VRAM: {peak_mb:.1f} MB")


if __name__ == "__main__":
    unittest.main()
