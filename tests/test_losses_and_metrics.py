"""Unit tests for composite reconstruction loss and evaluation metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import (
    compute_sam_degrees,
    evaluate_patch_metrics,
)
from src.preprocessing.normalization import MultimodalNormalizer, NormalizationConfig
from src.training.losses import CompositeReconstructionLoss


class TestLossesAndMetrics(unittest.TestCase):
    def test_composite_loss_backward_safe(self) -> None:
        norm = MultimodalNormalizer(
            NormalizationConfig(
                s2_scale_dn=10000.0,
                s2_clip_min_dn=0.0,
                s2_clip_max_dn=10000.0,
                s2_mean=[0.2] * 13,
                s2_std=[0.1] * 13,
                s1_clip_min_db=[-25.0, -32.5],
                s1_clip_max_db=[0.0, 0.0],
                s1_mean=[-11.0, -16.0],
                s1_std=[3.0, 3.0],
                num_train_samples=5,
            )
        )
        criterion = CompositeReconstructionLoss(normalizer=norm)
        pred = torch.randn(2, 13, 32, 32, requires_grad=True)
        target = torch.randn(2, 13, 32, 32)
        loss, parts = criterion(pred, target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.all(torch.isfinite(pred.grad)))
        self.assertIn("loss_sam_rad", parts)

    def test_sam_zero_vector_safety_and_perfect_prediction(self) -> None:
        target = np.full((13, 32, 32), 0.25, dtype=np.float32)
        # Include zero-norm column
        target[:, 0, 0] = 0.0
        pred = target.copy()
        sam = compute_sam_degrees(pred, target)
        self.assertLess(sam, 1e-5)

        mask = np.zeros((32, 32), dtype=bool)
        mask[:10, :10] = True
        m = evaluate_patch_metrics(pred, target, cloud_mask=mask, data_range=1.0)
        self.assertGreaterEqual(m["psnr"], 99.0)
        self.assertAlmostEqual(m["ssim"], 1.0, places=5)
        self.assertEqual(len(m["per_band"]), 13)
        self.assertIn("cloud_region", m)
        self.assertIn("clear_region", m)


if __name__ == "__main__":
    unittest.main()
