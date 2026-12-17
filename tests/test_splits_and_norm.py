"""Unit tests for ROI-level splitting and invertible normalization."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.splits import assign_roi_splits
from src.preprocessing.normalization import MultimodalNormalizer, NormalizationConfig


class TestSplitsAndNorm(unittest.TestCase):
    def test_roi_splits_disjoint_and_balanced(self) -> None:
        roi_counts = {r: 100 + (r % 5) * 20 for r in range(1, 31)}
        assignment = assign_roi_splits(roi_counts, seed=42)
        self.assertEqual(set(assignment.keys()), set(roi_counts.keys()))
        splits = {"train": [], "val": [], "test": []}
        for r, s in assignment.items():
            splits[s].append(r)
        self.assertTrue(set(splits["train"]).isdisjoint(splits["val"]))
        self.assertTrue(set(splits["train"]).isdisjoint(splits["test"]))
        self.assertTrue(set(splits["val"]).isdisjoint(splits["test"]))
        total = sum(roi_counts.values())
        train_frac = sum(roi_counts[r] for r in splits["train"]) / total
        self.assertGreater(train_frac, 0.60)
        self.assertLess(train_frac, 0.80)

    def test_normalization_roundtrip_and_nan_safety(self) -> None:
        cfg = NormalizationConfig(
            s2_scale_dn=10000.0,
            s2_clip_min_dn=0.0,
            s2_clip_max_dn=10000.0,
            s2_mean=[0.12] * 13,
            s2_std=[0.08] * 13,
            s1_clip_min_db=[-25.0, -32.5],
            s1_clip_max_db=[0.0, 0.0],
            s1_mean=[-11.0, -17.0],
            s1_std=[3.0, 3.5],
            num_train_samples=10,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "norm.json"
            cfg.save(p)
            loaded = NormalizationConfig.load(p)

        norm = MultimodalNormalizer(loaded)
        rng = np.random.default_rng(7)
        s2_dn = rng.integers(0, 10001, size=(13, 64, 64), dtype=np.uint16)
        s2_norm = norm.normalize_s2(s2_dn)
        self.assertEqual(s2_norm.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(s2_norm)))

        refl_rec = norm.inverse_s2_to_reflectance(s2_norm)
        dn_rec = norm.reflectance_to_uint16(refl_rec)
        np.testing.assert_array_equal(dn_rec, s2_dn)

        # Verify PyTorch batch roundtrip
        t_norm = torch.from_numpy(s2_norm).unsqueeze(0)
        t_refl = norm.inverse_s2_to_reflectance(t_norm)
        self.assertEqual(tuple(t_refl.shape), (1, 13, 64, 64))
        self.assertLess(float(torch.max(torch.abs(t_refl[0] - torch.from_numpy(s2_dn / 10000.0)))), 1e-5)

        # Verify SAR NaN/Inf clamping
        s1_bad = np.array(
            [
                [[np.nan, np.inf], [-50.0, 5.0]],
                [[-np.inf, -16.0], [-40.0, 2.0]],
            ],
            dtype=np.float32,
        )
        s1_norm = norm.normalize_s1(s1_bad)
        self.assertTrue(np.all(np.isfinite(s1_norm)))


if __name__ == "__main__":
    unittest.main()
