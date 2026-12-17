"""Unit tests for generated Sentinel-2 cloud mask."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.cloud_mask import generate_s2_cloud_mask


class TestCloudMask(unittest.TestCase):
    def test_clear_vs_cloudy_synthetic(self) -> None:
        arr = np.full((13, 64, 64), 800, dtype=np.uint16)
        arr[10] = 10  # low cirrus B10
        arr[11] = 1500
        # Inject cloud patch in top-left 20x20
        arr[0, :20, :20] = 3500
        arr[1, :20, :20] = 4500
        arr[2, :20, :20] = 4500
        arr[3, :20, :20] = 4500
        arr[11, :20, :20] = 3500

        mask = generate_s2_cloud_mask(arr, is_reflectance=False)
        self.assertEqual(mask.shape, (64, 64))
        self.assertEqual(mask.dtype, bool)
        self.assertTrue(mask[:18, :18].all())
        self.assertFalse(mask[30:, 30:].any())


if __name__ == "__main__":
    unittest.main()
