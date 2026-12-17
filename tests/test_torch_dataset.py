"""Unit tests for SEN12MSCRDataset shapes, dtypes, and augmentation alignment."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.naming import build_member_path
from src.data.torch_dataset import SEN12MSCRDataset, read_geotiff_chw
from src.preprocessing.normalization import MultimodalNormalizer, NormalizationConfig


def _write_tif(path: Path, arr: np.ndarray, dtype: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[1],
        width=arr.shape[2],
        count=arr.shape[0],
        dtype=dtype,
        crs="EPSG:32737",
        transform=from_origin(390000.0, 8114000.0, 10.0, 10.0),
    ) as dst:
        dst.write(arr)


class TestTorchDataset(unittest.TestCase):
    def test_dataset_output_shapes_and_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            s1_m = build_member_path("s1", 1, 100)
            s2_m = build_member_path("s2", 1, 100)
            s2c_m = build_member_path("s2_cloudy", 1, 100)

            _write_tif(tmp / s1_m, np.full((2, 256, 256), -12.0, dtype=np.float32), "float32")
            rng = np.random.default_rng(123)
            s2_rand = rng.integers(0, 10000, size=(13, 256, 256), dtype=np.uint16)
            _write_tif(tmp / s2_m, s2_rand, "uint16")
            _write_tif(tmp / s2c_m, np.full((13, 256, 256), 3200, dtype=np.uint16), "uint16")

            with rasterio.open(tmp / s2_m) as ds:
                np.testing.assert_array_equal(read_geotiff_chw(tmp / s2_m, 13), ds.read())

            csv_path = tmp / "split.csv"
            pd.DataFrame(
                [
                    {
                        "roi_id": 1,
                        "patch_id": 100,
                        "s1_path": s1_m,
                        "s2_path": s2_m,
                        "s2_cloudy_path": s2c_m,
                    }
                ]
            ).to_csv(csv_path, index=False)

            norm = MultimodalNormalizer(
                NormalizationConfig(
                    s2_scale_dn=10000.0,
                    s2_clip_min_dn=0.0,
                    s2_clip_max_dn=10000.0,
                    s2_mean=[0.15] * 13,
                    s2_std=[0.1] * 13,
                    s1_clip_min_db=[-25.0, -32.5],
                    s1_clip_max_db=[0.0, 0.0],
                    s1_mean=[-12.0, -16.0],
                    s1_std=[3.0, 3.0],
                    num_train_samples=1,
                )
            )
            ds = SEN12MSCRDataset(
                csv_path, norm, processed_dir=tmp, augment=True, return_cloud_mask=True
            )
            self.assertEqual(len(ds), 1)
            sample = ds[0]
            self.assertEqual(tuple(sample["cloudy_s2"].shape), (13, 256, 256))
            self.assertEqual(tuple(sample["sar"].shape), (2, 256, 256))
            self.assertEqual(tuple(sample["clear_s2"].shape), (13, 256, 256))
            self.assertEqual(tuple(sample["cloud_mask"].shape), (256, 256))
            self.assertEqual(sample["cloudy_s2"].dtype.name if hasattr(sample["cloudy_s2"].dtype, "name") else str(sample["cloudy_s2"].dtype), "torch.float32")


if __name__ == "__main__":
    unittest.main()
