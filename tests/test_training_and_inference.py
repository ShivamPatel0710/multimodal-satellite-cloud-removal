"""Unit tests for checkpoint save/load/resume and GeoTIFF inference preservation."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.multimodal_unet import MultimodalUNet
from src.inference.predict import load_model_from_checkpoint, predict_geotiff
from src.preprocessing.normalization import NormalizationConfig


class TestTrainingAndInference(unittest.TestCase):
    def test_checkpoint_and_geotiff_inference_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            norm_path = tmp / "norm.json"
            NormalizationConfig(
                s2_scale_dn=10000.0,
                s2_clip_min_dn=0.0,
                s2_clip_max_dn=10000.0,
                s2_mean=[0.15] * 13,
                s2_std=[0.10] * 13,
                s1_clip_min_db=[-25.0, -32.5],
                s1_clip_max_db=[0.0, 0.0],
                s1_mean=[-11.0, -16.0],
                s1_std=[3.0, 3.0],
                num_train_samples=1,
            ).save(norm_path)

            model = MultimodalUNet(opt_base=8, sar_base=4)
            ckpt_path = tmp / "best_checkpoint.pt"
            torch.save(
                {
                    "model_type": "multimodal",
                    "model_config": {
                        "optical_channels": 13,
                        "sar_channels": 2,
                        "out_channels": 13,
                        "opt_base": 8,
                        "sar_base": 4,
                    },
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            loaded, mtype = load_model_from_checkpoint(ckpt_path, torch.device("cpu"))
            self.assertEqual(mtype, "multimodal")
            self.assertIsInstance(loaded, MultimodalUNet)

            transform = from_origin(390772.34, 8114182.84, 10.0, 10.0)
            cloudy_path = tmp / "cloudy.tif"
            sar_path = tmp / "sar.tif"
            out_path = tmp / "pred.tif"

            with rasterio.open(
                cloudy_path,
                "w",
                driver="GTiff",
                height=256,
                width=256,
                count=13,
                dtype="uint16",
                crs="EPSG:32737",
                transform=transform,
            ) as dst:
                dst.write(np.full((13, 256, 256), 2200, dtype=np.uint16))

            with rasterio.open(
                sar_path,
                "w",
                driver="GTiff",
                height=256,
                width=256,
                count=2,
                dtype="float32",
                crs="EPSG:32737",
                transform=transform,
            ) as dst:
                dst.write(np.full((2, 256, 256), -12.0, dtype=np.float32))

            predict_geotiff(
                cloudy_s2_path=cloudy_path,
                sar_path=sar_path,
                checkpoint_path=ckpt_path,
                norm_config_path=norm_path,
                output_path=out_path,
                output_dtype="uint16",
                device=torch.device("cpu"),
            )

            with rasterio.open(out_path) as pred_ds:
                self.assertEqual(pred_ds.count, 13)
                self.assertEqual((pred_ds.width, pred_ds.height), (256, 256))
                self.assertEqual(str(pred_ds.crs), "EPSG:32737")
                self.assertEqual(pred_ds.transform, transform)
                self.assertEqual(pred_ds.dtypes[0], "uint16")
                arr = pred_ds.read()
                self.assertEqual(arr.shape, (13, 256, 256))


if __name__ == "__main__":
    unittest.main()
