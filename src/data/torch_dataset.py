"""PyTorch Dataset for SEN12MS-CR multimodal (cloudy S2 + SAR -> clear S2) triplets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import tifffile
import torch
from torch.utils.data import Dataset

from src.preprocessing.cloud_mask import generate_s2_cloud_mask
from src.preprocessing.normalization import MultimodalNormalizer
from src.utils.paths import PROCESSED_DIR


def read_geotiff_chw(path: Path, expected_channels: int) -> np.ndarray:
    """Fast pixel-array reader using tifffile with rasterio fallback.

    Preserves exact (C, H, W) channel ordering verified against rasterio.
    """
    arr = tifffile.imread(path)
    if arr.ndim == 3:
        if arr.shape[0] == expected_channels:
            return arr
        if arr.shape[2] == expected_channels:
            return np.transpose(arr, (2, 0, 1))
    with rasterio.open(path) as ds:
        return ds.read()


class SEN12MSCRDataset(Dataset):
    """Loads aligned (cloudy Sentinel-2, Sentinel-1 SAR, clear Sentinel-2) triplets."""

    def __init__(
        self,
        manifest_csv: Path,
        normalizer: MultimodalNormalizer,
        processed_dir: Path = PROCESSED_DIR,
        augment: bool = False,
        return_cloud_mask: bool = False,
        load_sar: bool = True,
        seed: int = 42,
    ) -> None:
        self.df = pd.read_csv(manifest_csv).reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"Empty dataset split manifest: {manifest_csv}")
        self.normalizer = normalizer
        self.processed_dir = Path(processed_dir)
        self.augment = augment
        self.return_cloud_mask = return_cloud_mask
        self.load_sar = load_sar
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        cloudy_dn = read_geotiff_chw(self.processed_dir / row["s2_cloudy_path"], 13)
        clear_dn = read_geotiff_chw(self.processed_dir / row["s2_path"], 13)

        cloudy_norm = self.normalizer.normalize_s2(cloudy_dn)
        clear_norm = self.normalizer.normalize_s2(clear_dn)

        if self.load_sar:
            sar_db = read_geotiff_chw(self.processed_dir / row["s1_path"], 2)
            sar_norm = self.normalizer.normalize_s1(sar_db)
        else:
            sar_norm = None

        cloud_mask = None
        if self.return_cloud_mask:
            cloud_mask = generate_s2_cloud_mask(cloudy_dn, is_reflectance=False)

        if self.augment:
            k = int(self.rng.integers(0, 4))
            if k:
                cloudy_norm = np.rot90(cloudy_norm, k, axes=(1, 2)).copy()
                clear_norm = np.rot90(clear_norm, k, axes=(1, 2)).copy()
                if sar_norm is not None:
                    sar_norm = np.rot90(sar_norm, k, axes=(1, 2)).copy()
                if cloud_mask is not None:
                    cloud_mask = np.rot90(cloud_mask, k, axes=(0, 1)).copy()
            if self.rng.random() < 0.5:
                cloudy_norm = np.flip(cloudy_norm, axis=2).copy()
                clear_norm = np.flip(clear_norm, axis=2).copy()
                if sar_norm is not None:
                    sar_norm = np.flip(sar_norm, axis=2).copy()
                if cloud_mask is not None:
                    cloud_mask = np.flip(cloud_mask, axis=1).copy()

        item = {
            "cloudy_s2": torch.from_numpy(cloudy_norm),
            "clear_s2": torch.from_numpy(clear_norm),
            "roi_id": int(row["roi_id"]),
            "patch_id": int(row["patch_id"]),
            "s2_path": str(row["s2_path"]),
        }
        if sar_norm is not None:
            item["sar"] = torch.from_numpy(sar_norm)
        if cloud_mask is not None:
            item["cloud_mask"] = torch.from_numpy(cloud_mask)
        return item
