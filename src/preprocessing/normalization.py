"""Invertible, leakage-free normalization for Sentinel-2 (13 bands) and Sentinel-1 SAR (2 bands)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch

from src.utils.paths import PROCESSED_DIR, get_logger

logger = get_logger("normalization")

S2_REFLECTANCE_SCALE = 10000.0
DEFAULT_S2_CLIP_MAX_DN = 10000.0
DEFAULT_S1_CLIP_MIN_DB = (-25.0, -32.5)
DEFAULT_S1_CLIP_MAX_DB = (0.0, 0.0)


@dataclass
class NormalizationConfig:
    """Stored normalization parameters computed strictly from training data."""

    s2_scale_dn: float
    s2_clip_min_dn: float
    s2_clip_max_dn: float
    s2_mean: list[float]
    s2_std: list[float]
    s1_clip_min_db: list[float]
    s1_clip_max_db: list[float]
    s1_mean: list[float]
    s1_std: list[float]
    num_train_samples: int
    method: str = "reflectance_clip_plus_train_zscore"

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "NormalizationConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def sanitize_s2_array(arr: np.ndarray, clip_min_dn: float = 0.0, clip_max_dn: float = 10000.0) -> np.ndarray:
    """Convert S2 array (13, H, W) to float32 TOA reflectance in [0, clip_max_dn / 10000]."""
    out = arr.astype(np.float32, copy=True)
    out = np.nan_to_num(out, nan=0.0, posinf=clip_max_dn, neginf=clip_min_dn)
    out = np.clip(out, clip_min_dn, clip_max_dn) / S2_REFLECTANCE_SCALE
    return out


def sanitize_s1_array(
    arr: np.ndarray,
    clip_min_db: tuple[float, float] | list[float] = DEFAULT_S1_CLIP_MIN_DB,
    clip_max_db: tuple[float, float] | list[float] = DEFAULT_S1_CLIP_MAX_DB,
) -> np.ndarray:
    """Sanitize S1 SAR dB backscatter array (2, H, W) and clip per polarization."""
    out = arr.astype(np.float32, copy=True)
    for c in range(2):
        cmin = float(clip_min_db[c])
        cmax = float(clip_max_db[c])
        band = out[c]
        band = np.where(np.isfinite(band), band, cmin)
        out[c] = np.clip(band, cmin, cmax)
    return out


def compute_train_normalization_stats(
    train_csv: Path,
    processed_dir: Path = PROCESSED_DIR,
    s2_clip_max_dn: float = DEFAULT_S2_CLIP_MAX_DN,
    s1_clip_min_db: tuple[float, float] = DEFAULT_S1_CLIP_MIN_DB,
    s1_clip_max_db: tuple[float, float] = DEFAULT_S1_CLIP_MAX_DB,
    max_samples: int | None = None,
) -> NormalizationConfig:
    """Compute exact per-channel mean/std strictly from training split samples."""
    df = pd.read_csv(train_csv)
    if max_samples is not None and len(df) > max_samples:
        df = df.iloc[:max_samples]

    s2_sum = np.zeros(13, dtype=np.float64)
    s2_sq = np.zeros(13, dtype=np.float64)
    s2_pixels = 0

    s1_sum = np.zeros(2, dtype=np.float64)
    s1_sq = np.zeros(2, dtype=np.float64)
    s1_pixels = 0

    for row in df.itertuples(index=False):
        with rasterio.open(processed_dir / row.s2_path) as ds_clear:
            clear_refl = sanitize_s2_array(ds_clear.read(), 0.0, s2_clip_max_dn).astype(np.float64)
        with rasterio.open(processed_dir / row.s2_cloudy_path) as ds_cloudy:
            cloudy_refl = sanitize_s2_array(ds_cloudy.read(), 0.0, s2_clip_max_dn).astype(np.float64)
        with rasterio.open(processed_dir / row.s1_path) as ds_s1:
            sar = sanitize_s1_array(ds_s1.read(), s1_clip_min_db, s1_clip_max_db).astype(np.float64)

        for arr in (clear_refl, cloudy_refl):
            flat = arr.reshape(13, -1)
            s2_sum += flat.sum(axis=1)
            s2_sq += np.square(flat).sum(axis=1)
            s2_pixels += flat.shape[1]

        s1_flat = sar.reshape(2, -1)
        s1_sum += s1_flat.sum(axis=1)
        s1_sq += np.square(s1_flat).sum(axis=1)
        s1_pixels += s1_flat.shape[1]

    s2_mean = s2_sum / max(1, s2_pixels)
    s2_var = np.maximum(1e-12, (s2_sq / max(1, s2_pixels)) - np.square(s2_mean))
    s2_std = np.sqrt(s2_var)

    s1_mean = s1_sum / max(1, s1_pixels)
    s1_var = np.maximum(1e-12, (s1_sq / max(1, s1_pixels)) - np.square(s1_mean))
    s1_std = np.sqrt(s1_var)

    cfg = NormalizationConfig(
        s2_scale_dn=S2_REFLECTANCE_SCALE,
        s2_clip_min_dn=0.0,
        s2_clip_max_dn=float(s2_clip_max_dn),
        s2_mean=[float(x) for x in s2_mean],
        s2_std=[float(x) for x in s2_std],
        s1_clip_min_db=[float(x) for x in s1_clip_min_db],
        s1_clip_max_db=[float(x) for x in s1_clip_max_db],
        s1_mean=[float(x) for x in s1_mean],
        s1_std=[float(x) for x in s1_std],
        num_train_samples=int(len(df)),
    )
    logger.info("Computed train normalization stats on %d triplets.", len(df))
    return cfg


class MultimodalNormalizer:
    """Applies forward and inverse normalization on NumPy arrays and PyTorch tensors."""

    def __init__(self, config: NormalizationConfig) -> None:
        self.cfg = config
        self.s2_mean_np = np.asarray(config.s2_mean, dtype=np.float32)[:, None, None]
        self.s2_std_np = np.asarray(config.s2_std, dtype=np.float32)[:, None, None]
        self.s1_mean_np = np.asarray(config.s1_mean, dtype=np.float32)[:, None, None]
        self.s1_std_np = np.asarray(config.s1_std, dtype=np.float32)[:, None, None]

    def normalize_s2(self, arr_dn: np.ndarray) -> np.ndarray:
        refl = sanitize_s2_array(arr_dn, self.cfg.s2_clip_min_dn, self.cfg.s2_clip_max_dn)
        return (refl - self.s2_mean_np) / self.s2_std_np

    def normalize_s1(self, arr_db: np.ndarray) -> np.ndarray:
        sar = sanitize_s1_array(arr_db, self.cfg.s1_clip_min_db, self.cfg.s1_clip_max_db)
        return (sar - self.s1_mean_np) / self.s1_std_np

    def inverse_s2_to_reflectance(self, norm_arr: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Invert standardized S2 tensor/array back to physical TOA reflectance [0, max_refl]."""
        max_refl = self.cfg.s2_clip_max_dn / self.cfg.s2_scale_dn
        if isinstance(norm_arr, torch.Tensor):
            mean_t = torch.as_tensor(self.s2_mean_np, device=norm_arr.device, dtype=norm_arr.dtype)
            std_t = torch.as_tensor(self.s2_std_np, device=norm_arr.device, dtype=norm_arr.dtype)
            if norm_arr.ndim == 4:
                mean_t = mean_t.unsqueeze(0)
                std_t = std_t.unsqueeze(0)
            refl = norm_arr * std_t + mean_t
            return torch.clamp(refl, 0.0, max_refl)
        refl = norm_arr * self.s2_std_np + self.s2_mean_np
        return np.clip(refl, 0.0, max_refl)

    def reflectance_to_uint16(self, refl_arr: np.ndarray) -> np.ndarray:
        """Convert physical TOA reflectance back to uint16 DN [0, clip_max_dn]."""
        dn = np.round(refl_arr * self.cfg.s2_scale_dn)
        return np.clip(dn, self.cfg.s2_clip_min_dn, self.cfg.s2_clip_max_dn).astype(np.uint16)
