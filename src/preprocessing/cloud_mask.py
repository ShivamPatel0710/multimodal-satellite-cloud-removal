"""Physically grounded Sentinel-2 TOA heuristic cloud mask generator.

NOTE: SEN12MS-CR archives do not distribute ground-truth cloud masks. Any masks
produced by this module are algorithmically generated approximations strictly for
stratified evaluation (cloud vs. clear region metrics) and exploratory analysis.
"""

from __future__ import annotations

import cv2
import numpy as np


def generate_s2_cloud_mask(
    s2_arr: np.ndarray,
    is_reflectance: bool = False,
    morph_kernel_size: int = 5,
) -> np.ndarray:
    """Generate a binary boolean cloud mask (H, W) from a 13-band Sentinel-2 array.

    Uses visible brightness, aerosol (B1), cirrus (B10), and NDSI/SWIR1 snow
    separation criteria on TOA reflectance.
    """
    if s2_arr.ndim != 3 or s2_arr.shape[0] != 13:
        raise ValueError(f"Expected (13, H, W) S2 array, got {s2_arr.shape}")

    refl = s2_arr.astype(np.float32) if is_reflectance else (s2_arr.astype(np.float32) / 10000.0)
    b1 = refl[0]
    b2 = refl[1]
    b3 = refl[2]
    b4 = refl[3]
    b10 = refl[10]
    b11 = refl[11]

    ndsi = (b3 - b11) / (b3 + b11 + 1e-6)
    not_snow = (b11 > 0.10) & (ndsi < 0.45)

    thick_visible = (b2 > 0.22) & (b3 > 0.22) & (b4 > 0.22) & not_snow
    aerosol_bright = (b1 > 0.25) & not_snow
    extreme_bright = (b2 > 0.40) & (b4 > 0.35)
    cirrus_cloud = b10 > 0.015

    mask = (thick_visible | aerosol_bright | extreme_bright | cirrus_cloud).astype(np.uint8)

    if morph_kernel_size > 1:
        k = np.ones((morph_kernel_size, morph_kernel_size), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
        mask = cv2.dilate(mask, k, iterations=1)

    return mask.astype(bool)
