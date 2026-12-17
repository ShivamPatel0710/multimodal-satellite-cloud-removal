"""Quantitative reconstruction metrics (PSNR, SSIM, SAM, MAE, RMSE) in physical reflectance."""

from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim


def compute_mae_rmse_psnr(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute MAE, RMSE, and PSNR on (C, H, W) arrays, optionally restricted to a boolean (H, W) mask."""
    if mask is not None:
        if mask.ndim != 2:
            raise ValueError(f"Expected 2D mask, got {mask.shape}")
        if not np.any(mask):
            return {"mae": float("nan"), "rmse": float("nan"), "psnr": float("nan")}
        diff = pred[:, mask] - target[:, mask]
    else:
        diff = pred - target

    abs_err = np.abs(diff)
    sq_err = np.square(diff)
    mae = float(np.mean(abs_err))
    mse = float(np.mean(sq_err))
    rmse = float(np.sqrt(mse))
    if mse <= 1e-12:
        psnr = 100.0
    else:
        psnr = float(10.0 * np.log10((data_range ** 2) / mse))
    return {"mae": mae, "rmse": rmse, "psnr": psnr}


def compute_sam_degrees(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray | None = None,
    eps: float = 1e-8,
) -> float:
    """Compute mean Spectral Angle Mapper (degrees) safely ignoring zero-norm pixels."""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError(f"Expected matching (C, H, W) arrays, got {pred.shape} vs {target.shape}")

    p = pred.astype(np.float64)
    t = target.astype(np.float64)
    dot = np.sum(p * t, axis=0)
    norm_p = np.linalg.norm(p, axis=0)
    norm_t = np.linalg.norm(t, axis=0)

    valid = (norm_p > eps) & (norm_t > eps)
    if mask is not None:
        valid = valid & mask
    if not np.any(valid):
        return float("nan")

    cos_sim = dot[valid] / (norm_p[valid] * norm_t[valid])
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos_sim))
    return float(np.mean(angles_deg))


def compute_multiband_ssim(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0,
) -> tuple[float, list[float]]:
    """Compute per-band SSIM and mean SSIM across all channels of (C, H, W) reflectance arrays."""
    per_band: list[float] = []
    for c in range(pred.shape[0]):
        s = skimage_ssim(
            target[c].astype(np.float64),
            pred[c].astype(np.float64),
            data_range=data_range,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
        per_band.append(float(s))
    return float(np.mean(per_band)), per_band


def evaluate_patch_metrics(
    pred_refl: np.ndarray,
    target_refl: np.ndarray,
    cloud_mask: np.ndarray | None = None,
    data_range: float = 1.0,
) -> dict:
    """Compute full-image, per-band, and optional cloud/clear-region metrics for one patch."""
    agg = compute_mae_rmse_psnr(pred_refl, target_refl, data_range=data_range)
    mean_ssim, per_band_ssim = compute_multiband_ssim(pred_refl, target_refl, data_range=data_range)
    sam_deg = compute_sam_degrees(pred_refl, target_refl)

    per_band: list[dict[str, float]] = []
    for b in range(pred_refl.shape[0]):
        bm = compute_mae_rmse_psnr(pred_refl[b : b + 1], target_refl[b : b + 1], data_range=data_range)
        bm["ssim"] = per_band_ssim[b]
        bm["band_index"] = b + 1
        per_band.append(bm)

    result = {
        "psnr": agg["psnr"],
        "ssim": mean_ssim,
        "sam_deg": sam_deg,
        "mae": agg["mae"],
        "rmse": agg["rmse"],
        "per_band": per_band,
    }

    if cloud_mask is not None:
        cloud_m = compute_mae_rmse_psnr(pred_refl, target_refl, data_range=data_range, mask=cloud_mask)
        cloud_m["sam_deg"] = compute_sam_degrees(pred_refl, target_refl, mask=cloud_mask)
        clear_mask = ~cloud_mask
        clear_m = compute_mae_rmse_psnr(pred_refl, target_refl, data_range=data_range, mask=clear_mask)
        clear_m["sam_deg"] = compute_sam_degrees(pred_refl, target_refl, mask=clear_mask)
        result["cloud_region"] = cloud_m
        result["clear_region"] = clear_m
        result["cloud_fraction"] = float(np.mean(cloud_mask))

    return result
