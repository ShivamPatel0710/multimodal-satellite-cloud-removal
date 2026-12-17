"""Scientific visualizations for training curves, metrics, and satellite reconstructions."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch

from src.inference.predict import load_model_from_checkpoint
from src.preprocessing.cloud_mask import generate_s2_cloud_mask
from src.preprocessing.normalization import MultimodalNormalizer, NormalizationConfig
from src.utils.paths import (
    EXPERIMENTS_DIR,
    METRICS_DIR,
    PROCESSED_DIR,
    SENTINEL2_BANDS,
    SPLITS_DIR,
    VISUALIZATIONS_DIR,
    ensure_dirs,
    get_logger,
)

logger = get_logger("visualize")


def rgb_from_reflectance(refl: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0, bounds: tuple[float, float] | None = None) -> np.ndarray:
    """Extract display RGB (B4, B3, B2) from (13, H, W) reflectance with percentile stretch."""
    rgb = np.stack([refl[3], refl[2], refl[1]], axis=-1).astype(np.float32)
    if bounds is None:
        lo = float(np.percentile(rgb, low_pct))
        hi = float(np.percentile(rgb, high_pct))
    else:
        lo, hi = bounds
    return np.clip((rgb - lo) / (hi - lo + 1e-8), 0.0, 1.0)


def plot_training_curves(
    baseline_hist: Path = EXPERIMENTS_DIR / "baseline_unet_v1" / "history.csv",
    multimodal_hist: Path = EXPERIMENTS_DIR / "multimodal_unet_v1" / "history.csv",
    out_path: Path = VISUALIZATIONS_DIR / "training_curves.png",
) -> None:
    df_b = pd.read_csv(baseline_hist)
    df_m = pd.read_csv(multimodal_hist)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    specs = [
        ("train_loss", "val_loss", "Composite Loss (L1 + 0.25 MSE + 0.1 SAM)", "Loss"),
        ("train_l1", "val_l1", "L1 Reconstruction Loss (Normalized)", "L1 Loss"),
        ("train_sam_rad", "val_sam_rad", "Spectral Angle Loss (Reflectance)", "SAM (radians)"),
    ]
    for ax, (tr_col, va_col, title, ylabel) in zip(axes, specs):
        ax.plot(df_b["epoch"], df_b[tr_col], "--", color="#1f77b4", alpha=0.65, label="Baseline Train")
        ax.plot(df_b["epoch"], df_b[va_col], "-", color="#1f77b4", linewidth=2, label="Baseline Val")
        ax.plot(df_m["epoch"], df_m[tr_col], "--", color="#d62728", alpha=0.65, label="Multimodal Train")
        ax.plot(df_m["epoch"], df_m[va_col], "-", color="#d62728", linewidth=2, label="Multimodal Val")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Training & Validation Curves: Baseline U-Net vs. Multimodal Dual-Branch U-Net", fontsize=13)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparisons(
    summary_csv: Path = METRICS_DIR / "evaluation_summary.csv",
    per_band_csv: Path = METRICS_DIR / "per_band_metrics.csv",
) -> None:
    df = pd.read_csv(summary_csv).set_index("model")
    labels = ["Cloudy Input", "Baseline U-Net", "Multimodal U-Net"]
    keys = ["cloudy_input", "baseline_unet", "multimodal_unet"]
    colors = ["#7f7f7f", "#1f77b4", "#2ca02c"]

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5))
    metrics = [
        ("psnr_mean", "PSNR (dB) ↑", "Higher is better"),
        ("ssim_mean", "SSIM ↑", "Higher is better"),
        ("sam_deg_mean", "SAM (degrees) ↓", "Lower is better"),
        ("rmse_mean", "RMSE (TOA Reflectance) ↓", "Lower is better"),
    ]
    for ax, (col, title, sub) in zip(axes, metrics):
        vals = [float(df.loc[k, col]) for k in keys]
        bars = ax.bar(labels, vals, color=colors, width=0.58)
        ax.set_title(f"{title}\n({sub})", fontsize=10)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v,
                f"{v:.3f}" if v >= 0.1 else f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.suptitle("Held-Out Test Set Quantitative Comparison (Reflectance Scale [0, 1])", fontsize=12)
    plt.tight_layout()
    plt.savefig(VISUALIZATIONS_DIR / "metric_comparison_bars.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Per-band plot
    bdf = pd.read_csv(per_band_csv)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    band_labels = [b for b, _ in SENTINEL2_BANDS]
    x = np.arange(13)
    for ax, col, title in [
        (axes[0], "psnr_mean", "Per-Band PSNR (dB) ↑"),
        (axes[1], "ssim_mean", "Per-Band SSIM ↑"),
        (axes[2], "mae_mean", "Per-Band MAE (Reflectance) ↓"),
    ]:
        for k, lbl, c in zip(keys, labels, colors):
            sub = bdf[bdf["model"] == k].sort_values("band_index")
            ax.plot(x, sub[col], marker="o", markersize=4, linewidth=1.8, color=c, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels(band_labels, rotation=45, fontsize=8.5)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.suptitle("Per-Band Reconstruction Performance Across All 13 Sentinel-2 Spectral Bands", fontsize=12)
    plt.tight_layout()
    plt.savefig(VISUALIZATIONS_DIR / "per_band_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_representative_reconstructions(
    per_sample_csv: Path = METRICS_DIR / "per_sample_metrics.csv",
    test_csv: Path = SPLITS_DIR / "test.csv",
    norm_config_path: Path = SPLITS_DIR / "normalization_stats.json",
    baseline_ckpt: Path = Path("checkpoints/baseline_unet_v1/best_checkpoint.pt"),
    multimodal_ckpt: Path = Path("checkpoints/multimodal_unet_v1/best_checkpoint.pt"),
    num_samples: int = 4,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = MultimodalNormalizer(NormalizationConfig.load(norm_config_path))
    base_model, _ = load_model_from_checkpoint(baseline_ckpt, device)
    multi_model, _ = load_model_from_checkpoint(multimodal_ckpt, device)

    ps_df = pd.read_csv(per_sample_csv)
    test_df = pd.read_csv(test_csv)
    multi_sub = ps_df[ps_df["model"] == "multimodal_unet"].copy()
    base_sub = ps_df[ps_df["model"] == "baseline_unet"].copy()
    merged = multi_sub.merge(
        base_sub[["roi_id", "patch_id", "psnr", "sam_deg"]],
        on=["roi_id", "patch_id"],
        suffixes=("_multi", "_base"),
    )
    # Pick samples across cloud-fraction quartiles where cloud cover is substantial
    cloudy_pool = merged[merged["cloud_fraction"] >= 0.15].sort_values("cloud_fraction")
    if len(cloudy_pool) < num_samples:
        cloudy_pool = merged.sort_values("cloud_fraction")
    pick_indices = np.linspace(0, len(cloudy_pool) - 1, num=min(num_samples, len(cloudy_pool)), dtype=int)
    picked = cloudy_pool.iloc[pick_indices]

    band_names = [b for b, _ in SENTINEL2_BANDS]

    for row in picked.itertuples(index=False):
        match = test_df[(test_df["roi_id"] == row.roi_id) & (test_df["patch_id"] == row.patch_id)].iloc[0]
        with rasterio.open(PROCESSED_DIR / match["s2_cloudy_path"]) as ds_c:
            cloudy_dn = ds_c.read()
        with rasterio.open(PROCESSED_DIR / match["s1_path"]) as ds_s:
            sar_db = ds_s.read()
        with rasterio.open(PROCESSED_DIR / match["s2_path"]) as ds_r:
            clear_dn = ds_r.read()

        cloudy_t = torch.from_numpy(norm.normalize_s2(cloudy_dn)).unsqueeze(0).to(device)
        sar_t = torch.from_numpy(norm.normalize_s1(sar_db)).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_b = norm.inverse_s2_to_reflectance(base_model(cloudy_t)).squeeze(0).cpu().numpy()
            pred_m = norm.inverse_s2_to_reflectance(multi_model(cloudy_t, sar_t)).squeeze(0).cpu().numpy()

        cloudy_refl = cloudy_dn.astype(np.float32) / 10000.0
        clear_refl = clear_dn.astype(np.float32) / 10000.0
        cloud_mask = generate_s2_cloud_mask(cloudy_dn, is_reflectance=False)

        # Anchor display contrast bounds to clear reference for fair visual comparison
        ref_rgb_raw = np.stack([clear_refl[3], clear_refl[2], clear_refl[1]], axis=-1)
        disp_bounds = (float(np.percentile(ref_rgb_raw, 2)), float(np.percentile(ref_rgb_raw, 98)))

        err_b = np.mean(np.abs(pred_b - clear_refl), axis=0)
        err_m = np.mean(np.abs(pred_m - clear_refl), axis=0)
        vmax_err = max(0.05, float(np.percentile(np.concatenate([err_b.ravel(), err_m.ravel()]), 98)))

        fig, axes = plt.subplots(2, 4, figsize=(18, 9))
        axes[0, 0].imshow(rgb_from_reflectance(cloudy_refl, bounds=disp_bounds))
        axes[0, 0].set_title(f"Cloudy S2 RGB\n(Gen. Cloud Cover: {row.cloud_fraction*100:.1f}%)")

        axes[0, 1].imshow(sar_db[0], cmap="gray", vmin=-25, vmax=0)
        axes[0, 1].set_title("Sentinel-1 SAR VV (dB)")

        axes[0, 2].imshow(sar_db[1], cmap="gray", vmin=-32.5, vmax=0)
        axes[0, 2].set_title("Sentinel-1 SAR VH (dB)")

        axes[0, 3].imshow(rgb_from_reflectance(clear_refl, bounds=disp_bounds))
        axes[0, 3].set_title("Clear S2 Reference RGB")

        axes[1, 0].imshow(rgb_from_reflectance(pred_b, bounds=disp_bounds))
        axes[1, 0].set_title(f"Baseline U-Net RGB\nPSNR={row.psnr_base:.2f} dB | SAM={row.sam_deg_base:.2f}°")

        axes[1, 1].imshow(rgb_from_reflectance(pred_m, bounds=disp_bounds))
        axes[1, 1].set_title(f"Multimodal U-Net RGB\nPSNR={row.psnr_multi:.2f} dB | SAM={row.sam_deg_multi:.2f}°")

        im_eb = axes[1, 2].imshow(err_b, cmap="inferno", vmin=0.0, vmax=vmax_err)
        axes[1, 2].set_title("Baseline Mean Abs Error (Refl)")
        plt.colorbar(im_eb, ax=axes[1, 2], fraction=0.046, pad=0.04)

        im_em = axes[1, 3].imshow(err_m, cmap="inferno", vmin=0.0, vmax=vmax_err)
        axes[1, 3].set_title("Multimodal Mean Abs Error (Refl)")
        plt.colorbar(im_em, ax=axes[1, 3], fraction=0.046, pad=0.04)

        for ax in axes.ravel():
            ax.axis("off")

        fig.suptitle(f"Test Patch Reconstruction Comparison — ROI {row.roi_id}, Patch p{row.patch_id}", fontsize=13)
        plt.tight_layout()
        plt.savefig(
            VISUALIZATIONS_DIR / f"reconstruction_panel_roi{row.roi_id}_p{row.patch_id}.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(fig)

        # Spectral signature plot at mean over generated cloud pixels (or full patch if clear)
        sel = cloud_mask if np.any(cloud_mask) else np.ones_like(cloud_mask, dtype=bool)
        fig_s, ax_s = plt.subplots(figsize=(10, 4.5))
        x = np.arange(13)
        ax_s.plot(x, cloudy_refl[:, sel].mean(axis=1), "--o", color="#7f7f7f", label="Cloudy S2 Input")
        ax_s.plot(x, clear_refl[:, sel].mean(axis=1), "-s", color="#000000", linewidth=2, label="Clear S2 Reference")
        ax_s.plot(x, pred_b[:, sel].mean(axis=1), "-^", color="#1f77b4", label="Baseline U-Net")
        ax_s.plot(x, pred_m[:, sel].mean(axis=1), "-d", color="#2ca02c", label="Multimodal U-Net")
        ax_s.set_xticks(x)
        ax_s.set_xticklabels(band_names)
        ax_s.set_ylabel("Mean TOA Reflectance")
        ax_s.set_title(
            f"13-Band Mean Spectral Signature (Cloud-Masked Region) — ROI {row.roi_id}, p{row.patch_id}"
        )
        ax_s.grid(alpha=0.3)
        ax_s.legend()
        plt.tight_layout()
        plt.savefig(
            VISUALIZATIONS_DIR / f"spectral_signature_roi{row.roi_id}_p{row.patch_id}.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(fig_s)


def run_all_visualizations() -> None:
    ensure_dirs()
    plot_training_curves()
    plot_metric_comparisons()
    plot_representative_reconstructions()
    logger.info("Saved all visualizations to %s", VISUALIZATIONS_DIR)


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate scientific plots and reconstruction panels.")
    parser.parse_args(list(argv) if argv is not None else None)
    run_all_visualizations()


if __name__ == "__main__":
    main()
