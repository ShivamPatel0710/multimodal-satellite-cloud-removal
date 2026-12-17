"""Held-out test set evaluation comparing Cloudy Input, Baseline U-Net, and Multimodal U-Net."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("GDAL_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.torch_dataset import SEN12MSCRDataset
from src.evaluation.metrics import evaluate_patch_metrics
from src.inference.predict import load_model_from_checkpoint
from src.preprocessing.normalization import MultimodalNormalizer, NormalizationConfig
from src.utils.paths import (
    METRICS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    SENTINEL2_BANDS,
    SPLITS_DIR,
    ensure_dirs,
    get_logger,
)

logger = get_logger("evaluate_models")


def run_evaluation(
    test_csv: Path = SPLITS_DIR / "test.csv",
    norm_config_path: Path = SPLITS_DIR / "normalization_stats.json",
    baseline_ckpt: Path = Path("checkpoints/baseline_unet_v1/best_checkpoint.pt"),
    multimodal_ckpt: Path = Path("checkpoints/multimodal_unet_v1/best_checkpoint.pt"),
    processed_dir: Path = PROCESSED_DIR,
    batch_size: int = 8,
    num_workers: int = 0,
) -> dict:
    """Evaluate Cloudy Input, Baseline U-Net, and Multimodal U-Net on the held-out test set."""
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = MultimodalNormalizer(NormalizationConfig.load(norm_config_path))

    test_ds = SEN12MSCRDataset(
        manifest_csv=test_csv,
        normalizer=norm,
        processed_dir=processed_dir,
        augment=False,
        return_cloud_mask=True,
    )
    loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    baseline_model, _ = load_model_from_checkpoint(baseline_ckpt, device)
    multimodal_model, _ = load_model_from_checkpoint(multimodal_ckpt, device)

    sample_rows: list[dict] = []
    band_accum: dict[str, dict[int, list[dict]]] = {
        name: {b: [] for b in range(1, 14)}
        for name in ("cloudy_input", "baseline_unet", "multimodal_unet")
    }

    logger.info("Evaluating %d test triplets on %s...", len(test_ds), device)
    with torch.no_grad():
        for batch in loader:
            cloudy_t = batch["cloudy_s2"].to(device, non_blocking=True)
            sar_t = batch["sar"].to(device, non_blocking=True)
            clear_t = batch["clear_s2"].to(device, non_blocking=True)

            pred_base_t = baseline_model(cloudy_t)
            pred_multi_t = multimodal_model(cloudy_t, sar_t)

            cloudy_refl = norm.inverse_s2_to_reflectance(cloudy_t.float()).cpu().numpy()
            clear_refl = norm.inverse_s2_to_reflectance(clear_t.float()).cpu().numpy()
            base_refl = norm.inverse_s2_to_reflectance(pred_base_t.float()).cpu().numpy()
            multi_refl = norm.inverse_s2_to_reflectance(pred_multi_t.float()).cpu().numpy()
            masks = batch["cloud_mask"].numpy().astype(bool)

            rois = batch["roi_id"].tolist()
            patches = batch["patch_id"].tolist()

            for i in range(len(rois)):
                mask_i = masks[i]
                target_i = clear_refl[i]
                for model_name, pred_i in (
                    ("cloudy_input", cloudy_refl[i]),
                    ("baseline_unet", base_refl[i]),
                    ("multimodal_unet", multi_refl[i]),
                ):
                    m = evaluate_patch_metrics(pred_i, target_i, cloud_mask=mask_i, data_range=1.0)
                    row = {
                        "model": model_name,
                        "roi_id": int(rois[i]),
                        "patch_id": int(patches[i]),
                        "cloud_fraction": m["cloud_fraction"],
                        "psnr": m["psnr"],
                        "ssim": m["ssim"],
                        "sam_deg": m["sam_deg"],
                        "mae": m["mae"],
                        "rmse": m["rmse"],
                        "cloud_psnr": m["cloud_region"]["psnr"],
                        "cloud_sam_deg": m["cloud_region"]["sam_deg"],
                        "cloud_mae": m["cloud_region"]["mae"],
                        "cloud_rmse": m["cloud_region"]["rmse"],
                        "clear_psnr": m["clear_region"]["psnr"],
                        "clear_sam_deg": m["clear_region"]["sam_deg"],
                        "clear_mae": m["clear_region"]["mae"],
                        "clear_rmse": m["clear_region"]["rmse"],
                    }
                    sample_rows.append(row)
                    for bm in m["per_band"]:
                        band_accum[model_name][bm["band_index"]].append(bm)

    per_sample_df = pd.DataFrame(sample_rows)
    per_sample_df.to_csv(METRICS_DIR / "per_sample_metrics.csv", index=False)

    # Aggregate summary table
    metric_cols = [
        "psnr", "ssim", "sam_deg", "mae", "rmse",
        "cloud_psnr", "cloud_sam_deg", "cloud_mae", "cloud_rmse",
        "clear_psnr", "clear_sam_deg", "clear_mae", "clear_rmse",
    ]
    summary_rows: list[dict] = []
    for model_name in ("cloudy_input", "baseline_unet", "multimodal_unet"):
        sub = per_sample_df[per_sample_df["model"] == model_name]
        rec: dict = {"model": model_name, "num_samples": int(len(sub))}
        for col in metric_cols:
            vals = sub[col].dropna()
            rec[f"{col}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            rec[f"{col}_std"] = float(vals.std()) if len(vals) else float("nan")
        summary_rows.append(rec)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(METRICS_DIR / "evaluation_summary.csv", index=False)

    # Per-band summary table
    band_rows: list[dict] = []
    for model_name in ("cloudy_input", "baseline_unet", "multimodal_unet"):
        for b_idx in range(1, 14):
            b_list = band_accum[model_name][b_idx]
            bname, bdesc = SENTINEL2_BANDS[b_idx - 1]
            band_rows.append(
                {
                    "model": model_name,
                    "band_index": b_idx,
                    "band_name": bname,
                    "band_desc": bdesc,
                    "psnr_mean": float(np.mean([x["psnr"] for x in b_list])),
                    "ssim_mean": float(np.mean([x["ssim"] for x in b_list])),
                    "mae_mean": float(np.mean([x["mae"] for x in b_list])),
                    "rmse_mean": float(np.mean([x["rmse"] for x in b_list])),
                }
            )
    per_band_df = pd.DataFrame(band_rows)
    per_band_df.to_csv(METRICS_DIR / "per_band_metrics.csv", index=False)

    write_evaluation_report(summary_df, per_band_df, len(test_ds), REPORTS_DIR / "evaluation_report.md")
    logger.info("Evaluation complete. Saved metrics to %s and %s", METRICS_DIR, REPORTS_DIR / "evaluation_report.md")
    return {"num_test_samples": len(test_ds), "summary": summary_rows}


def write_evaluation_report(
    summary_df: pd.DataFrame,
    per_band_df: pd.DataFrame,
    num_samples: int,
    output_path: Path,
) -> None:
    lines = [
        "# Model Evaluation Report",
        "",
        f"**Held-Out Test Samples:** {num_samples} (ROI-disjoint test split)",
        "**Evaluation Space:** Physical TOA Reflectance `[0.0, 1.0]` (DN `[0, 10000]` divided by `10000.0`, `data_range = 1.0`).",
        "",
        "> [!NOTE]",
        "> Because SEN12MS-CR does not ship ground-truth cloud masks, the cloud-region and clear-region "
        "metrics below use **algorithmically generated heuristic cloud masks** (`src/preprocessing/cloud_mask.py`) "
        "computed from the cloudy Sentinel-2 input.",
        "",
        "## 1. Aggregate Full-Image Reconstruction Metrics",
        "",
        "| Model / Input | PSNR (dB) ↑ | SSIM ↑ | SAM (°) ↓ | MAE (refl) ↓ | RMSE (refl) ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary_df.itertuples(index=False):
        lines.append(
            f"| `{r.model}` | {r.psnr_mean:.3f} ± {r.psnr_std:.3f} | "
            f"{r.ssim_mean:.4f} ± {r.ssim_std:.4f} | "
            f"{r.sam_deg_mean:.3f} ± {r.sam_deg_std:.3f} | "
            f"{r.mae_mean:.5f} | {r.rmse_mean:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Generated Cloud-Mask Stratified Metrics (Cloud Region vs. Clear Region)",
            "",
            "| Model / Input | Cloud PSNR ↑ | Cloud SAM (°) ↓ | Cloud MAE ↓ | Clear PSNR ↑ | Clear SAM (°) ↓ | Clear MAE ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in summary_df.itertuples(index=False):
        lines.append(
            f"| `{r.model}` | {r.cloud_psnr_mean:.3f} | {r.cloud_sam_deg_mean:.3f} | {r.cloud_mae_mean:.5f} | "
            f"{r.clear_psnr_mean:.3f} | {r.clear_sam_deg_mean:.3f} | {r.clear_mae_mean:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Band Comparison (All 13 Sentinel-2 Spectral Bands)",
            "",
            "| Band | Cloudy PSNR | Baseline PSNR | Multimodal PSNR | Cloudy SSIM | Baseline SSIM | Multimodal SSIM | Multimodal MAE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for b_idx in range(1, 14):
        sub = per_band_df[per_band_df["band_index"] == b_idx].set_index("model")
        bname = sub.loc["cloudy_input", "band_name"]
        lines.append(
            f"| {b_idx} ({bname}) | "
            f"{sub.loc['cloudy_input', 'psnr_mean']:.2f} | "
            f"{sub.loc['baseline_unet', 'psnr_mean']:.2f} | "
            f"{sub.loc['multimodal_unet', 'psnr_mean']:.2f} | "
            f"{sub.loc['cloudy_input', 'ssim_mean']:.4f} | "
            f"{sub.loc['baseline_unet', 'ssim_mean']:.4f} | "
            f"{sub.loc['multimodal_unet', 'ssim_mean']:.4f} | "
            f"{sub.loc['multimodal_unet', 'mae_mean']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Note on Normalization & Dynamic Range",
            "",
            "PSNR and SSIM are computed in `[0.0, 1.0]` TOA reflectance (`data_range = 1.0`) after exact "
            "inverse normalization of model outputs. Because `PSNR = 10 * log10(1.0^2 / MSE)` and "
            "`MAE_DN = 10000 * MAE_refl`, PSNR is scale-invariant as long as `data_range` matches the signal scaling.",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained cloud-removal models on held-out test set.")
    parser.add_argument("--baseline-ckpt", type=Path, default=Path("checkpoints/baseline_unet_v1/best_checkpoint.pt"))
    parser.add_argument("--multimodal-ckpt", type=Path, default=Path("checkpoints/multimodal_unet_v1/best_checkpoint.pt"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(list(argv) if argv is not None else None)
    res = run_evaluation(
        baseline_ckpt=args.baseline_ckpt,
        multimodal_ckpt=args.multimodal_ckpt,
        batch_size=args.batch_size,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
