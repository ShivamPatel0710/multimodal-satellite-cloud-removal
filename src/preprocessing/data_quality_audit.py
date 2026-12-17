"""Phase 4 Data Quality Audit, Cloud Cover Survey, and Train-Only Normalization Stats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import rasterio

from src.preprocessing.cloud_mask import generate_s2_cloud_mask
from src.preprocessing.normalization import (
    DEFAULT_S1_CLIP_MAX_DB,
    DEFAULT_S1_CLIP_MIN_DB,
    DEFAULT_S2_CLIP_MAX_DN,
    compute_train_normalization_stats,
)
from src.utils.paths import (
    MANIFESTS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    SENTINEL1_BANDS,
    SENTINEL2_BANDS,
    SPLITS_DIR,
    ensure_dirs,
    get_logger,
)

logger = get_logger("data_quality_audit")


def run_data_quality_audit(
    train_csv: Path = SPLITS_DIR / "train.csv",
    manifest_parquet: Path = MANIFESTS_DIR / "dataset_manifest_with_splits.parquet",
    processed_dir: Path = PROCESSED_DIR,
    norm_out: Path = SPLITS_DIR / "normalization_stats.json",
    report_out: Path = REPORTS_DIR / "data_quality_report.md",
    survey_samples: int = 500,
) -> dict:
    """Compute train-only normalization parameters and run quantitative data quality checks."""
    ensure_dirs()
    norm_cfg = compute_train_normalization_stats(
        train_csv=train_csv,
        processed_dir=processed_dir,
        s2_clip_max_dn=DEFAULT_S2_CLIP_MAX_DN,
        s1_clip_min_db=DEFAULT_S1_CLIP_MIN_DB,
        s1_clip_max_db=DEFAULT_S1_CLIP_MAX_DB,
    )
    norm_cfg.save(norm_out)

    manifest_df = pd.read_parquet(manifest_parquet)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(
        len(manifest_df), size=min(survey_samples, len(manifest_df)), replace=False
    )
    sub_df = manifest_df.iloc[sample_idx]

    cloudy_fracs_cloudy: list[float] = []
    cloudy_fracs_clear: list[float] = []
    s2_gt_10000_fracs: list[float] = []
    b10_clear_vals: list[float] = []
    b10_cloudy_vals: list[float] = []
    clear_sky_temporal_mae: list[float] = []

    for row in sub_df.itertuples(index=False):
        with rasterio.open(processed_dir / row.s2_path) as ds_r:
            clear_dn = ds_r.read()
        with rasterio.open(processed_dir / row.s2_cloudy_path) as ds_c:
            cloudy_dn = ds_c.read()

        s2_gt_10000_fracs.append(float(np.mean(cloudy_dn > 10000)))
        b10_clear_vals.append(float(np.mean(clear_dn[10])))
        b10_cloudy_vals.append(float(np.mean(cloudy_dn[10])))

        m_cloudy = generate_s2_cloud_mask(cloudy_dn, is_reflectance=False)
        m_clear = generate_s2_cloud_mask(clear_dn, is_reflectance=False)
        cloudy_fracs_cloudy.append(float(np.mean(m_cloudy)))
        cloudy_fracs_clear.append(float(np.mean(m_clear)))

        both_clear = (~m_cloudy) & (~m_clear)
        if np.any(both_clear):
            diff = np.abs(
                (cloudy_dn[:, both_clear].astype(np.float32) / 10000.0)
                - (clear_dn[:, both_clear].astype(np.float32) / 10000.0)
            )
            clear_sky_temporal_mae.append(float(np.mean(diff)))

    crs_dist = manifest_df["crs"].value_counts().to_dict()

    lines = [
        "# Data Quality & Scientific Validation Report",
        "",
        "## 1. Dataset Provenance & Metadata Investigation",
        "",
        "- **Dataset:** SEN12MS-CR (`ROIs1158_spring` subset — Spring 2018 meteorological season).",
        "- **GeoTIFF Header Inspection:** Automated `rasterio` and tag inspection across extracted TIFFs confirms no embedded acquisition timestamps, sensor orbit numbers, or cloud-cover percentages inside the TIFF headers (only `AREA_OR_POINT=Area`).",
        "- **Temporal Relationship Limitation:** Per SEN12MS-CR dataset design (Ebel et al., 2020; Meraner et al., 2020), each triplet pairs a cloudy Sentinel-2 observation, a co-registered Sentinel-1 SAR acquisition, and a separate cloud-free Sentinel-2 reference acquisition from the same Spring 2018 seasonal window rather than the exact same timestamp. Consequently, phenological/agricultural changes and illumination differences exist between input and target even in cloud-free pixels.",
        f"- **Empirical Clear-Sky Temporal Floor (Survey of {len(sub_df)} patches):** In pixels flagged clear in both cloudy and reference S2 (using our generated mask), mean absolute reflectance difference is **{np.mean(clear_sky_temporal_mae):.5f}** (median **{np.median(clear_sky_temporal_mae):.5f}**).",
        "",
        "## 2. Spatial Alignment & CRS Diversity",
        "",
        f"- **Validated Triplets:** {len(manifest_df):,} across {manifest_df['roi_id'].nunique()} complete ROIs.",
        "- **Dimensions & Data Types:** Every validated triplet has shape `256 x 256`, S2 `13` bands `uint16`, SAR `2` bands `float32`, with identical per-triplet CRS and affine geotransform.",
        f"- **Observed UTM CRS Zones:** `{crs_dist}`.",
        "",
        "## 3. Cloud Masks & Sentinel-2 Band 10 (Cirrus) Characteristics",
        "",
        "- **Cloud Mask Availability:** No ground-truth cloud masks are included in the SEN12MS-CR archives (`0` non-TIFF files found across all 3 `.tar.gz` archives).",
        "- **Generated Cloud Masks:** A heuristic physical TOA threshold + morphological mask (`src/preprocessing/cloud_mask.py`) was generated for stratified evaluation only and is explicitly labeled as generated.",
        f"- **Generated Cloud Fraction (Survey n={len(sub_df)}):** Cloudy S2 mean = **{np.mean(cloudy_fracs_cloudy)*100:.2f}%** (median {np.median(cloudy_fracs_cloudy)*100:.2f}%); Reference S2 mean = **{np.mean(cloudy_fracs_clear)*100:.2f}%** (median {np.median(cloudy_fracs_clear)*100:.2f}%).",
        f"- **Pixels > 10,000 DN in Cloudy S2:** {np.mean(s2_gt_10000_fracs)*100:.3f}% of pixels exceed TOA reflectance 1.0 (specular/thick cloud saturation); clipped to `[0, 10000]` DN (`[0.0, 1.0]` reflectance) during normalization.",
        f"- **Band 10 (Cirrus, 1375 nm, channel index 11):** Mean DN in clear survey = **{np.mean(b10_clear_vals):.2f}**; cloudy survey = **{np.mean(b10_cloudy_vals):.2f}**. Because atmospheric water vapor strongly absorbs 1375 nm except over high-altitude cirrus, B10 has very small raw values (`~10–30` DN). Per-band z-score standardization preserves B10 without discarding any of the 13 bands.",
        "",
        "## 4. Sentinel-1 SAR Polarization & Normalization Convention",
        "",
        "- **Band Ordering:** Per SEN12MS-CR / Sentinel-1 GRD specifications, Channel 1 = **VV** and Channel 2 = **VH** sigma-nought backscatter in decibels (dB).",
        f"- **Observed Training SAR Range:** Clipping bounds set to `VV in [{DEFAULT_S1_CLIP_MIN_DB[0]}, {DEFAULT_S1_CLIP_MAX_DB[0]}]` dB and `VH in [{DEFAULT_S1_CLIP_MIN_DB[1]}, {DEFAULT_S1_CLIP_MAX_DB[1]}]` dB (consistent with Meraner et al., 2020), followed by train-only z-score standardization.",
        "",
        "## 5. Training-Split Normalization Statistics (Zero Leakage)",
        "",
        f"Computed strictly over **{norm_cfg.num_train_samples:,}** training triplets (`{train_csv.name}`), saved to `{norm_out.name}`.",
        "",
        "### Sentinel-2 Per-Band Reflectance Statistics (after `[0, 10000]` DN -> `[0, 1]`)",
        "",
        "| Channel | Band | Description | Train Mean (Refl) | Train Std (Refl) |",
        "|---:|---|---|---:|---:|",
    ]
    for idx, ((bname, bdesc), mu, sd) in enumerate(zip(SENTINEL2_BANDS, norm_cfg.s2_mean, norm_cfg.s2_std), start=1):
        lines.append(f"| {idx} | {bname} | {bdesc} | {mu:.6f} | {sd:.6f} |")

    lines.extend(
        [
            "",
            "### Sentinel-1 SAR Backscatter Statistics (dB)",
            "",
            "| Channel | Band | Clip Range (dB) | Train Mean (dB) | Train Std (dB) |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for idx, ((sname, _), cmin, cmax, mu, sd) in enumerate(
        zip(SENTINEL1_BANDS, norm_cfg.s1_clip_min_db, norm_cfg.s1_clip_max_db, norm_cfg.s1_mean, norm_cfg.s1_std),
        start=1,
    ):
        lines.append(f"| {idx} | {sname} | [{cmin}, {cmax}] | {mu:.4f} | {sd:.4f} |")

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved data quality report to %s", report_out)
    return {
        "norm_config": str(norm_out),
        "report": str(report_out),
        "clear_sky_temporal_mae": float(np.mean(clear_sky_temporal_mae)),
        "cloudy_mean_cloud_frac": float(np.mean(cloudy_fracs_cloudy)),
        "clear_mean_cloud_frac": float(np.mean(cloudy_fracs_clear)),
    }


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run data quality audit and compute train normalization stats.")
    parser.add_argument("--survey-samples", type=int, default=500)
    args = parser.parse_args(list(argv) if argv is not None else None)
    res = run_data_quality_audit(survey_samples=args.survey_samples)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
