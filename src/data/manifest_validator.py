"""Actual GeoTIFF validation and dataset manifest generation using rasterio."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import rasterio

from src.utils.paths import MANIFESTS_DIR, PROCESSED_DIR, REPORTS_DIR, ensure_dirs, get_logger

logger = get_logger("manifest_validator")

EXPECTED_WIDTH = 256
EXPECTED_HEIGHT = 256
EXPECTED_S2_BANDS = 13
EXPECTED_S1_BANDS = 2


def validate_triplet_row(row_dict: dict, processed_dir: Path = PROCESSED_DIR) -> dict:
    """Validate one (s1, s2, s2_cloudy) triplet by actually reading pixels & GeoTIFF metadata."""
    roi_id = int(row_dict["roi_id"])
    patch_id = int(row_dict["patch_id"])
    s1_rel = str(row_dict["s1_member"])
    s2_rel = str(row_dict["s2_member"])
    s2c_rel = str(row_dict["s2_cloudy_member"])

    s1_path = processed_dir / s1_rel
    s2_path = processed_dir / s2_rel
    s2c_path = processed_dir / s2c_rel

    errors: list[str] = []
    if not s1_path.exists():
        errors.append("missing_s1")
    if not s2_path.exists():
        errors.append("missing_s2")
    if not s2c_path.exists():
        errors.append("missing_s2_cloudy")

    base_record = {
        "roi_id": roi_id,
        "patch_id": patch_id,
        "s1_path": s1_rel,
        "s2_path": s2_rel,
        "s2_cloudy_path": s2c_rel,
        "width": None,
        "height": None,
        "s1_bands": None,
        "s2_bands": None,
        "s2_cloudy_bands": None,
        "s1_dtype": None,
        "s2_dtype": None,
        "s2_cloudy_dtype": None,
        "crs": None,
        "transform": None,
        "s1_vv_min": None,
        "s1_vv_max": None,
        "s1_vh_min": None,
        "s1_vh_max": None,
        "s2_min": None,
        "s2_max": None,
        "s2_cloudy_min": None,
        "s2_cloudy_max": None,
        "valid": False,
        "error": "",
    }
    if errors:
        base_record["error"] = ";".join(errors)
        return base_record

    try:
        with (
            rasterio.open(s1_path) as ds_s1,
            rasterio.open(s2_path) as ds_s2,
            rasterio.open(s2c_path) as ds_s2c,
        ):
            base_record["width"] = ds_s2.width
            base_record["height"] = ds_s2.height
            base_record["s1_bands"] = ds_s1.count
            base_record["s2_bands"] = ds_s2.count
            base_record["s2_cloudy_bands"] = ds_s2c.count
            base_record["s1_dtype"] = ds_s1.dtypes[0]
            base_record["s2_dtype"] = ds_s2.dtypes[0]
            base_record["s2_cloudy_dtype"] = ds_s2c.dtypes[0]
            base_record["crs"] = str(ds_s2.crs) if ds_s2.crs else ""
            base_record["transform"] = json.dumps(list(ds_s2.transform)[:6])

            if (ds_s1.width, ds_s1.height) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
                errors.append(f"s1_dims_{ds_s1.width}x{ds_s1.height}")
            if (ds_s2.width, ds_s2.height) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
                errors.append(f"s2_dims_{ds_s2.width}x{ds_s2.height}")
            if (ds_s2c.width, ds_s2c.height) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
                errors.append(f"s2c_dims_{ds_s2c.width}x{ds_s2c.height}")

            if ds_s1.count != EXPECTED_S1_BANDS:
                errors.append(f"s1_bands_{ds_s1.count}")
            if ds_s2.count != EXPECTED_S2_BANDS:
                errors.append(f"s2_bands_{ds_s2.count}")
            if ds_s2c.count != EXPECTED_S2_BANDS:
                errors.append(f"s2c_bands_{ds_s2c.count}")

            if set(ds_s1.dtypes) != {"float32"}:
                errors.append(f"s1_dtype_{ds_s1.dtypes[0]}")
            if set(ds_s2.dtypes) != {"uint16"}:
                errors.append(f"s2_dtype_{ds_s2.dtypes[0]}")
            if set(ds_s2c.dtypes) != {"uint16"}:
                errors.append(f"s2c_dtype_{ds_s2c.dtypes[0]}")

            if ds_s2.crs is None or not (ds_s1.crs == ds_s2.crs == ds_s2c.crs):
                errors.append("crs_mismatch")
            if not (ds_s1.transform == ds_s2.transform == ds_s2c.transform):
                errors.append("transform_mismatch")

            arr_s1 = ds_s1.read()
            arr_s2 = ds_s2.read()
            arr_s2c = ds_s2c.read()

            if not np.all(np.isfinite(arr_s1)):
                errors.append("s1_nonfinite")
            else:
                base_record["s1_vv_min"] = float(np.min(arr_s1[0]))
                base_record["s1_vv_max"] = float(np.max(arr_s1[0]))
                base_record["s1_vh_min"] = float(np.min(arr_s1[1]))
                base_record["s1_vh_max"] = float(np.max(arr_s1[1]))

            if arr_s2.size == 0 or arr_s2c.size == 0:
                errors.append("empty_s2_array")
            else:
                base_record["s2_min"] = int(np.min(arr_s2))
                base_record["s2_max"] = int(np.max(arr_s2))
                base_record["s2_cloudy_min"] = int(np.min(arr_s2c))
                base_record["s2_cloudy_max"] = int(np.max(arr_s2c))

    except Exception as exc:  # noqa: BLE001
        errors.append(f"read_error:{type(exc).__name__}:{exc}")

    base_record["valid"] = len(errors) == 0
    base_record["error"] = ";".join(errors)
    return base_record


def run_manifest_validation(
    selected_csv: Path = MANIFESTS_DIR / "selected_triplets.csv",
    processed_dir: Path = PROCESSED_DIR,
    max_workers: int = 8,
    resume: bool = True,
) -> dict:
    """Validate all selected triplets with actual rasterio reads and save dataset_manifest."""
    ensure_dirs()
    if not selected_csv.exists():
        raise FileNotFoundError(f"Selected triplets file not found: {selected_csv}")

    selected_df = pd.read_csv(selected_csv)
    manifest_csv = MANIFESTS_DIR / "dataset_manifest.csv"
    manifest_parquet = MANIFESTS_DIR / "dataset_manifest.parquet"
    error_log = REPORTS_DIR / "extraction_validation_errors.log"

    cached_valid: dict[tuple[int, int], dict] = {}
    if resume and manifest_parquet.exists():
        prev_df = pd.read_parquet(manifest_parquet)
        for rec in prev_df[prev_df["valid"] == True].to_dict("records"):  # noqa: E712
            cached_valid[(int(rec["roi_id"]), int(rec["patch_id"]))] = rec

    rows_to_validate: list[dict] = []
    results: list[dict] = []
    for rec in selected_df.to_dict("records"):
        key = (int(rec["roi_id"]), int(rec["patch_id"]))
        if key in cached_valid:
            results.append(cached_valid[key])
        else:
            rows_to_validate.append(rec)

    logger.info(
        "Validating %d triplets (%d reused from valid cache)...",
        len(rows_to_validate),
        len(results),
    )

    if rows_to_validate:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(validate_triplet_row, row, processed_dir)
                for row in rows_to_validate
            ]
            for fut in concurrent.futures.as_completed(futs):
                results.append(fut.result())

    manifest_df = (
        pd.DataFrame(results)
        .sort_values(["roi_id", "patch_id"])
        .reset_index(drop=True)
    )
    manifest_df.to_csv(manifest_csv, index=False)
    manifest_df.to_parquet(manifest_parquet, index=False)

    invalid_df = manifest_df[manifest_df["valid"] == False]  # noqa: E712
    if not invalid_df.empty:
        err_lines = [
            f"roi={r.roi_id} patch={r.patch_id} error={r.error}"
            for r in invalid_df.itertuples(index=False)
        ]
        error_log.write_text("\n".join(err_lines) + "\n", encoding="utf-8")
        logger.warning("Validation found %d invalid triplets (logged to %s)", len(invalid_df), error_log)
    else:
        error_log.write_text("0 validation errors.\n", encoding="utf-8")

    summary = {
        "total_checked": int(len(manifest_df)),
        "valid_triplets": int(manifest_df["valid"].sum()),
        "invalid_triplets": int((~manifest_df["valid"]).sum()),
        "distinct_valid_rois": int(manifest_df[manifest_df["valid"]]["roi_id"].nunique()),
        "crs_counts": manifest_df[manifest_df["valid"]]["crs"].value_counts().to_dict(),
    }
    (MANIFESTS_DIR / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Validation summary: %s", summary)
    return summary


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate extracted GeoTIFFs and build dataset manifest.")
    parser.add_argument("--selected-csv", type=Path, default=MANIFESTS_DIR / "selected_triplets.csv")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(list(argv) if argv is not None else None)
    summary = run_manifest_validation(
        selected_csv=args.selected_csv,
        max_workers=args.workers,
        resume=not args.no_resume,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
