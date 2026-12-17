"""ROI-stratified, storage-aware subset selection for SEN12MS-CR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.utils.paths import (
    MANIFESTS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    SPLITS_DIR,
    ensure_dirs,
    get_disk_usage,
    get_logger,
)

logger = get_logger("subset_selector")


def select_geodiverse_rois(
    roi_df: pd.DataFrame,
    target_triplets: int = 5000,
    pinned_rois: list[int] | None = None,
    seed: int = 42,
) -> list[int]:
    """Select complete ROIs evenly spaced across the sorted ROI spectrum.

    Prioritizes complete ROI separation and geographical diversity across ROI IDs
    while staying as close as possible to `target_triplets`.
    """
    if roi_df.empty:
        raise ValueError("roi_df is empty")

    pinned = sorted(set(pinned_rois or []))
    roi_counts = dict(zip(roi_df["roi_id"].astype(int), roi_df["patch_count"].astype(int)))

    selected: list[int] = []
    running_total = 0
    for r in pinned:
        if r not in roi_counts:
            raise ValueError(f"Pinned ROI {r} not found in archive ROI table")
        selected.append(r)
        running_total += roi_counts[r]

    remaining = sorted(r for r in roi_counts if r not in selected)
    if not remaining or running_total >= target_triplets:
        return sorted(selected)

    rng = np.random.default_rng(seed)
    avg_patches = float(np.mean([roi_counts[r] for r in remaining]))
    est_needed = max(1, int(round((target_triplets - running_total) / max(1.0, avg_patches))))
    est_needed = min(est_needed, len(remaining))

    # Partition remaining sorted ROIs into `est_needed` contiguous strata across the ROI ID range
    # and pick one ROI per stratum (reproducibly), then top up or trim greedily at the end.
    strata = np.array_split(np.array(remaining, dtype=int), est_needed)
    candidate_order: list[int] = []
    leftovers: list[int] = []
    for stratum in strata:
        if len(stratum) == 0:
            continue
        chosen_idx = int(rng.integers(0, len(stratum)))
        chosen_roi = int(stratum[chosen_idx])
        candidate_order.append(chosen_roi)
        for idx, r in enumerate(stratum):
            if idx != chosen_idx:
                leftovers.append(int(r))

    # Add stratum representatives until adding the next one would overshoot further than stopping
    for r in candidate_order:
        c = roi_counts[r]
        if abs((running_total + c) - target_triplets) <= abs(running_total - target_triplets):
            selected.append(r)
            running_total += c

    # If still meaningfully below target, check remaining leftovers evenly spaced
    if running_total < target_triplets and leftovers:
        rng.shuffle(leftovers)
        for r in leftovers:
            c = roi_counts[r]
            if abs((running_total + c) - target_triplets) < abs(running_total - target_triplets):
                selected.append(r)
                running_total += c

    return sorted(selected)


def compute_already_extracted_bytes(selected_df: pd.DataFrame, processed_dir: Path = PROCESSED_DIR) -> int:
    """Count bytes of selected files already present with matching size on disk."""
    existing_bytes = 0
    for row in selected_df.itertuples(index=False):
        for col_member, col_bytes in (
            ("s1_member", "s1_bytes"),
            ("s2_member", "s2_bytes"),
            ("s2_cloudy_member", "s2_cloudy_bytes"),
        ):
            fp = processed_dir / getattr(row, col_member)
            if fp.exists() and fp.stat().st_size == int(getattr(row, col_bytes)):
                existing_bytes += int(getattr(row, col_bytes))
    return existing_bytes


def run_subset_selection(
    target_triplets: int = 5000,
    seed: int = 42,
    pinned_rois: list[int] | None = None,
    min_free_reserve_gb: float = 40.0,
) -> dict:
    """Select complete ROIs, verify disk headroom, and persist selection artifacts."""
    ensure_dirs()
    triplets_path = MANIFESTS_DIR / "archive_triplets.parquet"
    roi_path = MANIFESTS_DIR / "roi_distribution.csv"
    if not triplets_path.exists() or not roi_path.exists():
        raise FileNotFoundError("Archive index not found. Run `python -m src.data.archive_index` first.")

    triplets_df = pd.read_parquet(triplets_path)
    roi_df = pd.read_csv(roi_path)

    selected_rois = select_geodiverse_rois(
        roi_df=roi_df,
        target_triplets=target_triplets,
        pinned_rois=pinned_rois if pinned_rois is not None else [1],
        seed=seed,
    )

    selected_df = (
        triplets_df[triplets_df["roi_id"].isin(selected_rois)]
        .sort_values(["roi_id", "patch_id"])
        .reset_index(drop=True)
    )
    selected_roi_df = roi_df[roi_df["roi_id"].isin(selected_rois)].sort_values("roi_id")

    total_bytes = int(selected_df["triplet_bytes"].sum())
    already_bytes = compute_already_extracted_bytes(selected_df)
    additional_bytes = max(0, total_bytes - already_bytes)

    disk = get_disk_usage()
    projected_free_gb = (disk.free_bytes - additional_bytes) / (1024 ** 3)

    if projected_free_gb < min_free_reserve_gb:
        raise RuntimeError(
            f"Insufficient free space after extraction: projected {projected_free_gb:.2f} GB "
            f"< reserve {min_free_reserve_gb:.2f} GB (current free {disk.free_gb:.2f} GB, "
            f"needed {additional_bytes / (1024**3):.2f} GB)"
        )

    selected_csv = MANIFESTS_DIR / "selected_triplets.csv"
    selected_parquet = MANIFESTS_DIR / "selected_triplets.parquet"
    selected_rois_json = SPLITS_DIR / "selected_rois.json"
    report_md = REPORTS_DIR / "subset_selection_report.md"

    selected_df.to_csv(selected_csv, index=False)
    selected_df.to_parquet(selected_parquet, index=False)

    payload = {
        "seed": seed,
        "target_triplets": target_triplets,
        "actual_triplets": int(len(selected_df)),
        "num_selected_rois": len(selected_rois),
        "selected_roi_ids": [int(r) for r in selected_rois],
        "pinned_rois": [int(r) for r in (pinned_rois if pinned_rois is not None else [1])],
        "expected_total_bytes": total_bytes,
        "expected_total_gb": round(total_bytes / (1024 ** 3), 3),
        "already_extracted_bytes": already_bytes,
        "expected_additional_bytes": additional_bytes,
        "expected_additional_gb": round(additional_bytes / (1024 ** 3), 3),
        "disk_free_gb_before": round(disk.free_gb, 3),
        "projected_free_gb_after": round(projected_free_gb, 3),
        "min_free_reserve_gb": min_free_reserve_gb,
    }
    selected_rois_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Subset Selection & Storage Plan",
        "",
        f"- **Target Triplets:** {target_triplets:,}",
        f"- **Selected Triplets (Complete ROIs):** {payload['actual_triplets']:,}",
        f"- **Selected ROIs:** {payload['num_selected_rois']} of {len(roi_df)} total ROIs",
        f"- **Pinned ROIs (pre-extracted data included):** {payload['pinned_rois']}",
        f"- **Selection Seed:** {seed}",
        f"- **Total Subset Uncompressed Size:** {payload['expected_total_gb']:.2f} GB",
        f"- **Already Extracted on Disk:** {already_bytes / (1024**3):.4f} GB",
        f"- **Additional Extraction Required:** {payload['expected_additional_gb']:.2f} GB",
        f"- **Current Free Space on Drive:** {disk.free_gb:.2f} GB",
        f"- **Projected Free Space After Extraction:** {projected_free_gb:.2f} GB (Reserve >= {min_free_reserve_gb:.1f} GB)",
        "",
        "## Selected ROIs",
        "",
        "| ROI ID | Patches | Patch Range | Size (MB) | Size (GB) |",
        "|---:|---:|---|---:|---:|",
    ]
    for row in selected_roi_df.itertuples(index=False):
        lines.append(
            f"| {row.roi_id} | {row.patch_count} | p{row.min_patch_id}–p{row.max_patch_id} | "
            f"{row.total_mb:.2f} | {row.total_gb:.3f} |"
        )
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Persisted selected ROIs (%d ROIs, %d triplets) to %s", len(selected_rois), len(selected_df), selected_rois_json)
    return payload


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Select complete, geodiverse ROIs for SEN12MS-CR subset.")
    parser.add_argument("--target-triplets", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-reserve-gb", type=float, default=40.0)
    args = parser.parse_args(list(argv) if argv is not None else None)
    payload = run_subset_selection(
        target_triplets=args.target_triplets,
        seed=args.seed,
        min_free_reserve_gb=args.min_reserve_gb,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
