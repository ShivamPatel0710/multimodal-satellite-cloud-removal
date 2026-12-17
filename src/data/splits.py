"""Leakage-free ROI-level train / validation / test splitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.utils.paths import MANIFESTS_DIR, REPORTS_DIR, SPLITS_DIR, ensure_dirs, get_logger

logger = get_logger("splits")


def assign_roi_splits(
    roi_counts: dict[int, int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[int, str]:
    """Assign each complete ROI to train, val, or test with zero ROI overlap.

    Uses a deterministic seeded greedy balance across ROI patch counts so both
    ROI separation and target patch proportions (~70/15/15) are respected.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Split ratios must sum to 1.0")
    if len(roi_counts) < 3:
        raise ValueError("Need at least 3 ROIs to form train, val, and test splits")

    rng = np.random.default_rng(seed)
    rois = sorted(roi_counts.keys())
    rng.shuffle(rois)

    # Sort descending by patch count after shuffling for tie-breaking, then assign greedily
    # to whichever split has the largest deficit relative to its target patch count.
    rois_sorted = sorted(rois, key=lambda r: roi_counts[r], reverse=True)
    total_patches = sum(roi_counts.values())
    targets = {
        "train": total_patches * train_ratio,
        "val": total_patches * val_ratio,
        "test": total_patches * test_ratio,
    }
    current = {"train": 0, "val": 0, "test": 0}
    assignment: dict[int, str] = {}

    # Guarantee at least 1 ROI per split first
    for split, roi in zip(("train", "val", "test"), rois_sorted[:3]):
        assignment[roi] = split
        current[split] += roi_counts[roi]

    for roi in rois_sorted[3:]:
        # Pick split with highest normalized remaining deficit
        best_split = max(
            ("train", "val", "test"),
            key=lambda s: (targets[s] - current[s]) / max(1.0, targets[s]),
        )
        assignment[roi] = best_split
        current[best_split] += roi_counts[roi]

    return assignment


def create_dataset_splits(
    manifest_parquet: Path = MANIFESTS_DIR / "dataset_manifest.parquet",
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict:
    """Create and persist ROI-level train/val/test split manifests."""
    ensure_dirs()
    if not manifest_parquet.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_parquet}")

    df = pd.read_parquet(manifest_parquet)
    valid_df = df[df["valid"] == True].copy()  # noqa: E712
    if valid_df.empty:
        raise ValueError("No valid triplets in dataset_manifest.parquet")

    roi_counts = (
        valid_df.groupby("roi_id")["patch_id"].count().astype(int).to_dict()
    )
    assignment = assign_roi_splits(
        roi_counts=roi_counts,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    valid_df["split"] = valid_df["roi_id"].map(assignment)

    # Verify zero ROI overlap across splits
    split_rois = {
        s: set(valid_df[valid_df["split"] == s]["roi_id"].unique().tolist())
        for s in ("train", "val", "test")
    }
    assert split_rois["train"].isdisjoint(split_rois["val"])
    assert split_rois["train"].isdisjoint(split_rois["test"])
    assert split_rois["val"].isdisjoint(split_rois["test"])

    summary = {
        "seed": seed,
        "ratios_requested": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "total_valid_triplets": int(len(valid_df)),
        "total_rois": len(roi_counts),
        "splits": {},
    }

    for s in ("train", "val", "test"):
        sub = valid_df[valid_df["split"] == s].sort_values(["roi_id", "patch_id"]).reset_index(drop=True)
        sub.to_csv(SPLITS_DIR / f"{s}.csv", index=False)
        sub.to_parquet(SPLITS_DIR / f"{s}.parquet", index=False)
        rois = sorted(int(r) for r in split_rois[s])
        summary["splits"][s] = {
            "num_rois": len(rois),
            "roi_ids": rois,
            "num_triplets": int(len(sub)),
            "proportion": round(len(sub) / len(valid_df), 4),
        }

    (SPLITS_DIR / "split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    valid_df.to_parquet(MANIFESTS_DIR / "dataset_manifest_with_splits.parquet", index=False)
    valid_df.to_csv(MANIFESTS_DIR / "dataset_manifest_with_splits.csv", index=False)

    lines = [
        "# ROI-Level Dataset Split Report",
        "",
        f"- **Random Seed:** {seed}",
        f"- **Total Valid Triplets:** {summary['total_valid_triplets']:,}",
        f"- **Total Distinct ROIs:** {summary['total_rois']}",
        "- **Cross-Split ROI Overlap:** 0 (verified disjoint)",
        "",
        "| Split | ROIs | Triplets | Share (%) | ROI IDs |",
        "|---|---:|---:|---:|---|",
    ]
    for s in ("train", "val", "test"):
        info = summary["splits"][s]
        lines.append(
            f"| `{s}` | {info['num_rois']} | {info['num_triplets']:,} | "
            f"{info['proportion'] * 100:.2f}% | {info['roi_ids']} |"
        )
    (REPORTS_DIR / "split_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Created ROI-level splits at %s", SPLITS_DIR)
    return summary


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Create ROI-level train/val/test splits.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)
    summary = create_dataset_splits(seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
