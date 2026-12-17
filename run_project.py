"""Master reproducible pipeline runner for the Multimodal Satellite Cloud Removal project."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.archive_index import run_archive_indexing
from src.data.manifest_validator import run_manifest_validation
from src.data.selective_extract import run_selective_extraction
from src.data.splits import create_dataset_splits
from src.data.subset_selector import run_subset_selection
from src.evaluation.evaluate_models import run_evaluation
from src.evaluation.visualize import run_all_visualizations
from src.preprocessing.data_quality_audit import run_data_quality_audit
from src.training.trainer import run_training


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end or stage-specific SEN12MS-CR cloud removal pipeline."
    )
    parser.add_argument(
        "--stage",
        choices=[
            "index",
            "select",
            "extract",
            "validate",
            "split",
            "quality",
            "train-baseline",
            "train-multimodal",
            "evaluate",
            "visualize",
            "all-data",
            "all-experiments",
        ],
        required=True,
    )
    parser.add_argument("--resume", action="store_true", help="Resume training from latest_checkpoint.pt.")
    parser.add_argument("--target-triplets", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.stage in ("index", "all-data"):
        run_archive_indexing()
    if args.stage in ("select", "all-data"):
        run_subset_selection(target_triplets=args.target_triplets, seed=args.seed)
    if args.stage in ("extract", "all-data"):
        run_selective_extraction()
    if args.stage in ("validate", "all-data"):
        run_manifest_validation()
    if args.stage in ("split", "all-data"):
        create_dataset_splits(seed=args.seed)
    if args.stage in ("quality", "all-data"):
        run_data_quality_audit()
    if args.stage in ("train-baseline", "all-experiments"):
        run_training(Path("configs/baseline.yaml"), resume=args.resume)
    if args.stage in ("train-multimodal", "all-experiments"):
        run_training(Path("configs/multimodal.yaml"), resume=args.resume)
    if args.stage in ("evaluate", "all-experiments"):
        run_evaluation()
    if args.stage in ("visualize", "all-experiments"):
        run_all_visualizations()


if __name__ == "__main__":
    main()
