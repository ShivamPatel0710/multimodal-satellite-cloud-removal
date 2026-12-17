"""Storage-safe, resumable selective extraction from SEN12MS-CR archives."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.utils.paths import (
    ARCHIVES,
    MANIFESTS_DIR,
    PROCESSED_DIR,
    ensure_dirs,
    get_disk_usage,
    get_logger,
)

logger = get_logger("selective_extract")


def find_missing_members(
    selected_df: pd.DataFrame,
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, list[tuple[str, int]]]:
    """Return archive members per modality that are missing or size-mismatched on disk."""
    missing: dict[str, list[tuple[str, int]]] = {"s1": [], "s2": [], "s2_cloudy": []}
    for row in selected_df.itertuples(index=False):
        for mod in ("s1", "s2", "s2_cloudy"):
            member_path = str(getattr(row, f"{mod}_member"))
            expected_bytes = int(getattr(row, f"{mod}_bytes"))
            dest_file = processed_dir / member_path
            if dest_file.exists() and dest_file.stat().st_size == expected_bytes:
                continue
            missing[mod].append((member_path, expected_bytes))
    return missing


def extract_members_from_archive(
    archive_path: Path,
    members: list[str],
    dest_dir: Path,
) -> None:
    """Extract only `members` from `archive_path` into `dest_dir` in one streaming pass."""
    if not members:
        return
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive missing: {archive_path}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
        for m in members:
            tmp.write(m + "\n")
        list_file = Path(tmp.name)

    try:
        logger.info("Extracting %d files from %s -> %s", len(members), archive_path.name, dest_dir)
        proc = subprocess.run(
            ["tar", "-xzf", str(archive_path), "-C", str(dest_dir), "-T", str(list_file)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Selective tar extraction failed for {archive_path.name}: {proc.stderr.strip()}"
            )
    finally:
        list_file.unlink(missing_ok=True)


def run_selective_extraction(
    selected_csv: Path = MANIFESTS_DIR / "selected_triplets.csv",
    processed_dir: Path = PROCESSED_DIR,
    min_free_reserve_gb: float = 40.0,
    archives: dict[str, Path] | None = None,
) -> dict:
    """Extract missing files for `selected_csv` with pre-flight disk-space protection."""
    ensure_dirs()
    if not selected_csv.exists():
        raise FileNotFoundError(f"Selected triplets manifest not found: {selected_csv}")

    archive_map = archives or ARCHIVES
    selected_df = pd.read_csv(selected_csv)
    missing = find_missing_members(selected_df, processed_dir=processed_dir)

    bytes_needed = sum(sz for mod_list in missing.values() for _, sz in mod_list)
    files_needed = sum(len(mod_list) for mod_list in missing.values())

    disk_before = get_disk_usage(processed_dir)
    projected_free_gb = (disk_before.free_bytes - bytes_needed) / (1024 ** 3)
    logger.info(
        "Missing files: %d (%.3f GB). Free before: %.2f GB. Projected free: %.2f GB",
        files_needed,
        bytes_needed / (1024 ** 3),
        disk_before.free_gb,
        projected_free_gb,
    )

    if projected_free_gb < min_free_reserve_gb:
        raise RuntimeError(
            f"Aborting extraction: projected free space {projected_free_gb:.2f} GB "
            f"is below reserve {min_free_reserve_gb:.2f} GB."
        )

    extracted_counts: dict[str, int] = {}
    for mod in ("s1", "s2", "s2_cloudy"):
        items = missing[mod]
        if not items:
            logger.info("[%s] All %d selected files already extracted.", mod, len(selected_df))
            extracted_counts[mod] = 0
            continue

        # Check live disk space right before each archive pass
        mod_bytes = sum(sz for _, sz in items)
        live_disk = get_disk_usage(processed_dir)
        if (live_disk.free_bytes - mod_bytes) / (1024 ** 3) < min_free_reserve_gb:
            raise RuntimeError(
                f"Stopping safely before {mod}: free {live_disk.free_gb:.2f} GB, "
                f"needed {mod_bytes / (1024**3):.2f} GB, reserve {min_free_reserve_gb:.2f} GB."
            )

        extract_members_from_archive(
            archive_path=archive_map[mod],
            members=[m for m, _ in items],
            dest_dir=processed_dir,
        )
        extracted_counts[mod] = len(items)

    remaining_after = find_missing_members(selected_df, processed_dir=processed_dir)
    remaining_count = sum(len(v) for v in remaining_after.values())
    disk_after = get_disk_usage(processed_dir)

    summary = {
        "selected_triplets": int(len(selected_df)),
        "extracted_this_run": extracted_counts,
        "remaining_missing_files": remaining_count,
        "disk_free_gb_before": round(disk_before.free_gb, 3),
        "disk_free_gb_after": round(disk_after.free_gb, 3),
    }
    if remaining_count > 0:
        logger.warning("Extraction finished with %d missing/size-mismatched files.", remaining_count)
    else:
        logger.info("All %d triplets extracted and size-verified on disk.", len(selected_df))
    return summary


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Resumable selective extraction for SEN12MS-CR.")
    parser.add_argument("--selected-csv", type=Path, default=MANIFESTS_DIR / "selected_triplets.csv")
    parser.add_argument("--min-reserve-gb", type=float, default=40.0)
    args = parser.parse_args(list(argv) if argv is not None else None)
    summary = run_selective_extraction(
        selected_csv=args.selected_csv,
        min_free_reserve_gb=args.min_reserve_gb,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
