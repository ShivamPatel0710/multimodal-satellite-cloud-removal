"""Read-only archive indexing and three-way triplet matching for SEN12MS-CR."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import tarfile
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.data.naming import parse_archive_member
from src.utils.paths import (
    ARCHIVES,
    MANIFESTS_DIR,
    REPORTS_DIR,
    ensure_dirs,
    get_logger,
)

logger = get_logger("archive_index")


def _parse_tar_tv_line(line: str) -> tuple[str, int, bool] | None:
    """Parse one line from `tar -tvzf` output -> (path, size_bytes, is_dir)."""
    line = line.rstrip("\r\n")
    if not line:
        return None
    is_dir = line.startswith("d")
    parts = line.split(None, 8)
    if len(parts) < 9:
        return None
    try:
        size_bytes = int(parts[4])
    except ValueError:
        return None
    member_path = parts[8].strip()
    return member_path, size_bytes, is_dir


def list_archive_members(archive_path: Path, expected_modality: str) -> dict:
    """List `.tif` members, sizes, and any non-`.tif` regular files in a `.tar.gz`."""
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    records: list[dict] = []
    other_files: list[dict] = []
    parse_errors: list[str] = []

    logger.info("Scanning archive (read-only): %s", archive_path.name)
    proc = subprocess.Popen(
        ["tar", "-tvzf", str(archive_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        parsed_line = _parse_tar_tv_line(raw_line)
        if parsed_line is None:
            continue
        member_path, size_bytes, is_dir = parsed_line
        if is_dir:
            continue
        if not member_path.lower().endswith(".tif"):
            other_files.append({"path": member_path, "size_bytes": size_bytes})
            continue
        try:
            member = parse_archive_member(member_path)
        except ValueError as exc:
            parse_errors.append(str(exc))
            continue
        if member is None:
            parse_errors.append(f"Unrecognized TIFF path: {member_path}")
            continue
        if member.modality != expected_modality:
            parse_errors.append(
                f"Modality mismatch in {archive_path.name}: got {member.modality}, expected {expected_modality}"
            )
            continue
        records.append(
            {
                "roi_id": member.roi_id,
                "patch_id": member.patch_id,
                "modality": member.modality,
                "member_path": member.member_path,
                "size_bytes": size_bytes,
            }
        )

    stderr_text = proc.stderr.read() if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"tar -tvzf failed for {archive_path}: {stderr_text}")

    logger.info(
        "Completed %s: %d TIFFs, %d non-TIFF files, %d parse errors",
        archive_path.name,
        len(records),
        len(other_files),
        len(parse_errors),
    )
    return {
        "modality": expected_modality,
        "archive_path": str(archive_path),
        "records": records,
        "other_files": other_files,
        "parse_errors": parse_errors,
    }


def list_archive_members_tarfile(archive_path: Path, expected_modality: str) -> dict:
    """Pure-Python tarfile fallback for testing or systems without bsdtar."""
    records: list[dict] = []
    other_files: list[dict] = []
    parse_errors: list[str] = []

    with tarfile.open(archive_path, mode="r:gz") as tar:
        for info in tar:
            if not info.isfile():
                continue
            if not info.name.lower().endswith(".tif"):
                other_files.append({"path": info.name, "size_bytes": info.size})
                continue
            try:
                member = parse_archive_member(info.name)
            except ValueError as exc:
                parse_errors.append(str(exc))
                continue
            if member is None or member.modality != expected_modality:
                parse_errors.append(f"Invalid member {info.name}")
                continue
            records.append(
                {
                    "roi_id": member.roi_id,
                    "patch_id": member.patch_id,
                    "modality": member.modality,
                    "member_path": member.member_path,
                    "size_bytes": info.size,
                }
            )
    return {
        "modality": expected_modality,
        "archive_path": str(archive_path),
        "records": records,
        "other_files": other_files,
        "parse_errors": parse_errors,
    }


def match_triplets(modality_records: dict[str, list[dict]]) -> tuple[pd.DataFrame, dict]:
    """Inner-join s1, s2, and s2_cloudy records on (roi_id, patch_id)."""
    dfs: dict[str, pd.DataFrame] = {}
    summary: dict[str, dict] = {}

    for mod in ("s1", "s2", "s2_cloudy"):
        df = pd.DataFrame(modality_records[mod])
        if df.empty:
            raise ValueError(f"No TIFF records found for modality {mod}")
        dup_count = int(df.duplicated(subset=["roi_id", "patch_id"]).sum())
        df = df.drop_duplicates(subset=["roi_id", "patch_id"]).rename(
            columns={
                "member_path": f"{mod}_member",
                "size_bytes": f"{mod}_bytes",
            }
        )[["roi_id", "patch_id", f"{mod}_member", f"{mod}_bytes"]]
        dfs[mod] = df
        summary[mod] = {"total_tifs": len(df), "duplicates": dup_count}

    merged = dfs["s2"].merge(dfs["s2_cloudy"], on=["roi_id", "patch_id"], how="inner")
    merged = merged.merge(dfs["s1"], on=["roi_id", "patch_id"], how="inner")
    merged["triplet_bytes"] = merged["s1_bytes"] + merged["s2_bytes"] + merged["s2_cloudy_bytes"]
    merged = merged.sort_values(["roi_id", "patch_id"]).reset_index(drop=True)

    matched_keys = set(zip(merged["roi_id"], merged["patch_id"]))
    unmatched = {}
    for mod, df in dfs.items():
        keys = set(zip(df["roi_id"], df["patch_id"]))
        unmatched[mod] = len(keys - matched_keys)

    stats = {
        "per_modality": summary,
        "matched_triplets": len(merged),
        "unmatched_counts": unmatched,
        "total_uncompressed_bytes": int(merged["triplet_bytes"].sum()),
        "total_rois": int(merged["roi_id"].nunique()),
    }
    return merged, stats


def build_roi_distribution(triplets_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate matched triplet counts and byte sizes per ROI."""
    roi_df = (
        triplets_df.groupby("roi_id", as_index=False)
        .agg(
            patch_count=("patch_id", "count"),
            min_patch_id=("patch_id", "min"),
            max_patch_id=("patch_id", "max"),
            s1_bytes=("s1_bytes", "sum"),
            s2_bytes=("s2_bytes", "sum"),
            s2_cloudy_bytes=("s2_cloudy_bytes", "sum"),
            total_bytes=("triplet_bytes", "sum"),
        )
        .sort_values("roi_id")
        .reset_index(drop=True)
    )
    roi_df["total_mb"] = roi_df["total_bytes"] / (1024 ** 2)
    roi_df["total_gb"] = roi_df["total_bytes"] / (1024 ** 3)
    return roi_df


def write_matching_report(
    stats: dict,
    roi_df: pd.DataFrame,
    other_files: dict[str, list[dict]],
    parse_errors: dict[str, list[str]],
    output_path: Path,
) -> None:
    """Write human-readable Markdown archive matching & ROI distribution report."""
    total_gb = stats["total_uncompressed_bytes"] / (1024 ** 3)
    avg_mb = (
        stats["total_uncompressed_bytes"] / max(1, stats["matched_triplets"]) / (1024 ** 2)
    )
    lines = [
        "# Archive Matching & ROI Distribution Report",
        "",
        "## 1. Archive-Level Triplet Matching Summary",
        "",
        f"- **Matched Triplets:** {stats['matched_triplets']:,}",
        f"- **Distinct ROIs:** {stats['total_rois']:,}",
        f"- **Total Uncompressed Triplet Data:** {total_gb:.2f} GB ({stats['total_uncompressed_bytes']:,} bytes)",
        f"- **Average Size per Triplet:** {avg_mb:.3f} MB",
        "",
        "| Modality | TIFF Count | Duplicates | Unmatched | Non-TIFF Files | Parse Errors |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mod in ("s2", "s2_cloudy", "s1"):
        pm = stats["per_modality"][mod]
        um = stats["unmatched_counts"][mod]
        of = len(other_files.get(mod, []))
        pe = len(parse_errors.get(mod, []))
        lines.append(f"| `{mod}` | {pm['total_tifs']:,} | {pm['duplicates']} | {um} | {of} | {pe} |")

    lines.extend(["", "## 2. Non-TIFF Files Inside Archives", ""])
    any_other = False
    for mod, files in other_files.items():
        if files:
            any_other = True
            lines.append(f"- `{mod}`: {len(files)} files (first 10: {[f['path'] for f in files[:10]]})")
    if not any_other:
        lines.append("- None found. All regular files in all three archives are `.tif` patch files.")

    lines.extend(
        [
            "",
            "## 3. ROI Distribution Summary",
            "",
            f"- **Min patches in an ROI:** {int(roi_df['patch_count'].min())}",
            f"- **Median patches in an ROI:** {float(roi_df['patch_count'].median()):.1f}",
            f"- **Mean patches in an ROI:** {float(roi_df['patch_count'].mean()):.1f}",
            f"- **Max patches in an ROI:** {int(roi_df['patch_count'].max())}",
            "",
            "### Complete ROI Table",
            "",
            "| ROI ID | Patches | Patch ID Range | Uncompressed Size (MB) | Uncompressed Size (GB) |",
            "|---:|---:|---|---:|---:|",
        ]
    )
    for row in roi_df.itertuples(index=False):
        lines.append(
            f"| {row.roi_id} | {row.patch_count} | p{row.min_patch_id}–p{row.max_patch_id} | "
            f"{row.total_mb:.2f} | {row.total_gb:.3f} |"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_archive_indexing(force: bool = False, use_parallel: bool = True) -> dict:
    """Index all three SEN12MS-CR spring archives and persist matching tables."""
    ensure_dirs()
    triplets_csv = MANIFESTS_DIR / "archive_triplets.csv"
    triplets_parquet = MANIFESTS_DIR / "archive_triplets.parquet"
    roi_csv = MANIFESTS_DIR / "roi_distribution.csv"
    meta_json = MANIFESTS_DIR / "archive_index_summary.json"
    report_md = REPORTS_DIR / "archive_matching_report.md"

    if not force and triplets_parquet.exists() and roi_csv.exists() and meta_json.exists():
        logger.info("Using cached archive index at %s", triplets_parquet)
        return json.loads(meta_json.read_text(encoding="utf-8"))

    results: dict[str, dict] = {}
    if use_parallel:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = {
                pool.submit(list_archive_members, ARCHIVES[mod], mod): mod
                for mod in ("s1", "s2", "s2_cloudy")
            }
            for fut in concurrent.futures.as_completed(futs):
                mod = futs[fut]
                results[mod] = fut.result()
    else:
        for mod in ("s1", "s2", "s2_cloudy"):
            results[mod] = list_archive_members(ARCHIVES[mod], mod)

    modality_records = {mod: results[mod]["records"] for mod in ("s1", "s2", "s2_cloudy")}
    other_files = {mod: results[mod]["other_files"] for mod in ("s1", "s2", "s2_cloudy")}
    parse_errors = {mod: results[mod]["parse_errors"] for mod in ("s1", "s2", "s2_cloudy")}

    triplets_df, stats = match_triplets(modality_records)
    roi_df = build_roi_distribution(triplets_df)

    triplets_df.to_csv(triplets_csv, index=False)
    triplets_df.to_parquet(triplets_parquet, index=False)
    roi_df.to_csv(roi_csv, index=False)

    summary_payload = {
        **stats,
        "other_files": other_files,
        "parse_errors": parse_errors,
    }
    meta_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    write_matching_report(stats, roi_df, other_files, parse_errors, report_md)
    logger.info("Saved archive index, ROI distribution, and %s", report_md)
    return summary_payload


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Index SEN12MS-CR spring archives (read-only).")
    parser.add_argument("--force", action="store_true", help="Re-scan archives even if cache exists.")
    parser.add_argument("--sequential", action="store_true", help="Scan archives sequentially.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    summary = run_archive_indexing(force=args.force, use_parallel=not args.sequential)
    print(json.dumps({k: summary[k] for k in ("matched_triplets", "total_rois", "unmatched_counts")}, indent=2))


if __name__ == "__main__":
    main()
