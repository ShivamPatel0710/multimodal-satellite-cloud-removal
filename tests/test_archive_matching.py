"""Unit tests for triplet matching and synthetic tarfile indexing."""

from __future__ import annotations

import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.archive_index import (
    build_roi_distribution,
    list_archive_members_tarfile,
    match_triplets,
)
from src.data.naming import build_member_path


def _create_dummy_archive(path: Path, modality: str, items: list[tuple[int, int, int]]) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for roi, patch, size in items:
            member_name = build_member_path(modality, roi, patch)
            info = tarfile.TarInfo(name=member_name)
            info.size = size
            tar.addfile(info, io.BytesIO(b"x" * size))


class TestArchiveMatching(unittest.TestCase):
    def test_synthetic_three_way_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            items_s1 = [(1, 100, 525), (1, 101, 525), (2, 200, 525), (3, 300, 525)]
            items_s2 = [(1, 100, 1700), (1, 101, 1700), (2, 200, 1700)]
            items_s2c = [(1, 100, 1700), (1, 101, 1700), (2, 200, 1700)]

            p_s1 = tmp / "s1.tar.gz"
            p_s2 = tmp / "s2.tar.gz"
            p_s2c = tmp / "s2c.tar.gz"
            _create_dummy_archive(p_s1, "s1", items_s1)
            _create_dummy_archive(p_s2, "s2", items_s2)
            _create_dummy_archive(p_s2c, "s2_cloudy", items_s2c)

            recs = {
                "s1": list_archive_members_tarfile(p_s1, "s1")["records"],
                "s2": list_archive_members_tarfile(p_s2, "s2")["records"],
                "s2_cloudy": list_archive_members_tarfile(p_s2c, "s2_cloudy")["records"],
            }
            df, stats = match_triplets(recs)
            self.assertEqual(stats["matched_triplets"], 3)
            self.assertEqual(stats["unmatched_counts"]["s1"], 1)
            self.assertEqual(stats["unmatched_counts"]["s2"], 0)
            roi_df = build_roi_distribution(df)
            self.assertEqual(list(roi_df["roi_id"]), [1, 2])
            self.assertEqual(list(roi_df["patch_count"]), [2, 1])


if __name__ == "__main__":
    unittest.main()
