"""Unit tests for SEN12MS-CR naming and ROI/patch parsing."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.naming import build_member_path, parse_archive_member


class TestNaming(unittest.TestCase):
    def test_parse_valid_members(self) -> None:
        cases = [
            ("ROIs1158_spring_s1/s1_1/ROIs1158_spring_s1_1_p100.tif", "s1", 1, 100),
            ("ROIs1158_spring_s2/s2_42/ROIs1158_spring_s2_42_p0.tif", "s2", 42, 0),
            (
                "./ROIs1158_spring_s2_cloudy/s2_cloudy_115/ROIs1158_spring_s2_cloudy_115_p999.tif",
                "s2_cloudy",
                115,
                999,
            ),
        ]
        for raw, mod, roi, patch in cases:
            parsed = parse_archive_member(raw)
            self.assertIsNotNone(parsed)
            assert parsed is not None
            self.assertEqual(parsed.modality, mod)
            self.assertEqual(parsed.roi_id, roi)
            self.assertEqual(parsed.patch_id, patch)
            self.assertEqual(parsed.triplet_key, (roi, patch))
            self.assertEqual(parsed.member_path, build_member_path(mod, roi, patch))

    def test_non_tif_returns_none(self) -> None:
        self.assertIsNone(parse_archive_member("ROIs1158_spring_s1/"))
        self.assertIsNone(parse_archive_member("ROIs1158_spring_s1/s1_1/"))
        self.assertIsNone(parse_archive_member("ROIs1158_spring_s1/s1_1/readme.txt"))

    def test_mismatched_roi_raises(self) -> None:
        bad = "ROIs1158_spring_s1/s1_1/ROIs1158_spring_s1_2_p100.tif"
        with self.assertRaises(ValueError):
            parse_archive_member(bad)


if __name__ == "__main__":
    unittest.main()
