"""Unit tests for ROI subset selection, selective extraction, and GeoTIFF validation."""

from __future__ import annotations

import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.manifest_validator import validate_triplet_row
from src.data.naming import build_member_path
from src.data.selective_extract import extract_members_from_archive, find_missing_members
from src.data.subset_selector import select_geodiverse_rois


def _write_test_geotiff(path: Path, bands: int, dtype: str, crs: str = "EPSG:32737") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    transform = from_origin(390772.34, 8114182.84, 10.0, 10.0)
    if dtype == "float32":
        data = np.full((bands, 256, 256), -12.5, dtype=np.float32)
    else:
        data = np.full((bands, 256, 256), 1200, dtype=np.uint16)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=256,
        width=256,
        count=bands,
        dtype=dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(data)


class TestSubsetAndExtraction(unittest.TestCase):
    def test_select_geodiverse_complete_rois(self) -> None:
        roi_df = pd.DataFrame(
            {"roi_id": list(range(1, 51)), "patch_count": [200] * 50}
        )
        selected = select_geodiverse_rois(roi_df, target_triplets=2000, pinned_rois=[1], seed=42)
        self.assertIn(1, selected)
        total = roi_df[roi_df["roi_id"].isin(selected)]["patch_count"].sum()
        self.assertEqual(total, 2000)
        # Ensure diversity across the ROI range rather than taking 1..10 sequentially
        self.assertGreater(max(selected), 30)

    def test_selective_extract_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            archive = tmp / "test_s1.tar.gz"
            dest = tmp / "processed"
            m1 = build_member_path("s1", 1, 100)
            m2 = build_member_path("s1", 1, 101)
            with tarfile.open(archive, "w:gz") as tar:
                for m, payload in [(m1, b"file100"), (m2, b"file101_data")]:
                    info = tarfile.TarInfo(name=m)
                    info.size = len(payload)
                    tar.addfile(info, io.BytesIO(payload))

            extract_members_from_archive(archive, [m1], dest)
            self.assertTrue((dest / m1).exists())
            self.assertFalse((dest / m2).exists())

            df = pd.DataFrame(
                [
                    {
                        "roi_id": 1,
                        "patch_id": 100,
                        "s1_member": m1,
                        "s1_bytes": 7,
                        "s2_member": m1,
                        "s2_bytes": 7,
                        "s2_cloudy_member": m1,
                        "s2_cloudy_bytes": 7,
                    },
                    {
                        "roi_id": 1,
                        "patch_id": 101,
                        "s1_member": m2,
                        "s1_bytes": 12,
                        "s2_member": m2,
                        "s2_bytes": 12,
                        "s2_cloudy_member": m2,
                        "s2_cloudy_bytes": 12,
                    },
                ]
            )
            missing = find_missing_members(df, processed_dir=dest)
            self.assertEqual(missing["s1"], [(m2, 12)])

    def test_validate_triplet_row_valid_and_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            s1_m = build_member_path("s1", 1, 100)
            s2_m = build_member_path("s2", 1, 100)
            s2c_m = build_member_path("s2_cloudy", 1, 100)
            _write_test_geotiff(tmp / s1_m, 2, "float32")
            _write_test_geotiff(tmp / s2_m, 13, "uint16")
            _write_test_geotiff(tmp / s2c_m, 13, "uint16")

            row = {
                "roi_id": 1,
                "patch_id": 100,
                "s1_member": s1_m,
                "s2_member": s2_m,
                "s2_cloudy_member": s2c_m,
            }
            res_ok = validate_triplet_row(row, processed_dir=tmp)
            self.assertTrue(res_ok["valid"])
            self.assertEqual(res_ok["crs"], "EPSG:32737")

            # Introduce CRS mismatch
            _write_test_geotiff(tmp / s2c_m, 13, "uint16", crs="EPSG:32632")
            res_bad = validate_triplet_row(row, processed_dir=tmp)
            self.assertFalse(res_bad["valid"])
            self.assertIn("crs_mismatch", res_bad["error"])


if __name__ == "__main__":
    unittest.main()
