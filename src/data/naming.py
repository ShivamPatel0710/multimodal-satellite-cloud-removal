"""Parsing and path construction for SEN12MS-CR spring archive members."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Matches paths like:
#   ROIs1158_spring_s1/s1_1/ROIs1158_spring_s1_1_p100.tif
#   ROIs1158_spring_s2/s2_1/ROIs1158_spring_s2_1_p100.tif
#   ROIs1158_spring_s2_cloudy/s2_cloudy_1/ROIs1158_spring_s2_cloudy_1_p100.tif
_MEMBER_PATTERN = re.compile(
    r"^(?:\./)?ROIs1158_spring_(?P<mod>s1|s2|s2_cloudy)/"
    r"(?P=mod)_(?P<dir_roi>\d+)/"
    r"ROIs1158_spring_(?P=mod)_(?P<file_roi>\d+)_p(?P<patch>\d+)\.tif$"
)


@dataclass(frozen=True)
class ParsedMember:
    modality: str
    roi_id: int
    patch_id: int
    member_path: str

    @property
    def triplet_key(self) -> tuple[int, int]:
        return (self.roi_id, self.patch_id)


def parse_archive_member(member_path: str) -> ParsedMember | None:
    """Parse a SEN12MS-CR `.tif` archive member path.

    Returns None for directories or non-matching entries. Raises ValueError if
    the folder ROI and filename ROI disagree.
    """
    normalized = member_path.replace("\\", "/").strip()
    match = _MEMBER_PATTERN.match(normalized)
    if not match:
        return None
    dir_roi = int(match.group("dir_roi"))
    file_roi = int(match.group("file_roi"))
    if dir_roi != file_roi:
        raise ValueError(
            f"Mismatched ROI id in path {member_path!r}: dir={dir_roi}, file={file_roi}"
        )
    return ParsedMember(
        modality=match.group("mod"),
        roi_id=file_roi,
        patch_id=int(match.group("patch")),
        member_path=normalized.lstrip("./"),
    )


def build_member_path(modality: str, roi_id: int, patch_id: int) -> str:
    """Build canonical relative path for a SEN12MS-CR spring GeoTIFF."""
    if modality not in {"s1", "s2", "s2_cloudy"}:
        raise ValueError(f"Unsupported modality: {modality!r}")
    return (
        f"ROIs1158_spring_{modality}/{modality}_{roi_id}/"
        f"ROIs1158_spring_{modality}_{roi_id}_p{patch_id}.tif"
    )
