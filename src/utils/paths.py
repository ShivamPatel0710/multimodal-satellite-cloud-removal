"""Canonical project paths, disk-space checks, and logging utilities."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_SPRING_DIR = PROJECT_ROOT / "datasets" / "raw" / "SEN12MSCR" / "spring"
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
MANIFESTS_DIR = PROCESSED_DIR / "manifests"
SPLITS_DIR = PROCESSED_DIR / "splits"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
METRICS_DIR = OUTPUTS_DIR / "metrics"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
CONFIGS_DIR = PROJECT_ROOT / "configs"

ARCHIVES = {
    "s1": RAW_SPRING_DIR / "ROIs1158_spring_s1.tar.gz",
    "s2": RAW_SPRING_DIR / "ROIs1158_spring_s2.tar.gz",
    "s2_cloudy": RAW_SPRING_DIR / "ROIs1158_spring_s2_cloudy.tar.gz",
}

MODALITY_ROOT_DIRS = {
    "s1": "ROIs1158_spring_s1",
    "s2": "ROIs1158_spring_s2",
    "s2_cloudy": "ROIs1158_spring_s2_cloudy",
}

SENTINEL2_BANDS = [
    ("B1", "Coastal aerosol"),
    ("B2", "Blue"),
    ("B3", "Green"),
    ("B4", "Red"),
    ("B5", "Red edge 1"),
    ("B6", "Red edge 2"),
    ("B7", "Red edge 3"),
    ("B8", "Near infrared"),
    ("B8A", "Narrow near infrared"),
    ("B9", "Water vapour"),
    ("B10", "Cirrus"),
    ("B11", "Shortwave infrared 1"),
    ("B12", "Shortwave infrared 2"),
]

SENTINEL1_BANDS = [
    ("VV", "Vertical transmit / Vertical receive backscatter (dB)"),
    ("VH", "Vertical transmit / Horizontal receive backscatter (dB)"),
]


@dataclass(frozen=True)
class DiskUsage:
    total_bytes: int
    used_bytes: int
    free_bytes: int

    @property
    def total_gb(self) -> float:
        return self.total_bytes / (1024 ** 3)

    @property
    def used_gb(self) -> float:
        return self.used_bytes / (1024 ** 3)

    @property
    def free_gb(self) -> float:
        return self.free_bytes / (1024 ** 3)


def get_disk_usage(path: Path = PROJECT_ROOT) -> DiskUsage:
    """Return filesystem disk usage for the drive containing `path`."""
    usage = shutil.disk_usage(path)
    return DiskUsage(total_bytes=usage.total, used_bytes=usage.used, free_bytes=usage.free)


def ensure_dirs() -> None:
    """Create standard output/manifest/split directories if missing."""
    for d in (
        MANIFESTS_DIR,
        SPLITS_DIR,
        REPORTS_DIR,
        VISUALIZATIONS_DIR,
        PREDICTIONS_DIR,
        METRICS_DIR,
        CHECKPOINTS_DIR,
        EXPERIMENTS_DIR,
        CONFIGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Create a structured console + optional file logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger
