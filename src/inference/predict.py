"""GeoTIFF-preserving inference CLI for Sentinel-2 cloud removal."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import rasterio
import torch

from models.multimodal_unet import MultimodalUNet
from models.unet_baseline import UNetBaseline
from src.preprocessing.normalization import MultimodalNormalizer, NormalizationConfig
from src.utils.paths import SENTINEL2_BANDS, get_logger

logger = get_logger("inference")


def load_model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, str]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_type = ckpt["model_type"]
    mcfg = ckpt["model_config"]
    if model_type == "baseline":
        model = UNetBaseline(
            in_channels=int(mcfg.get("in_channels", 13)),
            out_channels=int(mcfg.get("out_channels", 13)),
            base_channels=int(mcfg.get("base_channels", 32)),
        )
    elif model_type == "multimodal":
        model = MultimodalUNet(
            optical_channels=int(mcfg.get("optical_channels", 13)),
            sar_channels=int(mcfg.get("sar_channels", 2)),
            out_channels=int(mcfg.get("out_channels", 13)),
            opt_base=int(mcfg.get("opt_base", 32)),
            sar_base=int(mcfg.get("sar_base", 16)),
        )
    else:
        raise ValueError(f"Unknown model_type in checkpoint: {model_type!r}")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, model_type


def predict_geotiff(
    cloudy_s2_path: Path,
    sar_path: Path | None,
    checkpoint_path: Path,
    norm_config_path: Path,
    output_path: Path,
    output_dtype: str = "uint16",
    device: torch.device | None = None,
) -> Path:
    """Reconstruct a 13-band Sentinel-2 GeoTIFF without requiring a clear reference."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    norm = MultimodalNormalizer(NormalizationConfig.load(norm_config_path))
    model, model_type = load_model_from_checkpoint(checkpoint_path, device)

    with rasterio.open(cloudy_s2_path) as src_s2:
        if src_s2.count != 13:
            raise ValueError(f"Expected 13 S2 bands, got {src_s2.count}")
        s2_dn = src_s2.read()
        profile = src_s2.profile.copy()
        s2_crs = src_s2.crs
        s2_transform = src_s2.transform
        s2_w, s2_h = src_s2.width, src_s2.height

    s2_in = torch.from_numpy(norm.normalize_s2(s2_dn)).unsqueeze(0).to(device)

    if model_type == "multimodal":
        if sar_path is None:
            raise ValueError("Multimodal model requires --sar GeoTIFF path.")
        with rasterio.open(sar_path) as src_sar:
            if src_sar.count != 2:
                raise ValueError(f"Expected 2 SAR bands, got {src_sar.count}")
            if (src_sar.width, src_sar.height) != (s2_w, s2_h):
                raise ValueError("SAR and cloudy S2 spatial dimensions do not match.")
            if src_sar.crs != s2_crs or src_sar.transform != s2_transform:
                raise ValueError("SAR and cloudy S2 CRS/transform do not match.")
            sar_db = src_sar.read()
        sar_in = torch.from_numpy(norm.normalize_s1(sar_db)).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_norm = model(s2_in, sar_in)
    else:
        with torch.no_grad():
            pred_norm = model(s2_in)

    pred_refl = norm.inverse_s2_to_reflectance(pred_norm.squeeze(0).cpu().numpy())
    if not np.all(np.isfinite(pred_refl)):
        raise RuntimeError("Inference produced non-finite values; aborting GeoTIFF write.")

    if output_dtype == "uint16":
        out_arr = norm.reflectance_to_uint16(pred_refl)
    elif output_dtype == "float32":
        out_arr = pred_refl.astype(np.float32)
    else:
        raise ValueError(f"Unsupported output_dtype: {output_dtype!r}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile.update(
        driver="GTiff",
        count=13,
        dtype=output_dtype,
        compress="lzw",
    )
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(out_arr)
        for idx, (bname, bdesc) in enumerate(SENTINEL2_BANDS, start=1):
            dst.set_band_description(idx, f"{bname} ({bdesc})")
        dst.update_tags(
            AREA_OR_POINT="Area",
            MODEL_TYPE=model_type,
            CHECKPOINT=checkpoint_path.name,
            UNIT="TOA_reflectance_x10000" if output_dtype == "uint16" else "TOA_reflectance",
        )

    logger.info("Saved reconstructed 13-band GeoTIFF to %s", output_path)
    return output_path


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run cloud removal inference on Sentinel-2 (+ SAR) GeoTIFF.")
    parser.add_argument("--cloudy-s2", type=Path, required=True)
    parser.add_argument("--sar", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--norm-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=["uint16", "float32"], default="uint16")
    args = parser.parse_args(list(argv) if argv is not None else None)
    predict_geotiff(
        cloudy_s2_path=args.cloudy_s2,
        sar_path=args.sar,
        checkpoint_path=args.checkpoint,
        norm_config_path=args.norm_config,
        output_path=args.output,
        output_dtype=args.dtype,
    )


if __name__ == "__main__":
    main()
