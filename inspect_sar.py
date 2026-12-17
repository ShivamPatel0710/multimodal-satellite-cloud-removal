
import rasterio
import numpy as np
from pathlib import Path

# Dataset folders
root = Path(r"C:\Satellite_AI_Project\datasets\processed")

sar_folder = root / "ROIs1158_spring_s1" / "s1_1"
clear_folder = root / "ROIs1158_spring_s2" / "s2_1"
cloudy_folder = root / "ROIs1158_spring_s2_cloudy" / "s2_cloudy_1"

print("=" * 70)
print("SENTINEL-1 SAR INSPECTION AND THREE-WAY ALIGNMENT")
print("=" * 70)

patch_ids = range(100, 110)

for patch_id in patch_ids:

    sar_file = sar_folder / f"ROIs1158_spring_s1_1_p{patch_id}.tif"
    clear_file = clear_folder / f"ROIs1158_spring_s2_1_p{patch_id}.tif"
    cloudy_file = cloudy_folder / f"ROIs1158_spring_s2_cloudy_1_p{patch_id}.tif"

    print(f"\n{'=' * 60}")
    print(f"PATCH p{patch_id}")
    print("=" * 60)

    if not all(p.exists() for p in [sar_file, clear_file, cloudy_file]):
        print("ERROR: One or more files are missing.")
        continue

    with rasterio.open(sar_file) as sar, \
         rasterio.open(clear_file) as clear, \
         rasterio.open(cloudy_file) as cloudy:

        print("\n--- SAR METADATA ---")
        print("Bands:", sar.count)
        print("Dimensions:", sar.width, "x", sar.height)
        print("Data type:", sar.dtypes)
        print("CRS:", sar.crs)
        print("Transform:", sar.transform)
        print("Bounds:", sar.bounds)

        print("\n--- SAR BAND STATISTICS ---")

        for band in range(1, sar.count + 1):
            data = sar.read(band)
            valid = data[np.isfinite(data)]

            if valid.size > 0:
                print(
                    f"Band {band}: "
                    f"Min={valid.min():.4f}, "
                    f"Max={valid.max():.4f}, "
                    f"Mean={valid.mean():.4f}, "
                    f"Std={valid.std():.4f}"
                )

        print("\n--- IMAGE DIMENSIONS ---")
        print("SAR:", sar.width, "x", sar.height)
        print("Clear S2:", clear.width, "x", clear.height)
        print("Cloudy S2:", cloudy.width, "x", cloudy.height)

        print("\n--- ALIGNMENT CHECK ---")

        print("SAR vs Clear:")
        print("  Same dimensions:", (sar.width, sar.height) ==
              (clear.width, clear.height))
        print("  Same CRS:", sar.crs == clear.crs)
        print("  Same transform:", sar.transform == clear.transform)

        print("SAR vs Cloudy:")
        print("  Same dimensions:", (sar.width, sar.height) ==
              (cloudy.width, cloudy.height))
        print("  Same CRS:", sar.crs == cloudy.crs)
        print("  Same transform:", sar.transform == cloudy.transform)

print("\n" + "=" * 70)
print("SAR INSPECTION COMPLETED")
print("=" * 70)
