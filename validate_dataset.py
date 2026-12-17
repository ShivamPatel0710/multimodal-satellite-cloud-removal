
import os
import rasterio

BASE = r"C:\Satellite_AI_Project\datasets\processed"

clear_folder = os.path.join(
    BASE, "ROIs1158_spring_s2", "s2_1"
)

cloudy_folder = os.path.join(
    BASE, "ROIs1158_spring_s2_cloudy", "s2_cloudy_1"
)

print("=" * 60)
print("SATELLITE DATASET VALIDATION")
print("=" * 60)

valid_pairs = 0

for patch in range(100, 110):

    clear_path = os.path.join(
        clear_folder,
        f"ROIs1158_spring_s2_1_p{patch}.tif"
    )

    cloudy_path = os.path.join(
        cloudy_folder,
        f"ROIs1158_spring_s2_cloudy_1_p{patch}.tif"
    )

    print(f"\n========== PATCH {patch} ==========")

    if not os.path.exists(clear_path):
        print("ERROR: Clear image missing")
        continue

    if not os.path.exists(cloudy_path):
        print("ERROR: Cloudy image missing")
        continue

    with rasterio.open(clear_path) as clear, \
         rasterio.open(cloudy_path) as cloudy:

        checks = {
            "Dimensions match":
                (clear.width, clear.height) ==
                (cloudy.width, cloudy.height),

            "Band count matches":
                clear.count == cloudy.count,

            "CRS matches":
                clear.crs == cloudy.crs,

            "Transform matches":
                clear.transform == cloudy.transform,

            "Data type matches":
                clear.dtypes == cloudy.dtypes
        }

        for name, result in checks.items():
            print(f"{name}: {result}")

        if all(checks.values()):
            print("PAIR VALIDATION: PASSED")
            valid_pairs += 1
        else:
            print("PAIR VALIDATION: FAILED")

print("\n" + "=" * 60)
print(f"VALID PAIRS: {valid_pairs}/10")
print("=" * 60)
