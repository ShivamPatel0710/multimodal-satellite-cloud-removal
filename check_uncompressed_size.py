
import tarfile
from pathlib import Path

RAW = Path(
    r"C:\Satellite_AI_Project\datasets\raw\SEN12MSCR\spring"
)

archives = {
    "Clear Sentinel-2": RAW / "ROIs1158_spring_s2.tar.gz",
    "Cloudy Sentinel-2": RAW / "ROIs1158_spring_s2_cloudy.tar.gz",
    "Sentinel-1 SAR": RAW / "ROIs1158_spring_s1.tar.gz",
}

total_bytes = 0
total_files = 0

print("\n========== UNCOMPRESSED DATASET SIZE ==========\n")

for name, archive in archives.items():

    print(f"Inspecting: {name}")

    size_bytes = 0
    tif_count = 0

    with tarfile.open(archive, mode="r:gz") as tar:
        for member in tar:
            if member.isfile() and member.name.lower().endswith(".tif"):
                size_bytes += member.size
                tif_count += 1

    size_gb = size_bytes / (1024 ** 3)

    print(f"TIFF files: {tif_count:,}")
    print(f"Uncompressed size: {size_gb:.2f} GB\n")

    total_bytes += size_bytes
    total_files += tif_count

print("========== FINAL SUMMARY ==========")

total_gb = total_bytes / (1024 ** 3)

print(f"Total TIFF files: {total_files:,}")
print(f"Total uncompressed size: {total_gb:.2f} GB")

if total_files > 0:
    average_triplet_mb = (
        total_bytes / 29117 / (1024 ** 2)
    )

    print(f"Average size per triplet: {average_triplet_mb:.2f} MB")

    for count in [500, 1000, 2000, 5000]:
        estimated_gb = (
            average_triplet_mb * count / 1024
        )
        print(
            f"Estimated size for {count:,} triplets: "
            f"{estimated_gb:.2f} GB"
        )
