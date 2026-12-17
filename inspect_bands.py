
import rasterio
import numpy as np
import os

BASE = r"C:\Satellite_AI_Project\datasets\processed"

files = {
    "CLEAR": os.path.join(
        BASE,
        "ROIs1158_spring_s2",
        "s2_1",
        "ROIs1158_spring_s2_1_p100.tif"
    ),

    "CLOUDY": os.path.join(
        BASE,
        "ROIs1158_spring_s2_cloudy",
        "s2_cloudy_1",
        "ROIs1158_spring_s2_cloudy_1_p100.tif"
    )
}

for label, filepath in files.items():

    print("\n" + "=" * 60)
    print(label, "IMAGE BAND INSPECTION")
    print("=" * 60)

    with rasterio.open(filepath) as src:

        print("Band count:", src.count)

        print("\nDataset descriptions:")
        print(src.descriptions)

        print("\nDataset tags:")
        print(src.tags())

        for band in range(1, src.count + 1):

            data = src.read(band)

            print(f"\nBAND {band}")
            print("Description:", src.descriptions[band - 1])
            print("Minimum:", np.min(data))
            print("Maximum:", np.max(data))
            print("Mean:", np.mean(data))
            print("Standard deviation:", np.std(data))
            print("Metadata:", src.tags(band))
