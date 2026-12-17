
import os
import rasterio
import numpy as np

BASE = r"C:\Satellite_AI_Project\datasets\processed"

folders = {
    "CLEAR": os.path.join(
        BASE, "ROIs1158_spring_s2", "s2_1"
    ),
    "CLOUDY": os.path.join(
        BASE, "ROIs1158_spring_s2_cloudy", "s2_cloudy_1"
    )
}

for image_type, folder in folders.items():

    print("\n" + "=" * 90)
    print(f"{image_type} DATASET - BAND QUALITY ANALYSIS")
    print("=" * 90)

    for band in range(1, 14):

        all_values = []

        for patch in range(100, 101):

            if image_type == "CLEAR":
                filename = f"ROIs1158_spring_s2_1_p{patch}.tif"
            else:
                filename = f"ROIs1158_spring_s2_cloudy_1_p{patch}.tif"

            filepath = os.path.join(folder, filename)

            print("\nFILE BEING INSPECTED:")
            print(os.path.abspath(filepath))
            print("FILE EXISTS:", os.path.exists(filepath))

            with rasterio.open(filepath) as src:

                print("IMAGE WIDTH:", src.width)
                print("IMAGE HEIGHT:", src.height)
                print("NUMBER OF BANDS:", src.count)

                data = src.read(band).astype(np.float32)
            all_values.append(data.flatten())

        values = np.concatenate(all_values)

        print(f"\nBAND {band}")
        print("-" * 50)
        print("Minimum:", np.min(values))
        print("Maximum:", np.max(values))
        print("Mean:", round(float(np.mean(values)), 2))
        print("Std Dev:", round(float(np.std(values)), 2))
        print("1st Percentile:", np.percentile(values, 1))
        print("50th Percentile:", np.percentile(values, 50))
        print("99th Percentile:", np.percentile(values, 99))
        print("Zero Percentage:",
              round(float(np.mean(values == 0) * 100), 2), "%")
        print("Unique Values:", len(np.unique(values)))

print("\nBAND QUALITY ANALYSIS COMPLETE")
