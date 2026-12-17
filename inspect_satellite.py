
import os
import rasterio
import numpy as np
import matplotlib.pyplot as plt

BASE = r"C:\Satellite_AI_Project\datasets\processed"

clear_folder = os.path.join(
    BASE, "ROIs1158_spring_s2", "s2_1"
)

cloudy_folder = os.path.join(
    BASE, "ROIs1158_spring_s2_cloudy", "s2_cloudy_1"
)

for patch in range(100, 110):

    clear_file = os.path.join(
        clear_folder,
        f"ROIs1158_spring_s2_1_p{patch}.tif"
    )

    cloudy_file = os.path.join(
        cloudy_folder,
        f"ROIs1158_spring_s2_cloudy_1_p{patch}.tif"
    )

    print(f"\n========== PATCH {patch} ==========")

    for label, filepath in [
        ("CLEAR", clear_file),
        ("CLOUDY", cloudy_file)
    ]:

        with rasterio.open(filepath) as src:

            image = src.read()

            print(f"\n{label} IMAGE")
            print("Dimensions:", src.width, "x", src.height)
            print("Bands:", src.count)
            print("Data type:", src.dtypes)
            print("CRS:", src.crs)
            print("Transform:", src.transform)
            print("Array shape:", image.shape)

            print("Minimum:", np.nanmin(image))
            print("Maximum:", np.nanmax(image))
            print("Mean:", np.nanmean(image))

    if patch == 100:

        with rasterio.open(clear_file) as src:
            clear_img = src.read()

        with rasterio.open(cloudy_file) as src:
            cloudy_img = src.read()

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        for ax, img, title in [
            (axes[0], clear_img, "Clear Sky"),
            (axes[1], cloudy_img, "Cloudy")
        ]:

            if img.shape[0] >= 4:

                rgb = np.stack(
                    [img[3], img[2], img[1]], axis=-1
                ).astype(np.float32)

                low, high = np.percentile(rgb, [2, 98])

                rgb = np.clip(
                    (rgb - low) / (high - low + 1e-8),
                    0, 1
                )

                ax.imshow(rgb)

            else:
                ax.imshow(img[0], cmap="gray")

            ax.set_title(title)
            ax.axis("off")

        plt.tight_layout()
        plt.show()
