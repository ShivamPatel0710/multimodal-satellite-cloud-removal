
import os
import rasterio
import numpy as np
import matplotlib.pyplot as plt

BASE = r"C:\Satellite_AI_Project\datasets\processed"

clear_path = os.path.join(
    BASE,
    "ROIs1158_spring_s2",
    "s2_1",
    "ROIs1158_spring_s2_1_p100.tif"
)

cloudy_path = os.path.join(
    BASE,
    "ROIs1158_spring_s2_cloudy",
    "s2_cloudy_1",
    "ROIs1158_spring_s2_cloudy_1_p100.tif"
)

def create_rgb(filepath):
    with rasterio.open(filepath) as src:
        # Sentinel-2 RGB = B4, B3, B2
        red = src.read(4).astype(np.float32)
        green = src.read(3).astype(np.float32)
        blue = src.read(2).astype(np.float32)

    rgb = np.stack([red, green, blue], axis=-1)

    # Percentile-based contrast enhancement
    low = np.percentile(rgb, 2)
    high = np.percentile(rgb, 98)

    rgb = np.clip((rgb - low) / (high - low), 0, 1)

    return rgb

clear_rgb = create_rgb(clear_path)
cloudy_rgb = create_rgb(cloudy_path)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(clear_rgb)
plt.title("Clear Sentinel-2 Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cloudy_rgb)
plt.title("Cloudy Sentinel-2 Image")
plt.axis("off")

plt.tight_layout()
plt.savefig("p100_rgb_comparison.png", dpi=150)
plt.show()

print("Visualization saved successfully.")
