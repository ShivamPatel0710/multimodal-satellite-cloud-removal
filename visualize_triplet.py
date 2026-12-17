
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

root = Path(r"C:\Satellite_AI_Project\datasets\processed")

sar_path = root / "ROIs1158_spring_s1/s1_1/ROIs1158_spring_s1_1_p100.tif"
clear_path = root / "ROIs1158_spring_s2/s2_1/ROIs1158_spring_s2_1_p100.tif"
cloudy_path = root / "ROIs1158_spring_s2_cloudy/s2_cloudy_1/ROIs1158_spring_s2_cloudy_1_p100.tif"


def rgb_stretch(image):
    # Sentinel-2 RGB: B4, B3, B2
    rgb = np.stack([image[3], image[2], image[1]], axis=-1)

    low = np.percentile(rgb, 2)
    high = np.percentile(rgb, 98)

    rgb = (rgb - low) / (high - low + 1e-8)
    return np.clip(rgb, 0, 1)


with rasterio.open(sar_path) as src:
    sar = src.read()

with rasterio.open(clear_path) as src:
    clear = src.read()

with rasterio.open(cloudy_path) as src:
    cloudy = src.read()

fig, axes = plt.subplots(1, 4, figsize=(18, 5))

axes[0].imshow(rgb_stretch(cloudy))
axes[0].set_title("Cloudy Sentinel-2")

axes[1].imshow(sar[0], cmap="gray", vmin=-25, vmax=0)
axes[1].set_title("SAR Band 1 (VV)")

axes[2].imshow(sar[1], cmap="gray", vmin=-32.5, vmax=0)
axes[2].set_title("SAR Band 2 (VH)")

axes[3].imshow(rgb_stretch(clear))
axes[3].set_title("Clear Sentinel-2 Reference")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

output = root / "p100_triplet_visualization.png"
plt.savefig(output, dpi=150, bbox_inches="tight")

print("Visualization saved at:", output)

plt.show()
