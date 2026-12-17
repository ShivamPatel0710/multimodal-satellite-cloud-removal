
import torch
import cv2
import numpy as np
import matplotlib
import rasterio

print("=" * 40)
print("SATELLITE AI PROJECT")
print("=" * 40)

print("PyTorch:", torch.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Rasterio:", rasterio.__version__)

print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    device = torch.device("cuda")

    # Small GPU test
    a = torch.randn(512, 512, device=device)
    b = torch.randn(512, 512, device=device)

    result = torch.matmul(a, b)

    print("GPU Test: SUCCESS")
    print("Result shape:", result.shape)
else:
    print("Running on CPU")

print("=" * 40)
print("ENVIRONMENT CHECK COMPLETE")
print("=" * 40)
