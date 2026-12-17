# Model Evaluation Report

**Held-Out Test Samples:** 764 (ROI-disjoint test split)
**Evaluation Space:** Physical TOA Reflectance `[0.0, 1.0]` (DN `[0, 10000]` divided by `10000.0`, `data_range = 1.0`).

> [!NOTE]
> Because SEN12MS-CR does not ship ground-truth cloud masks, the cloud-region and clear-region metrics below use **algorithmically generated heuristic cloud masks** (`src/preprocessing/cloud_mask.py`) computed from the cloudy Sentinel-2 input.

## 1. Aggregate Full-Image Reconstruction Metrics

| Model / Input | PSNR (dB) ↑ | SSIM ↑ | SAM (°) ↓ | MAE (refl) ↓ | RMSE (refl) ↓ |
|---|---:|---:|---:|---:|---:|
| `cloudy_input` | 23.478 ± 6.446 | 0.7866 ± 0.1179 | 8.701 ± 2.328 | 0.06024 | 0.08980 |
| `baseline_unet` | 27.748 ± 1.670 | 0.8550 ± 0.0271 | 12.415 ± 4.608 | 0.03113 | 0.04182 |
| `multimodal_unet` | 28.237 ± 1.222 | 0.8530 ± 0.0365 | 9.617 ± 1.849 | 0.02872 | 0.03912 |

## 2. Generated Cloud-Mask Stratified Metrics (Cloud Region vs. Clear Region)

| Model / Input | Cloud PSNR ↑ | Cloud SAM (°) ↓ | Cloud MAE ↓ | Clear PSNR ↑ | Clear SAM (°) ↓ | Clear MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `cloudy_input` | 17.914 | 9.394 | 0.12165 | 28.056 | 8.001 | 0.02891 |
| `baseline_unet` | 25.696 | 12.530 | 0.03931 | 28.367 | 12.164 | 0.02955 |
| `multimodal_unet` | 26.705 | 9.824 | 0.03473 | 28.550 | 9.605 | 0.02808 |

## 3. Per-Band Comparison (All 13 Sentinel-2 Spectral Bands)

| Band | Cloudy PSNR | Baseline PSNR | Multimodal PSNR | Cloudy SSIM | Baseline SSIM | Multimodal SSIM | Multimodal MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 (B1) | 28.40 | 31.13 | 31.62 | 0.8989 | 0.9623 | 0.9654 | 0.02842 |
| 2 (B2) | 27.02 | 30.26 | 30.92 | 0.8520 | 0.9227 | 0.9239 | 0.02804 |
| 3 (B3) | 26.70 | 31.88 | 32.52 | 0.8392 | 0.9235 | 0.9177 | 0.02212 |
| 4 (B4) | 24.78 | 30.15 | 31.10 | 0.7857 | 0.8626 | 0.8666 | 0.02309 |
| 5 (B5) | 25.20 | 32.04 | 31.97 | 0.8230 | 0.9124 | 0.8977 | 0.02128 |
| 6 (B6) | 22.18 | 28.59 | 28.80 | 0.7372 | 0.8354 | 0.8359 | 0.03037 |
| 7 (B7) | 20.72 | 26.04 | 26.02 | 0.6917 | 0.7897 | 0.7769 | 0.04294 |
| 8 (B8) | 21.25 | 25.97 | 26.05 | 0.6560 | 0.7348 | 0.7200 | 0.04215 |
| 9 (B8A) | 20.41 | 23.90 | 24.79 | 0.6792 | 0.7460 | 0.7205 | 0.05002 |
| 10 (B9) | 28.75 | 33.14 | 34.97 | 0.8456 | 0.9049 | 0.8790 | 0.01633 |
| 11 (B10) | 58.97 | 66.24 | 62.32 | 0.9131 | 0.9977 | 0.9940 | 0.00070 |
| 12 (B11) | 23.77 | 25.66 | 27.52 | 0.7562 | 0.7634 | 0.8122 | 0.03818 |
| 13 (B12) | 25.02 | 27.83 | 28.66 | 0.7480 | 0.7592 | 0.7796 | 0.02968 |

## 4. Note on Normalization & Dynamic Range

PSNR and SSIM are computed in `[0.0, 1.0]` TOA reflectance (`data_range = 1.0`) after exact inverse normalization of model outputs. Because `PSNR = 10 * log10(1.0^2 / MSE)` and `MAE_DN = 10000 * MAE_refl`, PSNR is scale-invariant as long as `data_range` matches the signal scaling.
