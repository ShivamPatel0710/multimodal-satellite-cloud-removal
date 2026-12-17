# Generative AI-Based Multimodal Satellite Cloud Removal and Reconstruction Using Sentinel-1 SAR and Sentinel-2 Optical Imagery

A reproducible, end-to-end multimodal remote-sensing deep learning system that reconstructs cloud-free 13-band Sentinel-2 optical imagery by fusing cloudy Sentinel-2 multispectral observations with cloud-penetrating Sentinel-1 Synthetic Aperture Radar (SAR) imagery on the **SEN12MS-CR** dataset.

---

## 1. Project Introduction & Research Objective

Optical Earth observation satellites such as **Sentinel-2** are frequently obstructed by clouds and haze, limiting continuous environmental, agricultural, and urban monitoring. **Sentinel-1 SAR** operates in the C-band microwave spectrum, penetrating cloud cover to capture surface geometry, roughness, and dielectric properties regardless of weather or illumination.

**Objective:** Reconstruct all **13 Sentinel-2 TOA spectral bands** (`256 x 256` pixels) from:
1. Cloudy Sentinel-2 optical imagery (`13` bands, `uint16`).
2. Co-registered Sentinel-1 SAR imagery (`2` bands: `VV` and `VH` backscatter in dB, `float32`).

The clear Sentinel-2 reference image is strictly reserved as the training target and held-out test reference—never used as a model input.

---

## 2. Problem Statement

Given an aligned pair $(X_{\text{cloudy}} \in \mathbb{R}^{13 \times H \times W},\; X_{\text{SAR}} \in \mathbb{R}^{2 \times H \times W})$, learn a multimodal mapping $f_\theta(X_{\text{cloudy}}, X_{\text{SAR}}) \rightarrow \hat{Y}_{\text{clear}} \in \mathbb{R}^{13 \times H \times W}$ that removes cloud cover while preserving multispectral fidelity across all 13 bands. We benchmark a **Single-Branch Baseline U-Net** (optical only) against a **Multimodal Dual-Branch U-Net** (optical + SAR fusion) on identical geographically disjoint test ROIs.

---

## 3. Dataset Description (SEN12MS-CR `ROIs1158_spring`)

- **Raw Archives:** `datasets/raw/SEN12MSCR/spring/`
  - `ROIs1158_spring_s1.tar.gz` (`12.32 GB` compressed, `29,117` TIFFs)
  - `ROIs1158_spring_s2.tar.gz` (`32.55 GB` compressed, `29,117` TIFFs)
  - `ROIs1158_spring_s2_cloudy.tar.gz` (`20.41 GB` compressed, `29,117` TIFFs)
- **Archive Audit:** Full read-only scan confirmed `29,117` three-way matching triplets across `41` distinct ROIs (`0` duplicates, `0` unmatched files, `0` non-TIFF metadata files, `106.79 GB` total uncompressed).
- **Storage-Aware Subset:** Because `C:\` had `~80 GB` free (`< 106.79 GB`), `8` complete geodiverse ROIs (`[1, 6, 58, 100, 109, 115, 124, 147]`) totaling **`5,144` triplets** (`15,432` TIFFs, `18.87 GB` uncompressed) were selectively extracted and validated with `rasterio` (`5,144/5,144` valid across `8` distinct UTM CRS zones, leaving `~60.9 GB` free).

---

## 4. Sentinel-1 & Sentinel-2 Band Specifications

- **Sentinel-1 SAR (`2` channels, `float32`, dB scale):**
  - Channel 1: **VV** (Vertical transmit / Vertical receive)
  - Channel 2: **VH** (Vertical transmit / Horizontal receive)
- **Sentinel-2 Optical (`13` channels, `uint16`, TOA reflectance scaled by `10,000`):**
  - `1: B1` (Coastal aerosol), `2: B2` (Blue), `3: B3` (Green), `4: B4` (Red), `5: B5` (Red edge 1), `6: B6` (Red edge 2), `7: B7` (Red edge 3), `8: B8` (NIR), `9: B8A` (Narrow NIR), `10: B9` (Water vapour), `11: B10` (Cirrus), `12: B11` (SWIR 1), `13: B12` (SWIR 2).
  - All 13 bands are preserved end-to-end; RGB (`B4, B3, B2`) is used solely for visualization.

---

## 5. Data Preprocessing & Normalization

Implemented in [normalization.py](file:///C:/Satellite_AI_Project/src/preprocessing/normalization.py) and verified via [data_quality_audit.py](file:///C:/Satellite_AI_Project/src/preprocessing/data_quality_audit.py):
1. **Sentinel-2:** `NaN`/`Inf` sanitized, clipped to `[0, 10000]` DN, scaled to physical TOA reflectance `[0.0, 1.0]`, and standardized per channel using mean/std computed **strictly from the 3,599 training triplets** (`datasets/processed/splits/normalization_stats.json`).
2. **Sentinel-1 SAR:** Non-finite pixels replaced safely; clipped to `VV in [-25.0, 0.0]` dB and `VH in [-32.5, 0.0]` dB, followed by training-split-only z-score standardization.
3. **Exact Invertibility:** Model predictions are inverse-normalized back to physical TOA reflectance `[0.0, 1.0]` (and `uint16` DN `[0, 10000]` for GeoTIFF export).

---

## 6. Dataset Splitting (Zero Geographical Leakage)

Implemented in [splits.py](file:///C:/Satellite_AI_Project/src/data/splits.py) at the **complete ROI level** (`seed=42`, `0` shared ROIs across splits):
- **Train:** `6` ROIs (`[1, 6, 58, 109, 124, 147]`) — **`3,599` triplets (`69.97%`)**
- **Validation:** `1` ROI (`[115]`) — **`781` triplets (`15.18%`)**
- **Test (Held-Out):** `1` ROI (`[100]`) — **`764` triplets (`14.85%`)**

---

## 7. Model Architectures

![Model Architectures](outputs/visualizations/architecture_diagram.png)

1. **Baseline U-Net** ([unet_baseline.py](file:///C:/Satellite_AI_Project/models/unet_baseline.py), `6,230,349` trainable parameters): 5-scale encoder-decoder (`32 -> 64 -> 128 -> 256 -> 384`) mapping `13`-band cloudy Sentinel-2 directly to `13`-band clear Sentinel-2.
2. **Multimodal Dual-Branch U-Net** ([multimodal_unet.py](file:///C:/Satellite_AI_Project/models/multimodal_unet.py), `14,993,509` trainable parameters): Parallel residual optical encoder (`32->64->128->256->384`) and SAR encoder (`16->32->64->128->192`), fused at every resolution level (`256`, `128`, `64`, `32`, `16`) via `MultimodalFusionBlock` (concatenation + 3x3 projection + Squeeze-and-Excitation channel attention + residual refinement) before skip-connected decoding to 13 bands.

---

## 8. Training Procedure

Implemented in [trainer.py](file:///C:/Satellite_AI_Project/src/training/trainer.py) with configurations [baseline.yaml](file:///C:/Satellite_AI_Project/configs/baseline.yaml) and [multimodal.yaml](file:///C:/Satellite_AI_Project/configs/multimodal.yaml):
- **Hardware:** NVIDIA GeForce GTX 1650 (`4,096 MB` VRAM, Compute Capability `7.5`).
- **Precision Note:** FP16 `autocast` produced `NaN` activations during the forward pass on this Turing TU117 GPU (which lacks Tensor Cores); therefore both models were trained in **FP32** (`use_amp: false`), which proved both numerically stable and faster per step (`~1.31 GB` peak VRAM for Baseline, `~2.38 GB` for Multimodal).
- **Optimization:** `AdamW` (`lr=5e-4 -> 1e-6` with `CosineAnnealingLR`, `weight_decay=1e-4`), `batch_size=4`, `grad_accum_steps=2` (effective batch `8`), gradient clipping (`1.0`), `8` epochs, 90°/flip spatial augmentation on training set only.
- **Composite Loss** ([losses.py](file:///C:/Satellite_AI_Project/src/training/losses.py)): `1.0 * L1(norm) + 0.25 * MSE(norm) + 0.10 * SAM_rad(reflectance)`.
- **Checkpointing:** Resumable `--resume` support verified (`baseline_unet_v1` best Epoch 7, `val_loss=0.4259`; `multimodal_unet_v1` best Epoch 5, `val_loss=0.4140`).

---

## 9. Evaluation Metrics & Results

Evaluated on all **`764` held-out test triplets** (unseen ROI `100`) in physical TOA reflectance `[0.0, 1.0]` (`data_range = 1.0`). Cloud vs. clear region metrics use algorithmically generated cloud masks (`src/preprocessing/cloud_mask.py`) and are marked as generated.

| Model / Input | Full PSNR (dB) ↑ | Full SSIM ↑ | Full SAM (°) ↓ | Full MAE ↓ | Full RMSE ↓ | Cloud-Region PSNR ↑ | Cloud-Region SAM (°) ↓ | Cloud-Region MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cloudy S2 Input | 23.478 ± 6.446 | 0.7866 ± 0.1179 | 8.701 ± 2.328 | 0.06024 | 0.08980 | 17.914 | 9.394 | 0.12165 |
| Baseline U-Net | 27.748 ± 1.670 | **0.8550 ± 0.0271** | 12.415 ± 4.608 | 0.03113 | 0.04182 | 25.696 | 12.530 | 0.03931 |
| **Multimodal U-Net** | **28.237 ± 1.222** | 0.8530 ± 0.0365 | **9.617 ± 1.849** | **0.02872** | **0.03912** | **26.705** | **9.824** | **0.03473** |

See [evaluation_report.md](file:///C:/Satellite_AI_Project/reports/evaluation_report.md) for the complete 13-band breakdown and [final_project_report.md](file:///C:/Satellite_AI_Project/reports/final_project_report.md) for detailed scientific analysis.

---

## 10. Visualizations

All generated figures are saved in `outputs/visualizations/`:
- `training_curves.png`
- `metric_comparison_bars.png`
- `per_band_metrics.png`
- `architecture_diagram.png`
- `reconstruction_panel_roi100_p{341,359,470,757}.png`
- `spectral_signature_roi100_p{341,359,470,757}.png`

---

## 11. Inference Instructions

Run standalone reconstruction on any aligned cloudy Sentinel-2 + Sentinel-1 SAR GeoTIFF pair (no clear reference needed):

```powershell
C:\Users\Lenovo\miniforge3\envs\satellite-ai\python.exe -m src.inference.predict `
  --cloudy-s2 datasets\processed\ROIs1158_spring_s2_cloudy\s2_cloudy_100\ROIs1158_spring_s2_cloudy_100_p552.tif `
  --sar datasets\processed\ROIs1158_spring_s1\s1_100\ROIs1158_spring_s1_100_p552.tif `
  --checkpoint checkpoints\multimodal_unet_v1\best_checkpoint.pt `
  --norm-config datasets\processed\splits\normalization_stats.json `
  --output outputs\predictions\roi100_p552_multimodal_reconstructed.tif
```

The output GeoTIFF preserves `256 x 256` dimensions, `13` Sentinel-2 bands (`uint16` or `--dtype float32`), original CRS, and affine geotransform.

---

## 12. Environment Setup & Reproduction Commands

Verified Python environment: `C:\Users\Lenovo\miniforge3\envs\satellite-ai\python.exe` (Python `3.11.18`, PyTorch `2.11.0+cu128`, CUDA on GTX 1650). Dependencies are recorded in [requirements.txt](file:///C:/Satellite_AI_Project/requirements.txt).

```powershell
# Run automated unit tests
C:\Users\Lenovo\miniforge3\envs\satellite-ai\python.exe -m unittest discover -s tests -v

# Reproduce data preparation (skips already indexed/extracted/validated files)
C:\Users\Lenovo\miniforge3\envs\satellite-ai\python.exe run_project.py --stage all-data

# Reproduce model training, evaluation, and visualizations
C:\Users\Lenovo\miniforge3\envs\satellite-ai\python.exe run_project.py --stage all-experiments
```

---

## 13. Limitations & Future Improvements

- **Subset Coverage:** `5,144` of `29,117` spring triplets (`8` of `41` ROIs) were extracted due to the `80.23 GB` free-space limit on `C:\`.
- **Temporal Mismatch Floor:** Cloudy S2, SAR, and clear reference S2 are acquired on different dates within Spring 2018 (empirical clear-sky MAE floor `= 0.03848` reflectance).
- **No Ground-Truth Cloud Masks:** Stratified cloud/clear evaluation relies on generated heuristic masks.
- **Dense Cloud Color Artifacts:** Under large opaque cloud cores, Multimodal U-Net recovers underlying SAR road/building geometry clearly better than Baseline, though minor localized hue shifts can occur where optical priors are absent.
- **Future Work:** Train on all 41 ROIs / multi-season SEN12MS-CR with larger external storage, add cloud-mask-weighted perceptual/GAN or diffusion refinement to suppress dense-core hue shifts, and explore multi-temporal optical-SAR fusion.
