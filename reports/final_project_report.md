# Generative AI-Based Multimodal Satellite Cloud Removal and Reconstruction Using Sentinel-1 SAR and Sentinel-2 Optical Imagery

**Final Technical & Research Report**  
**Workspace:** `C:\Satellite_AI_Project`  
**Date:** 2026-12-17  

---

## Abstract

Cloud contamination severely degrades optical satellite observations such as Sentinel-2 multispectral imagery, creating spatial and temporal gaps in downstream Earth observation workflows. Because C-band Synthetic Aperture Radar (SAR) from Sentinel-1 penetrates clouds and operates independently of solar illumination, fusing SAR backscatter with cloudy optical data enables structural and spectral reconstruction beneath cloud cover. In this project, we design, implement, train, and rigorously evaluate an end-to-end multimodal reconstruction system on the **SEN12MS-CR (`ROIs1158_spring`)** dataset using hardware-constrained GPU execution (`NVIDIA GeForce GTX 1650`, `4,096 MB` VRAM) and storage-aware dataset preparation (`80.23 GB` initial free disk space vs. `106.79 GB` full archive size).

Following a full read-only audit of all `29,117` triplets across `41` Regions of Interest (ROIs), we selectively extracted and `rasterio`-validated a geographically diverse, complete-ROI subset of **`5,144` triplets** across `8` ROIs spanning `8` UTM CRS zones, partitioned with **zero ROI leakage** into training (`3,599` triplets, `6` ROIs), validation (`781` triplets, `1` ROI), and held-out test (`764` triplets, `1` ROI) sets. Comparing a 13-band **Single-Branch Baseline U-Net** (`6.23M` parameters) against our **Multimodal Dual-Branch U-Net with multi-scale Squeeze-and-Excitation fusion** (`14.99M` parameters) on all `764` unseen test triplets demonstrates that SAR fusion improves full-image PSNR from `23.478 dB` (cloudy input) and `27.748 dB` (baseline) to **`28.237 dB`**, raises cloud-masked region PSNR from `17.914 dB` (cloudy) and `25.696 dB` (baseline) to **`26.705 dB`** (`+1.01 dB` over baseline), reduces cloud-region MAE by **`11.7%`** (`0.03473` vs. `0.03931`), and recovers **`2.80°`** of multispectral angular accuracy (`SAM = 9.617°` vs. `12.415°` baseline). All code, configs, checkpoints, GeoTIFF inference tools, and unit tests are reproducible.

---

## 1. Introduction & Motivation

Multispectral Sentinel-2 imagery provides 13 spectral bands spanning coastal aerosol, visible RGB, red-edge, near-infrared (NIR), water vapor, cirrus, and shortwave infrared (SWIR) wavelengths at 10–60 m native resolution (resampled to 10 m / `256 x 256` patches in SEN12MS-CR). However, global cloud cover obscures a large fraction of optical acquisitions at any given time—in our 500-patch survey of `ROIs1158_spring`, cloudy Sentinel-2 inputs exhibited a mean heuristic cloud fraction of **`51.92%`**.

Purely optical inpainting approaches can interpolate thin haze or small cloud gaps from surrounding clear pixels, but fail when thick clouds obscure large contiguous urban or agricultural structures. Sentinel-1 SAR provides complementary all-weather C-band backscatter (`VV` and `VH` polarizations) sensitive to surface geometry, buildings, roads, water bodies, and vegetation structure. Fusing SAR structural cues with cloudy optical spectral context allows neural networks to reconstruct plausible multispectral imagery underneath opaque clouds.

---

## 2. Literature and Dataset Background

This work builds on the **SEN12MS-CR** benchmark curated by Ebel, Meraner, Schmitt, and Zhu (Technical University of Munich; [SEN12MS-CR Project Page](https://patricktum.github.io/cloud_removal/sen12mscr/)). Key domain conventions verified for this dataset:
- **Modality Pairing:** Each sample triplet comprises co-registered `256 x 256` patches of Sentinel-1 GRD backscatter (`VV`, `VH` in dB scale), cloudy Sentinel-2 Level-1C TOA reflectance (`13` bands scaled by `10,000` as `uint16`), and a nearby cloud-free Sentinel-2 reference acquisition from the same meteorological season (Spring 2018).
- **Channel Conventions:** Per official SEN12MS-CR documentation, Sentinel-1 Band 1 is **VV** and Band 2 is **VH**. Sentinel-2 channels 1–13 correspond to `B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B10, B11, B12`.

---

## 3. Problem Formulation

Let $X_{\text{opt}} \in \mathbb{R}^{13 \times 256 \times 256}$ be the normalized cloudy Sentinel-2 input, $X_{\text{sar}} \in \mathbb{R}^{2 \times 256 \times 256}$ be the normalized Sentinel-1 SAR input, and $Y \in \mathbb{R}^{13 \times 256 \times 256}$ be the clear Sentinel-2 reference target.

- **Baseline Model:** $\hat{Y}_{\text{base}} = f_{\text{base}}(X_{\text{opt}})$
- **Proposed Multimodal Model:** $\hat{Y}_{\text{multi}} = f_{\text{multi}}(X_{\text{opt}}, X_{\text{sar}})$

Training minimizes a composite spatial-and-spectral objective:
$$\mathcal{L}(\hat{Y}, Y) = \lambda_1 \| \hat{Y} - Y \|_1 + \lambda_2 \| \hat{Y} - Y \|_2^2 + \lambda_3 \, \text{SAM}\big(\phi^{-1}(\hat{Y}),\, \phi^{-1}(Y)\big)$$
where $\lambda_1 = 1.0$, $\lambda_2 = 0.25$, $\lambda_3 = 0.10$, and $\phi^{-1}(\cdot)$ maps standardized predictions back to physical TOA reflectance so spectral angle is evaluated on physically meaningful reflectance vectors rather than z-scored channels.

---

## 4. Methodology & Dataset Details

### 4.1 Archive Indexing & Storage-Aware Subset Selection

A parallel read-only scan (`src/data/archive_index.py`) of the three raw archives in `datasets/raw/SEN12MSCR/spring/` (`65.28 GB` compressed) verified:
- `ROIs1158_spring_s1.tar.gz`: `29,117` TIFFs, `0` non-TIFF files, `0` parse errors.
- `ROIs1158_spring_s2.tar.gz`: `29,117` TIFFs, `0` non-TIFF files, `0` parse errors.
- `ROIs1158_spring_s2_cloudy.tar.gz`: `29,117` TIFFs, `0` non-TIFF files, `0` parse errors.
- Total matched triplets: **`29,117`** across **`41` distinct ROIs** (`297`–`850` patches/ROI; `106.79 GB` uncompressed).

Because `C:\` had only `79.90 GB` free before extraction, extracting all `106.79 GB` while preserving the raw archives was impossible. Using `src/data/subset_selector.py` (`seed=42`), we selected **`8` complete, evenly stratified ROIs** (`[1, 6, 58, 100, 109, 115, 124, 147]`, pinning ROI `1` to reuse the `10` pre-extracted triplets `p100`–`p109`), yielding **`5,144` triplets (`18.87 GB`)** and retaining **`60.95 GB` free** on `C:\`.

### 4.2 Automated GeoTIFF Validation & ROI-Level Splitting

`src/data/manifest_validator.py` read every extracted TIFF (`15,432` files) via `rasterio`:
- **`5,144 / 5,144` valid** (`0` corrupted, `0` missing, `0` dimension/band/CRS/transform mismatches).
- Observed `8` distinct UTM CRS zones (`EPSG:32737`: 784, `EPSG:32652`: 781, `EPSG:32650`: 764, `EPSG:32628`: 700, `EPSG:32649`: 695, `EPSG:32634`: 669, `EPSG:32632`: 435, `EPSG:32615`: 316), confirming global geographic diversity.

`src/data/splits.py` assigned complete ROIs (zero spatial overlap across splits):
- **Train (`69.97%`):** `6` ROIs (`[1, 6, 58, 109, 124, 147]`), `3,599` triplets
- **Validation (`15.18%`):** `1` ROI (`[115]`), `781` triplets
- **Test (`14.85%`):** `1` ROI (`[100]`), `764` triplets

### 4.3 Data Quality & Preprocessing

Full details are documented in [data_quality_report.md](file:///C:/Satellite_AI_Project/reports/data_quality_report.md):
- **Metadata & Temporal Floor:** GeoTIFF tags contain no acquisition timestamps (`AREA_OR_POINT=Area` only). Across a 500-patch survey, cloudless pixels exhibited a mean absolute reflectance difference of **`0.03848`** between cloudy and clear acquisitions due to Spring 2018 temporal/phenological differences.
- **Sentinel-2 Band 10 (Cirrus, 1375 nm):** Survey mean DN is `19.19` in clear images vs. `172.43` in cloudy images. All 13 bands are preserved via training-split-only z-score standardization after clipping `[0, 10000]` DN to `[0.0, 1.0]` TOA reflectance (`0.075%` of cloudy pixels exceeded `10,000` DN).
- **Sentinel-1 SAR:** Clipped to `VV in [-25.0, 0.0]` dB (`train mean = -10.259 dB`, `std = 3.626 dB`) and `VH in [-32.5, 0.0]` dB (`train mean = -16.718 dB`, `std = 3.901 dB`), then standardized using training statistics only.
- **Generated Cloud Masks:** Because SEN12MS-CR does not provide ground-truth cloud masks, `src/preprocessing/cloud_mask.py` generates physical TOA + morphological masks strictly for stratified evaluation (`51.92%` mean cloud cover on cloudy S2 vs. `0.49%` on clear reference).

---

## 5. Model Architectures

![Model Architectures](../outputs/visualizations/architecture_diagram.png)

### 5.1 Baseline U-Net (`models/unet_baseline.py`)
A standard 5-level encoder-decoder U-Net (`32 -> 64 -> 128 -> 256 -> 384` channels, `6,230,349` parameters) using `3x3` Conv-BatchNorm-GELU blocks, `2x2` MaxPool downsampling, bilinear upsampling with skip concatenations, and a `1x1` linear output projection to 13 channels.

### 5.2 Proposed Multimodal Dual-Branch U-Net (`models/multimodal_unet.py`)
A dual-encoder architecture (`14,993,509` parameters) tailored for GTX 1650 memory limits:
- **Optical Encoder:** Residual `DoubleConv` hierarchy (`32 -> 64 -> 128 -> 256 -> 384`) extracting multispectral and cloud-context representations from the 13-band cloudy input.
- **SAR Encoder:** Residual `DoubleConv` hierarchy (`16 -> 32 -> 64 -> 128 -> 192`) extracting radar structural cues from `VV` and `VH`.
- **Multi-Scale SE Fusion (`MultimodalFusionBlock`):** At all 5 spatial resolutions (`256, 128, 64, 32, 16`), optical and SAR feature maps are concatenated, projected via `3x3` Conv-BN-GELU, dynamically reweighted by Squeeze-and-Excitation `ChannelAttention`, and refined with a residual `DoubleConv` block before entering the U-Net decoder skip connections.

---

## 6. Training Details & Hardware Engineering

Both models were trained with identical split files, normalization stats, optimizer (`AdamW`, `lr=5e-4 -> 1e-6`, `CosineAnnealingLR`, `weight_decay=1e-4`), effective batch size (`batch=4, grad_accum=2`), random 90° rotation + flip augmentations, and `8` epochs:

- **Engineering Fixes Discovered & Resolved During Execution:**
  1. **FP16 Instability on Turing TU117:** `torch.amp.autocast('cuda')` produced `NaN` activations during the forward pass on the GTX 1650 (which lacks Tensor Cores). Training in **FP32** (`use_amp: false`) completely eliminated `NaN`s and ran ~2x faster per step (`~437–630 ms/step`).
  2. **Windows I/O & OpenBLAS Bottleneck:** Per-sample `rasterio.open` incurred `91.2 ms` per GeoTIFF (`~15 min/epoch`), and multi-worker `DataLoader` triggered OpenBLAS virtual memory exhaustion on Windows. Switching dataset array loading to `tifffile.imread` (`3.8 ms`, verified bit-for-bit identical to `rasterio`) with `num_workers=0` reduced epoch time to `~5.8–8.5 min/epoch` with zero crashes.

| Model | Params | Best Epoch | Best Val Loss | Best Val L1 | Best Val SAM (rad) | Peak VRAM | Training Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline U-Net | 6,230,349 | 7 / 8 | 0.4259 | 0.3437 | 0.2356 | 1,311.7 MB | 3,202.5 s (~53.4 min total) |
| Multimodal U-Net | 14,993,509 | 5 / 8 | **0.4140** | **0.3332** | **0.2191** | 2,381.1 MB | 3,490.1 s (~58.2 min total) |

![Training Curves](../outputs/visualizations/training_curves.png)

---

## 7. Quantitative Evaluation & Experimental Results

Evaluated on all **`764` held-out test triplets** (unseen ROI `100`) in `[0.0, 1.0]` TOA reflectance (`data_range = 1.0`):

### 7.1 Aggregate & Cloud-Stratified Comparison

| Metric | Cloudy S2 Input | Baseline U-Net | Multimodal U-Net | Multimodal vs. Baseline |
|---|---:|---:|---:|---:|
| **Full PSNR (dB) ↑** | 23.478 ± 6.446 | 27.748 ± 1.670 | **28.237 ± 1.222** | **+0.489 dB** |
| **Full SSIM ↑** | 0.7866 ± 0.1179 | **0.8550 ± 0.0271** | 0.8530 ± 0.0365 | -0.0020 |
| **Full SAM (°) ↓** | 8.701 ± 2.328 | 12.415 ± 4.608 | **9.617 ± 1.849** | **-2.798°** (better) |
| **Full MAE (refl) ↓** | 0.06024 ± 0.06237 | 0.03113 ± 0.00704 | **0.02872 ± 0.00472** | **-7.7%** |
| **Full RMSE (refl) ↓** | 0.08980 ± 0.08040 | 0.04182 ± 0.00962 | **0.03912 ± 0.00538** | **-6.5%** |
| **Cloud-Region PSNR (dB) ↑*** | 17.914 ± 5.952 | 25.696 ± 2.403 | **26.705 ± 2.455** | **+1.009 dB** |
| **Cloud-Region SAM (°) ↓*** | 9.394 ± 3.219 | 12.530 ± 4.224 | **9.824 ± 2.483** | **-2.706°** (better) |
| **Cloud-Region MAE (refl) ↓*** | 0.12165 ± 0.07949 | 0.03931 ± 0.01203 | **0.03473 ± 0.01110** | **-11.7%** |
| **Clear-Region PSNR (dB) ↑*** | 28.056 ± 2.774 | 28.367 ± 1.516 | **28.550 ± 1.232** | **+0.183 dB** |

*\*Cloud-region and clear-region partitions use generated heuristic cloud masks (`src/preprocessing/cloud_mask.py`), not dataset ground-truth masks.*

![Metric Comparison Bars](../outputs/visualizations/metric_comparison_bars.png)

### 7.2 Per-Band Analysis (All 13 Sentinel-2 Bands)

![Per-Band Metrics](../outputs/visualizations/per_band_metrics.png)

- Multimodal U-Net improves PSNR over Baseline across **10 of 13 bands**, with strongest gains in visible/SWIR/water-vapor channels: **B11 (+1.86 dB)**, **B9 (+1.83 dB)**, **B4 (+0.95 dB)**, **B12 (+0.83 dB)**, **B8A (+0.89 dB)**, **B2 (+0.66 dB)**, and **B3 (+0.64 dB)**.
- Notice that `cloudy_input` exhibits `8.701°` full-image SAM vs. `9.617°` (Multimodal) and `12.415°` (Baseline): in cloudless regions (~48% of pixels) `cloudy_input` has `8.001°` SAM, while white clouds elevate all visible bands nearly proportionally. Single-branch Baseline U-Net introduces larger inter-band distortions (`12.415°`), whereas SAR fusion in Multimodal U-Net substantially restores spectral balance (`9.617°`).
- **Band 10 (Cirrus):** Raw values are tiny (`~0.001–0.003` reflectance), yielding `62.3–66.2 dB` PSNR against `data_range=1.0` and `0.00070` MAE (~7 DN).

---

## 8. Visual Analysis

Representative test panels (`outputs/visualizations/`) provide clear qualitative evidence:

![Reconstruction Panel ROI 100 p359](../outputs/visualizations/reconstruction_panel_roi100_p359.png)

![Spectral Signature ROI 100 p359](../outputs/visualizations/spectral_signature_roi100_p359.png)

- **Structural Recovery Under Thick Clouds (`p359`, 56.0% cloud cover):** Baseline U-Net collapses the dense upper-left cloud into an unstructured dark smear (`26.07 dB`, `13.39°` SAM). By contrast, Multimodal U-Net leverages SAR VV/VH backscatter to reconstruct the diagonal highway, urban road grid, and building blocks beneath the cloud (`27.14 dB`, `10.34°` SAM) and matches the Clear S2 Reference 13-band spectral curve closely across `B1`–`B5` and `B9`–`B12`.
- **Failure / Artifact Observation (`p470`, 29.6% cloud cover):** While Multimodal U-Net recovers the concealed road geometry in `p470`, it introduces a localized blue/green hue shift inside the thickest cloud core (`27.85 dB` vs. `28.30 dB` Baseline), demonstrating that SAR provides geometry but cannot uniquely disambiguate surface albedo/hue when large cloud patches lack nearby color cues.

---

## 9. Limitations & Conclusion

### Limitations
1. **Subset Size:** `5,144` triplets (`8` ROIs) out of `29,117` (`41` ROIs) were extracted due to the `80.23 GB` free-space limit on `C:\`.
2. **Non-Coincident Acquisition Dates:** Clear reference and cloudy inputs have an empirical clear-sky reflectance MAE floor of `0.03848` due to Spring 2018 temporal separation.
3. **Training Horizon & Hardware:** Training was capped at `8` epochs per model in FP32 (`~55 min` each) on a 4 GB GTX 1650; longer training or conditional diffusion/GAN refinement was constrained by runtime.
4. **Generated Cloud Masks:** Stratified evaluation uses heuristic TOA masks rather than ground-truth labels.

### Conclusion
This project delivers a complete, tested, and reproducible multimodal satellite cloud-removal pipeline. Experimental evidence on `764` geographically unseen test triplets confirms that **fusing Sentinel-1 SAR with cloudy Sentinel-2 imagery improves cloud-region reconstruction PSNR (+1.01 dB), lowers cloud-region MAE (-11.7%), and cuts spectral angle distortion (-2.80° SAM)** relative to an optical-only U-Net baseline, while preserving all 13 spectral bands and full GeoTIFF spatial metadata at inference.

---

## 10. Future Scope

1. Extract and train across all `41` ROIs (and all 4 seasons of SEN12MS-CR) when expanded storage is available.
2. Add conditional adversarial or denoising diffusion heads and cloud-mask-weighted perceptual losses to eliminate localized hue shifts under dense cloud cores.
3. Extend to multi-temporal cloudy Sentinel-2 sequences paired with Sentinel-1 SAR.

---

## 11. References

1. P. Ebel, A. Meraner, M. Schmitt, and X. X. Zhu, "Multisensor Data Fusion for Cloud Removal in Global and All-Season Sentinel-2 Imagery," *IEEE Transactions on Geoscience and Remote Sensing (TGRS)*, 2020. Official dataset portal: https://patricktum.github.io/cloud_removal/sen12mscr/
2. A. Meraner, P. Ebel, X. X. Zhu, and M. Schmitt, "Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion," *ISPRS Journal of Photogrammetry and Remote Sensing*, vol. 166, pp. 333–346, 2020.
3. O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," *MICCAI*, 2015.
4. J. Hu, L. Shen, and G. Sun, "Squeeze-and-Excitation Networks," *CVPR*, 2018.
