# Data Quality & Scientific Validation Report

## 1. Dataset Provenance & Metadata Investigation

- **Dataset:** SEN12MS-CR (`ROIs1158_spring` subset — Spring 2018 meteorological season).
- **GeoTIFF Header Inspection:** Automated `rasterio` and tag inspection across extracted TIFFs confirms no embedded acquisition timestamps, sensor orbit numbers, or cloud-cover percentages inside the TIFF headers (only `AREA_OR_POINT=Area`).
- **Temporal Relationship Limitation:** Per SEN12MS-CR dataset design (Ebel et al., 2020; Meraner et al., 2020), each triplet pairs a cloudy Sentinel-2 observation, a co-registered Sentinel-1 SAR acquisition, and a separate cloud-free Sentinel-2 reference acquisition from the same Spring 2018 seasonal window rather than the exact same timestamp. Consequently, phenological/agricultural changes and illumination differences exist between input and target even in cloud-free pixels.
- **Empirical Clear-Sky Temporal Floor (Survey of 500 patches):** In pixels flagged clear in both cloudy and reference S2 (using our generated mask), mean absolute reflectance difference is **0.03848** (median **0.03874**).

## 2. Spatial Alignment & CRS Diversity

- **Validated Triplets:** 5,144 across 8 complete ROIs.
- **Dimensions & Data Types:** Every validated triplet has shape `256 x 256`, S2 `13` bands `uint16`, SAR `2` bands `float32`, with identical per-triplet CRS and affine geotransform.
- **Observed UTM CRS Zones:** `{'EPSG:32737': 784, 'EPSG:32652': 781, 'EPSG:32650': 764, 'EPSG:32628': 700, 'EPSG:32649': 695, 'EPSG:32634': 669, 'EPSG:32632': 435, 'EPSG:32615': 316}`.

## 3. Cloud Masks & Sentinel-2 Band 10 (Cirrus) Characteristics

- **Cloud Mask Availability:** No ground-truth cloud masks are included in the SEN12MS-CR archives (`0` non-TIFF files found across all 3 `.tar.gz` archives).
- **Generated Cloud Masks:** A heuristic physical TOA threshold + morphological mask (`src/preprocessing/cloud_mask.py`) was generated for stratified evaluation only and is explicitly labeled as generated.
- **Generated Cloud Fraction (Survey n=500):** Cloudy S2 mean = **51.92%** (median 48.85%); Reference S2 mean = **0.49%** (median 0.00%).
- **Pixels > 10,000 DN in Cloudy S2:** 0.075% of pixels exceed TOA reflectance 1.0 (specular/thick cloud saturation); clipped to `[0, 10000]` DN (`[0.0, 1.0]` reflectance) during normalization.
- **Band 10 (Cirrus, 1375 nm, channel index 11):** Mean DN in clear survey = **19.19**; cloudy survey = **172.43**. Because atmospheric water vapor strongly absorbs 1375 nm except over high-altitude cirrus, B10 has very small raw values (`~10–30` DN). Per-band z-score standardization preserves B10 without discarding any of the 13 bands.

## 4. Sentinel-1 SAR Polarization & Normalization Convention

- **Band Ordering:** Per SEN12MS-CR / Sentinel-1 GRD specifications, Channel 1 = **VV** and Channel 2 = **VH** sigma-nought backscatter in decibels (dB).
- **Observed Training SAR Range:** Clipping bounds set to `VV in [-25.0, 0.0]` dB and `VH in [-32.5, 0.0]` dB (consistent with Meraner et al., 2020), followed by train-only z-score standardization.

## 5. Training-Split Normalization Statistics (Zero Leakage)

Computed strictly over **3,599** training triplets (`train.csv`), saved to `normalization_stats.json`.

### Sentinel-2 Per-Band Reflectance Statistics (after `[0, 10000]` DN -> `[0, 1]`)

| Channel | Band | Description | Train Mean (Refl) | Train Std (Refl) |
|---:|---|---|---:|---:|
| 1 | B1 | Coastal aerosol | 0.178898 | 0.092437 |
| 2 | B2 | Blue | 0.156910 | 0.097440 |
| 3 | B3 | Green | 0.150119 | 0.095408 |
| 4 | B4 | Red | 0.142900 | 0.107355 |
| 5 | B5 | Red edge 1 | 0.167613 | 0.103126 |
| 6 | B6 | Red edge 2 | 0.248723 | 0.103235 |
| 7 | B7 | Red edge 3 | 0.286079 | 0.110075 |
| 8 | B8 | Near infrared | 0.272826 | 0.106040 |
| 9 | B8A | Narrow near infrared | 0.309595 | 0.114080 |
| 10 | B9 | Water vapour | 0.088278 | 0.059385 |
| 11 | B10 | Cirrus | 0.013322 | 0.023629 |
| 12 | B11 | Shortwave infrared 1 | 0.218618 | 0.092298 |
| 13 | B12 | Shortwave infrared 2 | 0.144016 | 0.074712 |

### Sentinel-1 SAR Backscatter Statistics (dB)

| Channel | Band | Clip Range (dB) | Train Mean (dB) | Train Std (dB) |
|---:|---|---:|---:|---:|
| 1 | VV | [-25.0, 0.0] | -10.2590 | 3.6263 |
| 2 | VH | [-32.5, 0.0] | -16.7181 | 3.9007 |
