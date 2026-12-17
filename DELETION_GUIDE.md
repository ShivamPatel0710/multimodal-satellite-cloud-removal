# Project Backup & Safe Deletion Guide

**Repository:** https://github.com/ShivamPatel0710/multimodal-satellite-cloud-removal (`main`, commit `57995fb`, `113` files, `43.5 MB`)

---

## 1. Safety Check Before Deleting Anything

**Already safely on GitHub (`main`):**
- All source code (`src/`, `models/`, `tests/`, `run_project.py`), configs, manifests, splits, logs, evaluation CSVs, visualizations, sample predictions, `README.md`, and `reports/`.
- Deleting local files does **not** remove them from GitHub unless you run `git commit` + `git push` afterward.

**NOT on GitHub (would be lost if deleted without backup):**
- `checkpoints\baseline_unet_v1\best_checkpoint.pt` (`71.4 MB`)
- `checkpoints\multimodal_unet_v1\best_checkpoint.pt` (`171.9 MB`)
- `datasets\raw\SEN12MSCR\spring\*.tar.gz` (`65.28 GB` raw archives)
- `datasets\processed\ROIs1158_spring_*` (`18.87 GB` extracted GeoTIFFs — reproducible from `datasets\raw\`)

---

## 2. Step-by-Step Backup Before Deletion

1. **Verify `main` on GitHub:** Confirm all `113` files appear at https://github.com/ShivamPatel0710/multimodal-satellite-cloud-removal.
2. **Back up trained checkpoints (`best_checkpoint.pt`):**
   Upload both renamed files to a GitHub Release (`https://github.com/ShivamPatel0710/multimodal-satellite-cloud-removal/releases/new`, tag `v1.0-models`):
   - `checkpoints\baseline_unet_v1\best_checkpoint.pt` -> upload as `baseline_unet_v1_best.pt`
   - `checkpoints\multimodal_unet_v1\best_checkpoint.pt` -> upload as `multimodal_unet_v1_best.pt`
3. **Back up raw archives (optional, if avoiding re-download):**
   Copy `C:\Satellite_AI_Project\datasets\raw\SEN12MSCR\spring\` (`65.28 GB`) to an external drive or cloud storage.

---

## 3. Deletion Commands

### Option A — Partial Cleanup (Frees ~`19.4 GB`, keeps raw archives & `best_checkpoint.pt`)
Run from `C:\Satellite_AI_Project`:
```powershell
Remove-Item -Recurse -Force C:\Satellite_AI_Project\datasets\processed\ROIs1158_spring_s1
Remove-Item -Recurse -Force C:\Satellite_AI_Project\datasets\processed\ROIs1158_spring_s2
Remove-Item -Recurse -Force C:\Satellite_AI_Project\datasets\processed\ROIs1158_spring_s2_cloudy
Remove-Item -Force C:\Satellite_AI_Project\checkpoints\baseline_unet_v1\latest_checkpoint.pt
Remove-Item -Force C:\Satellite_AI_Project\checkpoints\baseline_unet_v1\previous_best_checkpoint.pt
Remove-Item -Force C:\Satellite_AI_Project\checkpoints\multimodal_unet_v1\latest_checkpoint.pt
Remove-Item -Force C:\Satellite_AI_Project\checkpoints\multimodal_unet_v1\previous_best_checkpoint.pt
```

### Option B — Full Folder Deletion (Only after Step 2 & Step 3 backups are done)
1. Close VS Code, Antigravity, and any terminal open inside `C:\Satellite_AI_Project`.
2. Delete the folder from `C:\`:
```powershell
cd C:\
Remove-Item -LiteralPath C:\Satellite_AI_Project -Recurse -Force
```

---

## 4. Restore Anytime Later

```powershell
git clone https://github.com/ShivamPatel0710/multimodal-satellite-cloud-removal.git
```
Then download `baseline_unet_v1_best.pt` and `multimodal_unet_v1_best.pt` from your GitHub Release `v1.0-models` back into `checkpoints\baseline_unet_v1\best_checkpoint.pt` and `checkpoints\multimodal_unet_v1\best_checkpoint.pt`.
