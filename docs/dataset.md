# Dataset Sources, Licenses & Manual Download Guide

This document tracks all vehicle damage datasets evaluated for **VDD**, their licenses, and instructions for downloading and organizing them under `ml/data/raw/`.

> **Important:** Always inspect and record the exact `LICENSE` file or terms of each downloaded dataset before training or redistributing models.

---

## 1. Unified Target Classes

All source annotations are mapped by `ml/src/dataset/convert_annotations.py` to the 6 unified detection classes defined in `PLAN.md` Section 6:

| Class ID | Class Name | Description |
|---|---|---|
| `0` | `scratch` | Paint or surface scratches, scuffs, scrapes |
| `1` | `dent` | Body panel dents, deformations, crumples |
| `2` | `crack` | Structural or plastic cracks (bumper, trim, etc.) |
| `3` | `glass_shatter` | Shattered or cracked windshield / window glass |
| `4` | `lamp_broken` | Broken headlight, taillight, or fog lamp |
| `5` | `tire_flat` | Flat, punctured, or severely damaged tire |

---

## 2. Evaluated Datasets

| Dataset | Source | Annotations | Typical License | Automated Download? | Target Directory |
|---|---|---|---|---|---|
| **CarDD** (Car Damage Detection) | [CarDD Official / GitHub](https://cardd-ustc.github.io/) | COCO JSON (bbox + segmentation, 6 classes: dent, scratch, crack, glass shatter, lamp broken, tire flat) | Academic / Non-commercial research (check official release agreement) | Manual (form / Google Drive link) | `ml/data/raw/cardd/` |
| **Kaggle Car Damage Datasets** | [Kaggle](https://www.kaggle.com/) (e.g., `anujms/car-damage-detection`, `lplenka/coco-car-damage-detection-dataset`) | COCO JSON or VOC / folder labels | Dataset-specific (check each Kaggle dataset card, e.g., CC0 / CC BY / MIT) | Yes, via `KAGGLE_USERNAME` & `KAGGLE_KEY` | `ml/data/raw/kaggle/` |
| **Roboflow Universe Vehicle Damage** | [Roboflow Universe](https://universe.roboflow.com/) | COCO JSON / Pascal VOC XML / YOLOv8 | Dataset-specific (commonly CC BY 4.0 or MIT — verify on project page) | Yes, via `ROBOFLOW_API_KEY` | `ml/data/raw/roboflow/` |

---

## 3. Download Instructions

### A. Automated Download (Kaggle & Roboflow)

1. Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):
   ```env
   KAGGLE_USERNAME=your_kaggle_username
   KAGGLE_KEY=your_kaggle_api_key
   ROBOFLOW_API_KEY=your_roboflow_api_key
   ROBOFLOW_WORKSPACE=your_workspace_slug
   ROBOFLOW_PROJECT=your_project_slug
   ROBOFLOW_VERSION=1
   ```
2. Run the downloader:
   ```powershell
   # Check configuration and target directories
   python -m ml.src.dataset.download_data --check

   # Download a Kaggle dataset
   python -m ml.src.dataset.download_data --dataset kaggle --kaggle-slug lplenka/coco-car-damage-detection-dataset

   # Download a Roboflow dataset (COCO format recommended for unified conversion)
   python -m ml.src.dataset.download_data --dataset roboflow --roboflow-workspace <workspace> --roboflow-project <project> --roboflow-version 1
   ```

### B. Manual Download (CarDD)

CarDD requires accepting its dataset usage terms and downloading from the official release links:

1. Visit the CarDD project page (`https://cardd-ustc.github.io/`) or its official GitHub repository.
2. Read and accept the dataset license / terms of use (typically restricted to academic/non-commercial research unless a commercial license is obtained).
3. Download the archive (e.g., `CarDD_release.zip` containing `CarDD_COCO/` with `train2017/`, `val2017/`, `test2017/`, and `annotations/`).
4. Extract it into:
   ```text
   ml/data/raw/cardd/
   ├── annotations/
   │   ├── instances_train2017.json
   │   ├── instances_val2017.json
   │   └── instances_test2017.json
   ├── train2017/
   ├── val2017/
   └── test2017/
   ```
5. Verify your local layout by running:
   ```powershell
   python -m ml.src.dataset.download_data --dataset cardd --check
   ```

---

## 4. License Audit Log

Update this table as you download datasets for your workspace:

| Dataset Name | Version / Slug | License Verified | Commercial Use Allowed? | Notes |
|---|---|---|---|---|
| CarDD | CarDD_COCO | _Pending download_ | No (verify release terms) | Primary 6-class damage benchmark |
| Kaggle dataset | _TBD_ | _Pending download_ | _TBD_ | Record exact slug and license |
| Roboflow dataset | _TBD_ | _Pending download_ | _TBD_ | Record workspace/project/version |
| AutoDamageIQ (CC BY 4.0) | Hugging Face: tugberkkalay/autodamageiq-vehicle-damage-dataset | Verified | Commercial use allowed with attribution | 10,000 train and 2,094 val images downloaded; class IDs remapped to VDD classes |
