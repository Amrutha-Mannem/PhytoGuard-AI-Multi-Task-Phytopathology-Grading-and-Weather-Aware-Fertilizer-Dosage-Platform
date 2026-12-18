# PhytoGuard AI — Complete Dataset, Training & Testing Documentation

## 1. Which Dataset Is Currently Used?
- **Used Dataset**: **Mendeley Data V1 (`doi: 10.17632/tywbtsjrjv.1`)** — *"Data for: Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional Neural Network"* by Arun Pandian J and Geetharamani Gopal (18 April 2019), corresponding to your **first screenshot**.
- **Not Used**: Kaggle `vipoooool/new-plant-diseases-dataset` (87K augmented images, your second screenshot) is **not** used.
- **Exact Folder Trained On**:
  `dataset_local_raw/Plant_leave_diseases_dataset_without_augmentation/` (extracted from `Data for Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional Neural Network/Plant_leaf_diseases_dataset_without_augmentation.zip`, 868 MB) — **39 classes, 55,448 original images** (the augmented 61,486-image zip was not used to avoid data leakage).

## 2. Complete Class Distribution (39 Classes, 55,448 Images)

| Class (`Crop___Disease`) | Images |
| :--- | ---: |
| Apple___Apple_scab | 630 |
| Apple___Black_rot | 621 |
| Apple___Cedar_apple_rust | 275 |
| Apple___healthy | 1,645 |
| Background_without_leaves | 1,143 |
| Blueberry___healthy | 1,502 |
| Cherry___healthy | 854 |
| Cherry___Powdery_mildew | 1,052 |
| Corn___Cercospora_leaf_spot Gray_leaf_spot | 513 |
| Corn___Common_rust | 1,192 |
| Corn___healthy | 1,162 |
| Corn___Northern_Leaf_Blight | 985 |
| Grape___Black_rot | 1,180 |
| Grape___Esca_(Black_Measles) | 1,383 |
| Grape___healthy | 423 |
| Grape___Leaf_blight_(Isariopsis_Leaf_Spot) | 1,076 |
| Orange___Haunglongbing_(Citrus_greening) | 5,507 |
| Peach___Bacterial_spot | 2,297 |
| Peach___healthy | 360 |
| Pepper,_bell___Bacterial_spot | 997 |
| Pepper,_bell___healthy | 1,478 |
| Potato___Early_blight | 1,000 |
| Potato___healthy | 152 |
| Potato___Late_blight | 1,000 |
| Raspberry___healthy | 371 |
| Soybean___healthy | 5,090 |
| Squash___Powdery_mildew | 1,835 |
| Strawberry___healthy | 456 |
| Strawberry___Leaf_scorch | 1,109 |
| Tomato___Bacterial_spot | 2,127 |
| Tomato___Early_blight | 1,000 |
| Tomato___healthy | 1,591 |
| Tomato___Late_blight | 1,909 |
| Tomato___Leaf_Mold | 952 |
| Tomato___Septoria_leaf_spot | 1,771 |
| Tomato___Spider_mites Two-spotted_spider_mite | 1,676 |
| Tomato___Target_Spot | 1,404 |
| Tomato___Tomato_mosaic_virus | 373 |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 5,357 |
| **Total (39 classes)** | **55,448** |

## 3. Vision Model Architecture & Training Configuration (`ml/model.py`, `ml/train_vision.py`)
- **Model**: `MultiTaskPhytoNet` (PyTorch `2.13.0+cpu`)
  - 3 convolutional blocks (`Conv2d(3->32) -> BatchNorm2d -> ReLU -> MaxPool2d`, `Conv2d(32->64) -> BatchNorm2d -> ReLU -> MaxPool2d`, `Conv2d(64->128) -> BatchNorm2d -> ReLU`) + `AdaptiveAvgPool2d((1, 1))`.
  - **Classification Head**: `Linear(128 -> 64) -> ReLU -> Dropout(0.2) -> Linear(64 -> 39)`.
  - **Severity Head**: `Linear(128 -> 64) -> ReLU -> Linear(64 -> 1) -> Sigmoid * 100.0`.
- **Input Size**: `128 x 128` RGB (scaled `/ 255.0`).
- **Active Trained Checkpoint**: `ml/artifacts/phyto_multitask.pt` (`464,548` bytes, registered as `phyto-trained-v1`).
- **Training Run**: `3` epochs, batch size `64`, Adam optimizer (`lr=0.001`), loss `CrossEntropyLoss + 0.05 * SmoothL1Loss`.
  - Epoch 1/3 Loss: `1.7901`
  - Epoch 2/3 Loss: `1.0101`
  - Epoch 3/3 Loss: `0.7835`
- **Updated Training Pipeline**: `ml/train_vision.py` now includes an automatic `85/15` train/validation split, per-epoch train/val loss and accuracy tracking, and exports `<checkpoint>.metrics.json` containing Accuracy, Macro Precision/Recall/F1, and Confusion Matrix.

## 4. Model Evaluation Results (`ml/evaluate_vision.py`, `ml/artifacts/phyto_multitask.metrics.json`)
Evaluated on **1,170 held-out images** (`30` images per class across all `39` classes):
- **Accuracy**: `68.29%`
- **Macro Precision**: `77.56%`
- **Macro Recall**: `68.29%`
- **Macro F1-Score**: `67.33%`

## 5. Training Page Visuals (`/ml-admin/`, `templates/ml_admin.html`)
The **Admin Dashboard** (`/ml-admin/`) now renders interactive Chart.js visuals directly from the stored dataset and active model metrics:
1. **Evaluation KPI Cards**: Accuracy %, Macro Precision %, Macro Recall %, Macro F1-Score %, and Eval Samples count.
2. **Training & Validation Loss Line Chart**.
3. **Dataset Class Distribution Bar Chart** across all 39 classes.
4. **Confusion Matrix Heatmap Table** (`39 x 39`).

## 6. Software & Integration Test Suite (`records/tests.py`)
7 automated Django tests cover:
1. Core routes & seeded Chirala/AP specialist contacts (`home`, `scan_direct`, `farm_map`, `diagnosis_latest`, `history_list`).
2. Multilingual AI Agronomist endpoint (`/api/assistant/`).
3. Leaf sample inference, OpenCV quality report, dosage buy links, CSV & JSON exports (`/api/analyze/`, `/reports/export/csv/`, `/reports/export/json/`).
4. Mocked Open-Meteo live weather & offline fallback (`telemetry.weather.fetch_live_weather`).
5. Admin-only access gate on `/ml-admin/` (blocks anonymous & non-staff users; tests user deletion).
6. Android IP Webcam helpers & API endpoints (`/api/ip-webcam/check/`, `/api/ip-webcam/snapshot/`, `/api/ip-webcam/switch/`).
7. 39-class PlantVillage `Crop___Disease` fertilizer & treatment protocol mapping (`agronomy.services.resolve_disease_protocols`).
