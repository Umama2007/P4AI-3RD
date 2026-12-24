# Viva Defense & Technical Decision Notes (`docs/report_notes.md`)

This document records every engineering, data, modeling, and MLOps decision made during the project so each choice can be defended rigorously during the viva examination.

---

## 1. Dataset Verification & HTTP Range Extraction (RDD2022)

- **Official Source Verified**: Figshare DOI [`10.6084/m9.figshare.21431547.v1`](https://doi.org/10.6084/m9.figshare.21431547) (*RDD2022 - The multi-national Road Damage Dataset released through CRDDC'2022*).
- **Archive Structure Verified**: The top-level 13.26 GB archive (`RDD2022_released_through_CRDDC2022.zip`) stores 7 uncompressed (`ZIP_STORED`, `compress_type=0`) country archives: `China_Drone.zip` (160.2 MB), `China_MotorBike.zip` (192.0 MB), `Czech.zip` (257.1 MB), `India.zip` (526.7 MB), `Japan.zip` (1,072.6 MB), `Norway.zip` (10,611.2 MB), and `United_States.zip` (444.3 MB).
- **HTTP Range Verification**: Figshare redirects to Cloudflare R2 storage supporting `HTTP 206 Partial Content` byte-range requests, with short-lived (`X-Amz-Expires=10` second) presigned URLs. `RefreshingRemoteSlice` in `src/prepare_data.py` refreshes the presigned redirect every 5 seconds and coalesces reads into 8 MB parallel chunks so we audit **100% of the ground-truth XMLs** in Czech Republic (`2,829` XMLs) and India (`7,706` XMLs) and extract a balanced `2,000`-image multi-country subset (`1,000` Czech + `1,000` India) without downloading 13.26 GB.

---

## 2. Binary Label Definition & Unannotated Image Handling

### Verified XML Class Codes Across Full Czech + India Archives (10,535 `train/` XMLs)

| Code | Meaning | Box Count | Included as `"damaged"`? | Viva Justification |
|---|---|---:|---|---|
| `D00` | Longitudinal crack | 2,543 | **Yes** | Primary structural pavement fracture (`label_map.pbtxt` ID 1) |
| `D10` | Transverse crack | 467 | **Yes** | Structural thermal/reflection crack (`label_map.pbtxt` ID 2) |
| `D20` | Alligator crack | 2,182 | **Yes** | Fatigue failure requiring urgent resurfacing (`label_map.pbtxt` ID 3) |
| `D40` | Pothole | 3,384 | **Yes** | High-hazard surface cavity (`label_map.pbtxt` ID 4) |
| `D44` | White line blur | 1,062 | **No** | Faded road paint, not structural surface damage |
| `D01` | Construction joint crack | 179 | **No** | Legacy RDD2020 non-target tag excluded by CRDDC'2022 benchmark |
| `D43` | Crosswalk blur | 57 | **No** | Faded pedestrian paint marking, not structural road damage |
| `D11` | Lateral construction joint | 45 | **No** | Legacy RDD2020 non-target tag excluded by CRDDC'2022 benchmark |
| `D50` | Utility / manhole cover | 28 | **No** | Normal municipal road fixture; treating as damage causes false alarms |
| `D0w0` | Annotator typo | 1 | **No** | Malformed tag found during full XML audit |

### Binary Mapping Rule
- **`"damaged"` (`label = 1`)**: Image's PASCAL VOC XML contains **at least one** official structural road damage bounding box (`D00`, `D10`, `D20`, or `D40`).
- **`"undamaged"` (`label = 0`)**: Image's ground-truth `train/` PASCAL VOC XML contains **zero** structural road damage boxes.

### Unannotated Image Audit & Class Balance Impact
- **Inside `train/`**: Both `Czech` (`2,829` images, `2,829` XMLs) and `India` (`7,706` images, `7,706` XMLs) have **0 missing XML files** (`100%` annotation coverage). Explicitly inspected XMLs with zero target damage boxes account for `1,757 / 2,829` (`62.1%`) in Czech and `4,483 / 7,706` (`58.2%`) in India.
- **Excluded `test/images/`**: `Czech/test/images` (`709` images) and `India/test/images` (`1,959` images) have **no XML files at all** because labels were withheld for the CRDDC'2022 competition leaderboard. Including those `2,668` unannotated images as `"undamaged"` would artificially inflate the negative class and poison training/evaluation with unlabeled potholes and cracks. Excluding them yields a clean, verified **~60% undamaged / ~40% damaged** balance.

---

## 3. Splitting Strategy (`70 / 15 / 15`)

- **Rule Applied**: Because our subset includes **2 countries** (`Czech` and `India`), which is below the 3-country threshold required for a country-disjoint train/val/test split, we use a **stratified random `70/15/15` split** with fixed seed `42`, stratified jointly by `(country, label)`.
- **Resulting Counts**:
  - `train`: `1,400` images (`842` undamaged, `558` damaged — `39.9%` damaged)
  - `val`: `300` images (`180` undamaged, `120` damaged — `40.0%` damaged)
  - `test`: `300` images (`181` undamaged, `119` damaged — `39.7%` damaged)
- **Limitation to Acknowledge in Viva**: Dashboard cameras in RDD2022 capture sequential frames along highways; random splitting within a country can place nearby segments of the same road in train and test sets, slightly increasing test metrics compared to cross-country evaluation. When `>= 3` countries are configured, `create_splits()` automatically switches to a country-grouped split.

---

## 4. Handling Class Imbalance & Metric Choice

- Because the dataset is `60% undamaged / 40% damaged`, predicting the majority class everywhere would still score `60%` accuracy while detecting `0%` of road hazards (`F1 = 0.0`).
- We therefore:
  1. Apply inverse-frequency **class weights** inside `torch.nn.CrossEntropyLoss` during training (`use_class_weights: true`).
  2. Perform early stopping and Optuna hyperparameter optimization on **Validation F1** (`pos_label = 1`, `"damaged"`) rather than raw accuracy.

---

## 5. Architecture & MLOps Decisions

- **Transfer Learning Comparison**: `SmallCNN` (4 conv-BN-ReLU-MaxPool blocks + Global Average Pooling, trained from scratch) vs. `ResNet18` initialized with `IMAGENET1K_V1` weights (early low-level edge/texture blocks `conv1..layer2` frozen, high-level semantic blocks `layer3..layer4` + 2-class head fine-tuned). Freezing early layers prevents overfitting on 1,400 training images and cuts CPU backpropagation time nearly in half.
- **Databricks Storage Only, Local CPU Compute**: Training executes strictly on local laptop CPU (`torch.device("cpu")`). Databricks Free Edition (`https://dbc-27a64857-b9db.cloud.databricks.com`) hosts the remote MLflow tracking server under `/Users/2025ai264@student.uet.edu.pk/road-damage-classifier/` and stores split CSVs, `optuna_trials.csv`, model weights, and evaluation tables inside Unity Catalog Volume `/Volumes/workspace/default/road_damage/`.
- **Why CSV Checkpointing Instead of SQLite for Optuna**: Remote object-storage mounts (Unity Catalog Volumes / S3 / R2) do not support POSIX file locking required by SQLite WAL journals. Exporting `study.trials_dataframe()` to CSV on the Volume and re-injecting completed trials via `optuna.trial.create_trial` achieves safe, portable resumption.



---

## 6. Measured CPU Runtime Adaptation & Final Experimental Results

- **Single-Trial Full-Dataset Benchmark**: Before launching all 25 trials, 1 full 4-epoch trial on all `1,400` training images + `300` validation images was timed on this laptop CPU at **`271.9 seconds` (`4.53 minutes`)** (`Epoch 1: 59.9s`, `Epoch 2: 64.9s`, `Epoch 3: 74.8s`, `Epoch 4: 72.3s`). Running 25 full trials unmodified would have taken ~2 hours.
- **Documented Multi-Fidelity HPO Adaptation**: We kept **all 25 genuine Optuna trials** and both target resolutions (`128` and `160`), reduced `trial_epochs` from `4` to `3` (within the confirmed `3–5` epoch range with early stopping patience `2`), and evaluated HPO trials on a stratified `40%` subset (`560` train / `200` val images), reducing average trial compute time to `~95–135s` including remote Databricks logging. All final comparison models (`SmallCNN`, `ResNet18 Default`, `ResNet18 Optuna Tuned`) were then trained on **100% of the training split (`1,400` train / `300` val)** and evaluated once on the held-out **`300`-image test split**.
- **Winning Optuna Trial (`#17` / 25, Parent Run `678a8558775b4917b64a26d1eb27eea8`)**: `lr = 1.6218e-4`, `batch_size = 32`, `image_size = 160`, `aug_strength = 0.4867` (`search val_f1 = 0.5810`).
- **Final Held-Out Test Comparison**:
  - `SmallCNN (From Scratch)` (`Run ID: dbffc1bae07e4e50b3f1049ea15243f0`): Test Accuracy = `56.00%`, Test F1 = `0.4923`.
  - `ResNet18 (Pretrained Default)` (`Run ID: 4d94f3d8a19d4aa6a8f4fb45931b7028`): Test Accuracy = `73.00%`, Test F1 = `0.6639`.
  - `ResNet18 (Pretrained + Optuna Tuned, Final Logged Model)` (`Run ID: b01e0d549dfb4413b277f6cac549cdd5`, `models:/m-ed972784708b4fb4bc5eeed67a5fa3cc`): Inline Test Accuracy = `73.33%` (`F1 = 0.6429`); reloaded full-resolution MLflow artifact verification (`mlflow.pytorch.load_model`) Test Accuracy = **`72.67%`**, Test F1 = **`0.6555`**, Precision = **`0.6555`**, Recall = **`0.6555`**, Confusion Matrix = `[[TN=140, FP=41], [FN=41, TP=78]]`.
