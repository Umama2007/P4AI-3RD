# Road Damage Classifier

**A deep learning project and web app that looks at a road photo and predicts whether the surface is `damaged` or `undamaged` — explained step by step so anyone can follow along.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13.0-EE4C2C?logo=pytorch&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-5.1.0-4D79FF)
![MLflow](https://img.shields.io/badge/MLflow-3.19.0-0194E2?logo=mlflow&logoColor=white)
![Databricks](https://img.shields.io/badge/Databricks-Unity%20Catalog-FF3621?logo=databricks&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115.0-009688?logo=fastapi&logoColor=white)

> **Research Disclaimer:** *This is a research prototype and is not a certified road inspection.* Any real-world decision affecting road safety must be reviewed by a qualified civil engineer.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [What Is This Project? (Explained Simply)](#2-what-is-this-project-explained-simply)
3. [Why We Built It](#3-why-we-built-it)
4. [Features](#4-features)
5. [How the Project Works](#5-how-the-project-works)
6. [Understanding the Machine Learning Models](#6-understanding-the-machine-learning-models)
7. [Dataset Explained](#7-dataset-explained)
8. [Model Training and Optimization](#8-model-training-and-optimization)
9. [Experiment Tracking with MLflow and Databricks](#9-experiment-tracking-with-mlflow-and-databricks)
10. [Results and Performance](#10-results-and-performance)
11. [Application and Prediction](#11-application-and-prediction)
12. [Project Folder Structure](#12-project-folder-structure)
13. [Technologies Used](#13-technologies-used)
14. [Installation and Setup](#14-installation-and-setup)
15. [How to Run the Project](#15-how-to-run-the-project)
16. [Common Errors and Troubleshooting](#16-common-errors-and-troubleshooting)
17. [Project Limitations](#17-project-limitations)
18. [Future Improvements](#18-future-improvements)
19. [Learning Outcomes](#19-learning-outcomes)
20. [Frequently Asked Questions](#20-frequently-asked-questions)
21. [Simple Technical Glossary](#21-simple-technical-glossary)
22. [Contributors and Acknowledgements](#22-contributors-and-acknowledgements)
23. [License](#23-license)

---

## 1. Project Overview

The **Road Damage Classifier** is an end-to-end computer vision project built with **PyTorch**, tuned with **Optuna**, tracked on **Databricks MLflow**, backed by **Databricks Unity Catalog Volumes**, and served through a **FastAPI** web app.

- **Repository:** https://github.com/Umama2007/P4AI-3RD
- **Problem type:** Binary image classification (`"damaged"` vs. `"undamaged"`)
- **Dataset:** `2,000` real road images from the official **RDD2022** dataset (`1,000` Czech Republic + `1,000` India)
- **Compute:** Runs **100% locally** on a laptop CPU (and automatically uses `CUDA` or Apple `MPS` if available)

---

## 2. What Is This Project? (Explained Simply)

Imagine a city maintenance team inspecting hundreds of kilometers of roads every week. Someone normally has to drive around, stare at the asphalt, and write down where cracks or potholes appear.

Think of this project as a **junior digital assistant trained by looking at 1,400 labeled road photos**:

1. You open a simple webpage in your browser and upload a photo of a road (JPG or PNG).
2. The assistant shrinks the photo to a standard square size (`160×160` pixels) and adjusts its color brightness to match the exact format it studied during training.
3. A trained neural network (**ResNet18**) scans the photo for visual patterns like cracks, broken patches, or potholes.
4. It replies with **two things**:
   - A label: **`damaged`** or **`undamaged`**
   - A **confidence percentage** (for example, `78.4%` confident) plus the breakdown for both options.
5. It always displays a clear warning reminding you that it is a **research prototype**, not a certified engineer's inspection.

Everything behind the scenes — from downloading the dataset fairly, checking every XML label, trying 25 tuning experiments, saving models safely in the cloud, to serving the upload form — is organized into clean, repeatable Python scripts.

---

## 3. Why We Built It

- **The real-world problem:** Manual road inspection is slow, tiring, subjective, and expensive. Potholes and spreading cracks that go unnoticed become safety hazards and cost much more to repair later.
- **Our motivation:** We wanted to test whether a lightweight deep learning pipeline can reliably screen road photos on a regular student laptop — **without** needing an expensive GPU cluster or paid cloud compute.
- **Project objectives:**
  1. Build a clean, auditable dataset directly from official RDD2022 ground-truth labels (no label cheating or unannotated guesswork).
  2. Compare a small CNN trained **from scratch** (`SmallCNN`) against **transfer learning** (`ResNet18` pretrained on ImageNet).
  3. Run a reproducible **25-trial Optuna** hyperparameter search tracked with **nested MLflow runs**.
  4. Store outputs cleanly in **Databricks Unity Catalog Volumes** instead of dumping large files into Git.
  5. Deploy a clean, validated **FastAPI** web interface that loads the saved model once at startup.

---

## 4. Features

- **Smart partial dataset extraction (`src/prepare_data.py`):** Reads official 13.26 GB RDD2022 Figshare archive metadata over `HTTP 206 Partial Content` range requests (with automatic presigned URL refresh) so we audit 100% of Czech & India ground-truth XMLs and download only the `2,000` sampled images.
- **Strict binary labeling:** Counts only structural damage codes (`D00`, `D10`, `D20`, `D40`) and excludes non-structural tags (paint blur, manhole covers, typos) and unannotated competition test images.
- **Fair data splitting:** Stratified `70 / 15 / 15` split by `(country, label)` when fewer than 3 countries are used, and automatic country-grouped splitting when 3 or more countries are configured.
- **Two model architectures (`src/models.py`):** `SmallCNN` (`~243K` parameters, trained from scratch) and `ResNet18` (`IMAGENET1K_V1` transfer learning with early layers frozen).
- **Imbalance-aware training (`src/train.py`):** Inverse-frequency class weights inside `CrossEntropyLoss`, `AdamW` optimizer, Cosine/Step LR scheduling, early stopping on **Validation F1**, and validated CLI arguments.
- **Resumable Optuna tuning (`src/tune.py`):** 25 TPE trials logged as nested MLflow runs with **lock-free CSV checkpointing** on the Databricks Volume (no corrupt SQLite locks over cloud storage).
- **Single-pass evaluation (`src/evaluate.py`):** Reloads each logged MLflow model artifact and evaluates on raw disk JPEGs (matching inference preprocessing exactly), exporting comparison CSV/Markdown tables and confusion matrices.
- **Validated FastAPI web app (`app/main.py` & `app/inference.py`):** Upload JPG/PNG photos (up to `10 MB`), automatic MIME/extension/corrupt-image/decompression-bomb protection, HTML-escaped disclaimer, preview URL cleanup, and a `/health` readiness endpoint.
- **Automated unit & API tests (`tests/`):** Covers config schema validation, XML parsing, split disjointness, transforms, class weights, model output shapes, and FastAPI upload validation.

---

## 5. How the Project Works

```mermaid
flowchart LR
    A["RDD2022 Archive<br/>(Figshare HTTP Range)"] --> B["XML Audit & Label Map<br/>(src/prepare_data.py)"]
    B --> C["70/15/15 Split CSVs<br/>(train / val / test)"]
    C --> D["PyTorch Training<br/>(SmallCNN & ResNet18)"]
    C --> E["Optuna HPO<br/>(25 TPE Trials)"]
    D --> F["Databricks MLflow<br/>& Unity Catalog Volume"]
    E --> F
    F --> G["Single-Pass Test Eval<br/>(src/evaluate.py)"]
    G --> H["Download Final Model<br/>(outputs/final_model/)"]
    H --> I["FastAPI Web App<br/>(GET / & POST /predict)"]
```

*Each stage reads from the previous stage's verified outputs. Training happens locally on CPU/GPU, while Databricks stores experiment logs, comparison tables, and model artifacts.*

**The workflow in plain English:**
1. **Verify Databricks (`src/databricks_setup.py`):** Confirms your workspace login, creates the experiment folder, and checks access to the Unity Catalog Volume.
2. **Prepare Data (`src/prepare_data.py`):** Audits all `10,535` Czech + India `train/` XML files, assigns `0` (*undamaged*) or `1` (*damaged*), picks `2,000` images, creates `70/15/15` splits, and uploads the CSVs to Databricks.
3. **Train & Tune (`src/train.py`, `src/tune.py`):** Trains neural networks with class weights and early stopping on Validation F1, and runs 25 Optuna trials to search better learning rate, batch size, image size, and augmentation strength.
4. **Compare & Evaluate (`src/evaluate.py`):** Trains `SmallCNN`, default `ResNet18`, and Optuna-tuned `ResNet18` on the full `1,400` training images, reloads the saved MLflow models, and evaluates on the `300` held-out test images.
5. **Sync Locally (`src/sync_outputs.py`):** Downloads the winning model and metrics into `./outputs/`.
6. **Serve Predictions (`app/main.py`):** Loads the winning model once on startup and serves the browser upload form and `/predict` JSON API.

---

## 6. Understanding the Machine Learning Models

### Why Compare Two Different Models?
Testing two models under the **exact same splits, loss function, and metrics** tells us honestly whether pretrained visual knowledge actually helps on a small road dataset.

| Model | Built From | What Makes It Special |
| :--- | :--- | :--- |
| **`SmallCNN`** *(Baseline)* | Scratch (random Kaiming weights) | Compact 4-block `Conv2d → BatchNorm → ReLU → MaxPool` network with **Global Average Pooling** (`~243K` params). Works at both `128×128` and `160×160`. |
| **`ResNet18`** *(Transfer Learning)* | Pretrained `IMAGENET1K_V1` | Already trained on 1.28 million photos. We **freeze** early edge/texture layers (`conv1`, `bn1`, `layer1`, `layer2`) and **fine-tune** deeper layers (`layer3`, `layer4`) plus a new 2-class head (`Dropout(0.2) → Linear`). |

### What Is Transfer Learning?
Imagine hiring a **photographer** who already knows how to recognize edges, shadows, textures, and shapes versus teaching someone who has **never opened their eyes before**.
- `SmallCNN` starts from scratch — with only `1,400` road images, it has to learn basic vision *and* road damage simultaneously.
- `ResNet18` brings years of "visual experience" from ImageNet, so it only needs to adapt its deeper layers to spot cracks and potholes. Freezing early layers also prevents overfitting and makes CPU training nearly twice as fast.

### How the Two Output Classes Work
The final layer outputs two raw scores (**logits**). `torch.softmax` converts them into two friendly probabilities that always add up to **100%**:
- Index **`0` → `"undamaged"`** (no structural crack or pothole boxes)
- Index **`1` → `"damaged"`** (at least one `D00`, `D10`, `D20`, or `D40` box)

Whichever probability is higher becomes the predicted label, and its value is reported as `confidence`.

---

## 7. Dataset Explained

- **Official Source:** **RDD2022 (Multi-National Road Damage Dataset, CRDDC'2022)** on Figshare — DOI: [`10.6084/m9.figshare.21431547.v1`](https://doi.org/10.6084/m9.figshare.21431547)
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**, Sekilab / Arya et al.)
- **How Images Are Selected:** The full 13.26 GB archive holds 7 country zips stored uncompressed (`ZIP_STORED`). We stream only **Czech Republic** (`2,829` train XMLs) and **India** (`7,706` train XMLs), audit **100%** of those `10,535` XML files, and sample a stratified **`2,000`-image subset** (`1,000` Czech + `1,000` India) so training stays realistic on a laptop CPU.

### How Labels Are Assigned

| XML Code | Meaning | Full Audit Boxes | Counted as `"damaged"`? | Why |
| :--- | :--- | ---: | :---: | :--- |
| `D00` | Longitudinal crack | `2,543` | **Yes** | Structural road crack |
| `D10` | Transverse crack | `467` | **Yes** | Structural road crack |
| `D20` | Alligator crack | `2,182` | **Yes** | Fatigue pavement failure |
| `D40` | Pothole | `3,384` | **Yes** | High-hazard surface cavity |
| `D44` | White line blur | `1,062` | No | Faded paint, not structural damage |
| `D01` | Construction joint crack | `179` | No | Legacy non-target tag |
| `D43` | Crosswalk blur | `57` | No | Faded road marking |
| `D11` | Lateral construction joint | `45` | No | Legacy non-target tag |
| `D50` | Utility / manhole cover | `28` | No | Normal road fixture |
| `D0w0` | Annotator typo | `1` | No | Malformed XML tag |

> **Why we excluded `test/images/` from RDD2022:** The `709` Czech and `1,959` India competition test images have **no XML labels**. Calling them `"undamaged"` would secretly teach the model that real potholes are "safe roads" — poisoning both training and accuracy.

### Preprocessing & Why We Split Data 70 / 15 / 15
- **Training images:** `RandomResizedCrop` → `RandomHorizontalFlip` (no vertical flip — roads are never upside down in a dashcam!) → `ColorJitter` (brightness/contrast/saturation/hue scaled by `aug_strength`) → `ToTensor` → ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Validation, Test & App images:** Exact same deterministic `Resize((image_size, image_size))` → `ToTensor` → ImageNet normalization (zero training-serving skew).
- **Stratified `70 / 15 / 15` Split (`seed = 42`, stratified on `country + label`):**

| Split | Purpose | Total Images | Undamaged (`0`) | Damaged (`1`) | Damaged % |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Train** | Model learns visual patterns | `1,400` | `842` | `558` | `39.9%` |
| **Validation** | Early stopping & Optuna tuning | `300` | `180` | `120` | `40.0%` |
| **Test** | Final honest exam (kept separate!) | `300` | `181` | `119` | `39.7%` |

*Why split three ways?* Studying with the final exam (test set) ruins honesty. Validation lets us pick settings and stop training at the right moment; the test set measures how well the finished model handles photos it has never guided. *(If you configure 3 or more countries, `create_splits()` automatically switches to a country-grouped split.)*

---

## 8. Model Training and Optimization

- **Training in plain English:** Each round (*epoch*), the model guesses labels on batches of photos, measures how wrong it was (*loss*), and nudges its internal weights slightly using **`AdamW`** (`weight_decay = 0.0001`) with a **`CosineAnnealingLR`** (or `StepLR`) learning-rate schedule.
- **Loss function & class weights:** Since `60%` of images are undamaged and `40%` are damaged, guessing "undamaged" everywhere still scores `60%` accuracy while missing **every pothole**. We apply **inverse-frequency class weights** ($w_c = N / (2 N_c)$) inside `torch.nn.CrossEntropyLoss` so mistakes on rare damaged roads carry slightly higher penalty.
- **Early stopping (on Validation F1):** Training stops automatically if Validation F1 fails to improve for `patience` epochs (`3` for final runs, `2` for Optuna trials), restoring the best checkpoint so the model doesn't memorize noise.
- **Hyperparameter tuning with Optuna (`TPESampler`):** Instead of testing 120+ slow grid combinations, **Optuna** learns from past trials to focus its **25 trials** on promising regions of:
  - `lr` (learning rate): `1e-5` to `1e-2` (log scale)
  - `batch_size`: `{16, 32, 64}`
  - `image_size`: `{128, 160}`
  - `aug_strength`: `0.0` to `1.0`

<details>
<summary><strong>Click to view CPU runtime benchmark & winning Optuna trial details</strong></summary>

Before launching all 25 trials, 1 full 4-epoch trial on all `1,400` training images was timed at **`271.9 seconds` (`4.53 min`)** on laptop CPU (`25` full trials would take ~2 hours). We kept **all 25 genuine Optuna trials** and both image sizes (`128` and `160`), using a stratified `40%` multi-fidelity fold (`560` train / `200` val, `3` epochs, patience `2`):

- **Parent MLflow Run ID:** `678a8558775b4917b64a26d1eb27eea8`
- **Winning Trial:** `#17` (18th trial, nested Run ID `d75934214fb44915ad27a2da0606afc6`)
- **`lr`:** `1.6218e-4` (`0.0001621787`)
- **`batch_size`:** `32`
- **`image_size`:** `160`
- **`aug_strength`:** `0.4867`
- **Search Validation F1:** `0.5810`

</details>

---

## 9. Experiment Tracking with MLflow and Databricks

- **What MLflow does:** Think of MLflow as an automatic **lab notebook**. Every run records exact settings (`lr`, `batch_size`, `image_size`, parameter counts), epoch-by-epoch curves (`train_loss`, `val_f1`, `val_accuracy`), confusion matrix images, the YAML config snapshot, and the trained PyTorch model itself.
- **Why experiment tracking matters:** Without it, you quickly lose track of which settings produced which score ("Wait, was `72.7%` from Tuesday's run or Thursday's run?").
- **How Databricks is used:** **Only for storage and tracking** — never for expensive cloud training. Training runs locally on your laptop, while Databricks hosts:
  - **MLflow Experiments** under `/Users/<DATABRICKS_USER>/road-damage-classifier/`:
    - `road-damage-baseline-scratch`
    - `road-damage-resnet18`
    - `road-damage-optuna`
  - **Unity Catalog Volume** (`/Volumes/<CATALOG>/<SCHEMA>/<VOLUME>/`, default `/Volumes/workspace/default/road_damage/`):
    - `splits/` → `train.csv`, `val.csv`, `test.csv`, `data_summary.json`
    - `optuna/` → `optuna_trials.csv`, `best_params.json` *(used instead of SQLite because cloud storage doesn't support POSIX file locking!)*
    - `models/` → `best_model.pt`, `final_run_info.json`
    - `metrics/` → `model_comparison.csv`, `model_comparison.md`, `test_metrics.json`, `final_test_confusion_matrix.png`, `final_test_confusion_matrix.json`
- **Final Logged MLflow Model:** Run ID `b01e0d549dfb4413b277f6cac549cdd5` · Model URI `models:/m-ed972784708b4fb4bc5eeed67a5fa3cc`

---

## 10. Results and Performance

### What Do These Metrics Mean in Everyday Language?

| Metric | Everyday Meaning |
| :--- | :--- |
| **Accuracy** | Out of every 100 photos, how many did the model get right overall? |
| **Precision** | When the model warns *"This road is damaged!"*, how often was it actually right? *(Low precision = wasted repair trips.)* |
| **Recall** | Out of all roads that *actually are damaged*, how many did the model catch? *(Low recall = missed potholes.)* |
| **F1 Score** | A single balanced score blending Precision and Recall (best when missing damage *and* false alarms both matter). |

### Full-Dataset Comparison (`1,400` Train / `300` Val / `300` Test)

| Model | Image Size | Val Acc | Val F1 | Test Acc | Test Precision | Test Recall | Test F1 | MLflow Run ID |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `SmallCNN` (From Scratch) | `160` | `0.5033` | `0.4291` | `0.5800` | `0.4720` | `0.4958` | `0.4836` | `dbffc1bae07e4e50b3f1049ea15243f0` |
| `ResNet18` (Pretrained Default)\* | `160` | `0.7233` | `0.6640` | **`0.7300`** | `0.6557` | `0.6723` | **`0.6639`** | `4d94f3d8a19d4aa6a8f4fb45931b7028` |
| `ResNet18` (Pretrained + Optuna Tuned) | `160` | `0.7167` | `0.6444` | `0.7267` | `0.6555` | `0.6555` | `0.6555` | `b01e0d549dfb4413b277f6cac549cdd5` |

*\*Comparability note: During early debugging, `CachedRoadDamageDataset(max_side=224)` performed a two-step resize (`600 → 224 → 160`) before evaluation switched to single-step disk resizing (`600 → 160`, matching `app/inference.py`). `SmallCNN` (`58.00%`) and `ResNet18 (Optuna Tuned)` (`72.67%`) were verified on raw disk single-step evaluation; `ResNet18 (Pretrained Default)` (`73.00%`) reflects its logged `224 → 160` pass (~0.3–0.7% resize variance). Both `src/train.py` and `src/evaluate.py` now always evaluate `test.csv` directly from original disk JPEGs.*

### Held-Out Test Confusion Matrix (`ResNet18` Optuna Tuned, `N = 300`)

| True \ Predicted | Undamaged (`0`) | Damaged (`1`) |
| :--- | ---: | ---: |
| **Undamaged (`0`)** *(181 total)* | **140** (True Negative) | **41** (False Positive) |
| **Damaged (`1`)** *(119 total)* | **41** (False Negative) | **78** (True Positive) |

- **Correct predictions:** `140 + 78 = 218 / 300` (**`72.67%`** Accuracy)
- **Precision / Recall / F1 (class `1` = damaged):** `78 / (78 + 41) =` **`0.6555`**

### Honest Experimental Findings
1. **Transfer learning was the real breakthrough:** Using pretrained `ResNet18` instead of `SmallCNN` from scratch jumped Test Accuracy by **`+14.67` percentage points** (`58.00% → 72.67%`) and Test F1 by **`+0.1719`** (`0.4836 → 0.6555`).
2. **Optuna tuning tied default `ResNet18` (did not beat it):** Default `ResNet18` (`73.00%`, `219/300`) and Optuna-tuned `ResNet18` (`72.67%`, `218/300`) differed by **1 single image out of 300** (`0.33%`). That makes sense: the 25-trial CPU search used a short 3-epoch, 40%-subsample surrogate (which is noisy), and the default settings (`lr=5e-4, bs=32, sz=160, aug=0.50`) were already close to Optuna's pick (`lr=1.62e-4, bs=32, sz=160, aug=0.49`).

---

## 11. Application and Prediction

The web app lives in [`app/main.py`](app/main.py) and [`app/inference.py`](app/inference.py). It loads the trained PyTorch model **once at startup** (using FastAPI's `lifespan` hook) so predictions stay fast without reloading `45 MB` of weights per upload.

| Endpoint | Method | What It Does |
| :--- | :---: | :--- |
| `/` | `GET` | Serves the clean browser upload page with image preview, confidence bar, and disclaimer banner |
| `/health` | `GET` | Returns `{"status": "ok", "model_loaded": true/false, "disclaimer": "..."}` |
| `/predict` | `POST` | Accepts `multipart/form-data` image (`file`), validates extension/MIME/size/corruption, and returns JSON |

**Example JSON response from `POST /predict`:**
```json
{
  "label": "damaged",
  "confidence": 0.784123,
  "probabilities": {
    "undamaged": 0.215877,
    "damaged": 0.784123
  },
  "image_size": 160,
  "disclaimer": "This is a research prototype and is not a certified road inspection."
}
```

**Built-in upload safety checks:** accepts only `.jpg`, `.jpeg`, `.png`; enforces `10 MB` cap (`HTTP 413`); rejects empty files, invalid MIME types, corrupt bytes, and Pillow decompression bombs (`HTTP 400`); returns `HTTP 503` cleanly if the model is not loaded.

*(Screenshots are not included yet because trained model weights live in Databricks rather than Git. See [Section 15](#15-how-to-run-the-project) to launch the UI locally.)*

---

## 12. Project Folder Structure

```text
P4AI-3RD/
├── app/
│   ├── main.py                # FastAPI server, HTML upload UI, /health, /predict
│   └── inference.py           # RoadDamagePredictor (loads model once, runs transforms + softmax)
├── configs/
│   └── default.yaml           # All version-controlled settings (splits, model, Optuna, Databricks)
├── docs/
│   └── report_notes.md        # Detailed viva notes & technical decision audit
├── scripts/
│   └── run_all.sh             # One-command pipeline (setup -> data -> tune -> eval -> sync -> pytest)
├── src/
│   ├── config.py              # YAML loader, schema validation, env overrides, path helpers
│   ├── databricks_setup.py    # Workspace auth, experiment folder creation, Volume check
│   ├── dataset.py             # PyTorch Dataset, train/eval transforms, balanced class weights
│   ├── evaluate.py            # Full comparison training, MLflow reload, single-pass test evaluation
│   ├── models.py              # SmallCNN (from scratch) & ResNet18 (transfer learning)
│   ├── prepare_data.py        # Figshare HTTP Range XML audit, binary labels, 70/15/15 split
│   ├── sync_outputs.py        # Unity Catalog Volume upload/download & MLflow artifact sync
│   ├── train.py               # Training loop, AdamW, early stopping on val F1, MLflow logging
│   ├── tune.py                # 25-trial Optuna TPE search with nested MLflow + CSV checkpointing
│   └── utils.py               # Seeding, device selection, binary metrics, confusion matrix plots
├── tests/
│   ├── test_config.py         # Config schema validation, env overrides, Databricks path tests
│   ├── test_dataset.py        # Dataset shapes, determinism, class weights, model logits tests
│   ├── test_inference.py      # Predictor probabilities & FastAPI upload validation tests
│   └── test_prepare_data.py   # PASCAL VOC XML parsing & split leakage tests
├── .env.example               # Safe template for Databricks environment variables
├── .gitignore                 # Blocks .env, .venv, data/, outputs/, weights, caches, logs
├── pytest.ini                 # Pytest path configuration
├── requirements.txt           # Pinned Python dependencies (CPU PyTorch index included)
└── README.md
```

---

## 13. Technologies Used

| Technology | Why We Used It |
| :--- | :--- |
| **Python 3.12** | Clean, widely supported ecosystem for ML and web APIs |
| **PyTorch & Torchvision** | Building, fine-tuning, and running `SmallCNN` and `ResNet18` locally on CPU/GPU |
| **Optuna** | Smart Bayesian hyperparameter tuning (`TPESampler`) without slow grid searches |
| **MLflow** | Recording parameters, epoch curves, confusion matrices, and reproducible model artifacts |
| **Databricks & Unity Catalog** | Remote experiment tracking and durable cloud Volume storage (zero large files in Git) |
| **FastAPI & Uvicorn** | Lightweight async web API + upload UI that loads the model once at startup |
| **Pillow & NumPy & Pandas** | Safe image decoding, tensor prep, CSV split tables, and Optuna trial logs |
| **scikit-learn** | Stratified splitting, precision/recall/F1, and confusion matrix calculations |
| **Matplotlib** | Saving confusion matrix PNG figures logged to MLflow |
| **Requests & remotezip** | Streaming specific XMLs & images from Figshare without downloading 13.26 GB |
| **PyYAML & python-dotenv** | Clean separation between public YAML settings and private `.env` secrets |
| **Pytest & httpx** | Automated unit and FastAPI integration testing |

---

## 14. Installation and Setup

### Prerequisites
- **Python 3.12** recommended (check with `py -3.12 --version` on Windows or `python3.12 --version` on Linux/macOS)
- Internet access for installing packages, downloading RDD2022 images, and connecting to Databricks
- A free or team **Databricks** workspace with a Unity Catalog Volume (needed only for cloud tracking/sync steps)

### Virtual Environment & Dependencies

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

**Linux / macOS:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Environment Variables (`.env`)

Open your private `.env` copy (blocked by `.gitignore` — **never commit it**) and replace the placeholders:

```env
DATABRICKS_HOST=https://<your-workspace>.cloud.databricks.com
DATABRICKS_TOKEN=<your_databricks_personal_access_token>
DATABRICKS_USER=<your_email@example.com>
# Optional alternative to HOST/TOKEN:
# DATABRICKS_CONFIG_PROFILE=DEFAULT

CATALOG=workspace
SCHEMA=default
VOLUME=road_damage
```

---

## 15. How to Run the Project

### Option A: Single-Command Full Pipeline (Bash / Git Bash / Linux / macOS)

```bash
bash scripts/run_all.sh
```

This checks for `.env`, verifies Databricks, prepares splits, runs Optuna, evaluates all three models on the test set, downloads the final model to `./outputs/`, and runs `pytest`.

### Option B: Step-by-Step Commands

```bash
# 1. Test Databricks login, experiment folder, and Unity Catalog Volume access
python -m src.databricks_setup

# 2. Audit RDD2022 XMLs, extract 2,000 images, build 70/15/15 splits, upload to Volume
python -m src.prepare_data

# 3. Train one model directly (supports --model small_cnn|resnet18, --epochs, --lr, etc.)
python -m src.train --model resnet18 --save-best

# 4. Run or resume the 25-trial Optuna search (logs nested runs + Volume CSV)
python -m src.tune

# 5. Train comparison baselines, reload logged MLflow models, evaluate once on test set
python -m src.evaluate

# 6. Download final model & metrics from Databricks into ./outputs/
python -m src.sync_outputs --action download

# 7. Check Volume contents anytime
python -m src.sync_outputs --action status

# 8. Run the automated test suite
python -m pytest -v

# 9. Start the FastAPI web app locally
uvicorn app.main:app --host 127.0.0.1 --port 7860
```

Then open **`http://127.0.0.1:7860`** in your browser. (API docs are also available at `http://127.0.0.1:7860/docs`.)

---

## 16. Common Errors and Troubleshooting

- **`Environment variable DATABRICKS_USER is missing or empty`:**  
  Copy `.env.example` to `.env` in the repository root and set `DATABRICKS_USER`, `DATABRICKS_HOST`, and `DATABRICKS_TOKEN`.
- **Databricks connection or `403` authentication failure:**  
  Verify your personal access token has not expired, your `DATABRICKS_HOST` starts with `https://`, and your Unity Catalog Volume `/Volumes/<CATALOG>/<SCHEMA>/<VOLUME>` exists and grants read/write permission.
- **Figshare dataset download error or `403 ExpiredToken`:**  
  Figshare uses short-lived (~10 s) presigned redirect URLs. `RefreshingRemoteSlice` refreshes them automatically, so temporary glitches usually resolve on retry. If the network drops, re-run `python -m src.prepare_data` (already-downloaded files are skipped).
- **`No model artifacts found in 'outputs/final_model'` when starting FastAPI:**  
  Run `python -m src.sync_outputs --action download` (or pass `--run-id <MLFLOW_RUN_ID>`) first. If `.env` contains valid Databricks credentials, `RoadDamagePredictor.from_outputs()` also attempts to download them automatically on boot.
- **Dependency or PyTorch install errors:**  
  Use Python **3.12** inside a clean virtual environment (`.venv`). Notice `requirements.txt` uses PyTorch's CPU wheel index so laptops without NVIDIA GPUs avoid multi-GB CUDA downloads.
- **Port `7860` already in use:**  
  Start Uvicorn on another port, e.g., `uvicorn app.main:app --host 127.0.0.1 --port 8000`.
- **`tests/` errors mentioning `No module named 'torch'` or `'remotezip'`:**  
  Make sure your `.venv` is activated before running `pytest` — pure-Python tests (`tests/test_config.py`) run with just `pytest` + `PyYAML`, while dataset, model, and inference tests require the packages in `requirements.txt`.

---

## 17. Project Limitations

1. **Binary labels hide severity:** Minor hairline cracks (`D00`) and dangerous potholes (`D40`) both map to `"damaged"`. Real road crews need multi-class detection and severity scoring.
2. **Low input resolution (`160×160`):** Shrinking `600×600`+ road images for laptop CPU speed blurs thin cracks, contributing to the **41 missed damaged photos** (`FN = 41`) on the test set.
3. **Domain shift:** Trained only on daytime smartphone/dashcam photos from Czech Republic and India. Performance can drop at night, in rain/snow, or with different camera angles.
4. **Same-country frame similarity:** With only 2 countries (`< 3`), random stratified splitting can place nearby road segments into both train and test sets, slightly inflating test scores compared to unseen countries.
5. **Research prototype only:** Never use this tool as a certified road safety inspection or automated dispatch system without qualified human verification.

---

## 18. Future Improvements

- Upgrade from binary classification to **multi-class object detection** (e.g., YOLO or Faster R-CNN) to draw boxes and distinguish `D00`, `D10`, `D20`, and `D40`.
- Test **higher resolutions** (`224×224` or `320×320`) on a free GPU (such as Colab or Kaggle) to recover thin hairline cracks.
- Add a **third unseen country** (e.g., Japan or Norway) as a strict out-of-country generalization test.
- Experiment with **focal loss**, threshold tuning on Validation F1, and **Grad-CAM heatmaps** so users can see *where* the model spotted damage.
- Add a GitHub Actions CI workflow once lightweight mock tests are separated from heavy PyTorch wheels.

---

## 19. Learning Outcomes

- Building an auditable, **leakage-free** computer vision dataset straight from PASCAL VOC XMLs over HTTP Range streaming.
- Understanding why **transfer learning** (`ResNet18`) beats a scratch CNN (`SmallCNN`) by `+14.67%` accuracy on modest data.
- Handling class imbalance honestly with **class weights** and **F1-based early stopping** instead of relying on raw accuracy.
- Running resumable **Optuna** searches with **MLflow** nested runs and **Unity Catalog** storage without cloud-SQLite locking bugs.
- Packaging a PyTorch model behind a safe, validated **FastAPI** web interface with matching train/serve transforms.

---

## 20. Frequently Asked Questions

- **Why not deploy this PyTorch backend on Vercel serverless?**  
  Vercel serverless functions cap unzipped bundles at `250 MB` and restart between requests. CPU PyTorch + Torchvision + a `45 MB` ResNet18 checkpoint exceed `450 MB`, so a persistent container host (such as Docker on Render, Railway, or Hugging Face Spaces) fits far better.
- **Why did Optuna not beat default `ResNet18`?**  
  Default settings were already very close to Optuna's winning pick, and the 3-epoch 40%-subsample search was noisier than 8–10 full-dataset epochs. The `0.33%` gap is literally **1 image out of 300**.
- **Why use CSV checkpointing instead of SQLite for Optuna?**  
  Cloud object storage (Unity Catalog Volumes / S3) does not support POSIX byte-range locks required by SQLite WAL mode, causing corrupt databases or lock errors. Exporting `trials_dataframe()` to CSV is portable and lock-free.
- **Do I need a GPU to run this project?**  
  No — everything was trained and tested on a standard laptop CPU, and `src/utils.py` automatically uses `CUDA` or Apple `MPS` if present.
- **Why aren't images or trained `.pt` weights in GitHub?**  
  Datasets and model weights are large binary files. `.gitignore` keeps the repo lightweight while Databricks Unity Catalog stores them safely.

---

## 21. Simple Technical Glossary

| Term | Plain-English Meaning |
| :--- | :--- |
| **Binary Classification** | Sorting photos into two buckets — here: `damaged` or `undamaged`. |
| **CNN (Convolutional Neural Network)** | A type of AI built for images that learns to spot edges, textures, shapes, and patterns. |
| **Transfer Learning** | Reusing visual knowledge a model learned on millions of general photos (`ImageNet`) instead of starting from zero. |
| **Freezing Layers** | Locking early parts of a pretrained network so they stay stable while later layers adapt to road damage. |
| **Epoch** | One complete pass through all training photos. |
| **Loss Function** | A score measuring how wrong the model's guesses are — training tries to shrink it. |
| **Class Weights** | Giving rarer examples a louder voice during training so the model doesn't ignore them. |
| **Early Stopping** | Stopping training once validation performance stops improving, preventing memorization (*overfitting*). |
| **Data Augmentation** | Slightly cropping, flipping, or adjusting brightness during training so the model handles varied lighting. |
| **Hyperparameter** | A knob *you* set before training (like learning rate, batch size, or image size). |
| **Optuna** | A smart search tool that tests hyperparameter combinations and learns from earlier trials. |
| **MLflow** | An experiment tracker that logs settings, scores, charts, and saved models automatically. |
| **Unity Catalog Volume** | Databricks' cloud folder for storing datasets, CSV logs, metrics, and trained models outside Git. |
| **Confusion Matrix** | A 2×2 scorecard showing true positives, true negatives, false alarms, and missed detections. |
| **F1 Score** | A single score balancing Precision (accuracy of warnings) and Recall (how many real damages were caught). |
| **Softmax** | Math step converting raw model scores into percentages that add up to `100%`. |
| **FastAPI** | A fast Python web framework that serves both the upload page and the `/predict` JSON endpoint. |
| **PASCAL VOC XML** | A standard text file format listing bounding boxes and class codes inside an image. |

---

## 22. Contributors and Acknowledgements

- **Contributors:** **Umama (`Umama2007`)** & **Aiza Kashif (`aizahhhh`)** — see `git log` for full commit history.
- **Dataset:** **RDD2022** (*Multi-National Road Damage Dataset*, CRDDC'2022) by Sekilab / Arya et al., hosted on Figshare under **CC BY 4.0** — DOI: [`10.6084/m9.figshare.21431547.v1`](https://doi.org/10.6084/m9.figshare.21431547).
- **Frameworks & Tools:** PyTorch, Torchvision (`IMAGENET1K_V1` pretrained `ResNet18`), Optuna, MLflow, Databricks SDK & Unity Catalog, FastAPI, scikit-learn, and `pytest`.

---

## 23. License

No `LICENSE` file is currently included in this repository. All code is shared as a student research prototype pending an explicit license choice. The **RDD2022 dataset** itself is licensed separately under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
