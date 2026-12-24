# Road Damage Classifier — PyTorch + MLflow + Optuna + Databricks

> **Disclaimer:** *This is a research prototype and is not a certified road inspection.*

Binary road-surface image classifier (`"damaged"` vs. `"undamaged"`) built with **PyTorch**, tuned with **Optuna (25 trials)**, tracked remotely on **Databricks MLflow**, backed by **Databricks Unity Catalog Volumes** for output storage, and served through a **FastAPI** web application deployable via Docker to **Hugging Face Spaces**.

- **GitHub Repository**: https://github.com/Umama2007/P4AI-3RD
- **Live Deployed Web App**: `[Deploy via Render Free Blueprint or Railway using render.yaml / railway.json — update URL here once live, e.g. https://road-damage-classifier.onrender.com]`

---

## 1. Overview & Problem Motivation

Manual visual inspection of road potholes and structural cracks is slow, subjective, and expensive. This project trains and compares:
1. **`SmallCNN` (Trained from Scratch)** — 4-block Conv-BatchNorm-ReLU-MaxPool architecture with Global Average Pooling (`~243K` parameters).
2. **`ResNet18` (`IMAGENET1K_V1` Transfer Learning)** — ImageNet-pretrained backbone with early feature extractors (`conv1..layer2`) frozen and higher-level semantic blocks (`layer3..layer4`) + a 2-class head fine-tuned.

All training runs **100% locally on laptop CPU** (with automatic `CUDA -> MPS -> CPU` device selection). Databricks is used strictly for **remote MLflow experiment tracking** and **Unity Catalog Volume artifact storage**.

---

## 2. Dataset, License & Binary Label Definition

- **Source**: Official **RDD2022 (Multi-National Road Damage Dataset, CRDDC'2022)** hosted on Figshare — DOI: [`10.6084/m9.figshare.21431547.v1`](https://doi.org/10.6084/m9.figshare.21431547).
- **License**: Creative Commons Attribution 4.0 International (**CC BY 4.0**, Sekilab / Arya et al.).
- **Subset & Extraction**: `src/prepare_data.py` verifies `HTTP 206 Partial Content` Range support on the official Figshare archive, audits **100% of ground-truth `train/` PASCAL VOC XMLs** in **Czech Republic** (`2,829` XMLs) and **India** (`7,706` XMLs), and extracts a stratified `2,000`-image multi-country dataset (`1,000` Czech + `1,000` India).
- **Binary Label Definition**:
  - **`"damaged"` (`1`)**: Image XML contains **at least one** bounding box from the 4 official structural damage classes:
    - `D00` — Longitudinal crack (`2,543` boxes across full Czech + India archives)
    - `D10` — Transverse crack (`467` boxes)
    - `D20` — Alligator crack (`2,182` boxes)
    - `D40` — Pothole (`3,384` boxes)
  - **`"undamaged"` (`0`)**: Ground-truth `train/` XML contains **zero** structural damage boxes. Non-structural legacy codes discovered during our full XML audit (`D44` paint blur: `1,062`, `D01`: `179`, `D43`: `57`, `D11`: `45`, `D50` manhole covers: `28`, `D0w0`: `1`) are excluded from `"damaged"`, and unannotated competition `test/images/` (`709` Czech + `1,959` India) are excluded completely to avoid false-negative label poisoning.
- **Splitting & Imbalance Strategy**:
  - Stratified `70 / 15 / 15` split (`seed = 42`, stratified jointly on country and binary label because 2 countries `< 3`-country threshold for country-disjoint splitting):
    - **Train**: `1,400` images (`842` undamaged `60.1%` / `558` damaged `39.9%`)
    - **Validation**: `300` images (`180` undamaged `60.0%` / `120` damaged `40.0%`)
    - **Test**: `300` images (`181` undamaged `60.3%` / `119` damaged `39.7%`)
  - **Imbalance Handling**: We use **inverse-frequency class weights** (`w_c = N / (2 * N_c)`) inside `torch.nn.CrossEntropyLoss` (`use_class_weights: true`) rather than oversampling, and perform early stopping and Optuna tuning strictly on **Validation F1** (`pos_label = 1`).

---

## 3. Databricks Tracking & Unity Catalog Storage Paths

- **Tracking URI**: `databricks` (`https://dbc-27a64857-b9db.cloud.databricks.com`)
- **Experiment Base Folder**: `/Users/2025ai264@student.uet.edu.pk/road-damage-classifier` (read dynamically from `DATABRICKS_USER`)
  - Scratch baseline experiment: `/Users/2025ai264@student.uet.edu.pk/road-damage-classifier/road-damage-baseline-scratch`
  - ResNet18 experiment: `/Users/2025ai264@student.uet.edu.pk/road-damage-classifier/road-damage-resnet18`
  - Optuna tuning experiment: `/Users/2025ai264@student.uet.edu.pk/road-damage-classifier/road-damage-optuna`
- **Unity Catalog Volume**: `/Volumes/workspace/default/road_damage/`
  - `splits/` -> `train.csv`, `val.csv`, `test.csv`, `data_summary.json`
  - `optuna/` -> `optuna_trials.csv`, `best_params.json`
  - `models/` -> `best_model.pt`, `final_run_info.json`
  - `metrics/` -> `model_comparison.csv`, `model_comparison.md`, `test_metrics.json`, `final_test_confusion_matrix.png`, `final_test_confusion_matrix.json`
- **Final Logged MLflow Model**:
  - **Final MLflow Run ID**: `b01e0d549dfb4413b277f6cac549cdd5`
  - **Logged Model Artifact URI**: `models:/m-ed972784708b4fb4bc5eeed67a5fa3cc`

---

## 4. Setup & Exact Reproducible Commands

### Prerequisites & Virtual Environment (Python 3.12)

```bash
# Windows (PowerShell)
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Environment Variables (`.env`)

Copy `.env.example` to `.env` (gitignored) and populate your credentials:

```bash
cp .env.example .env
```

Required variables in `.env`:
- `DATABRICKS_HOST=https://dbc-27a64857-b9db.cloud.databricks.com`
- `DATABRICKS_TOKEN=<your-databricks-personal-access-token>`
- `DATABRICKS_USER=2025ai264@student.uet.edu.pk`
- `CATALOG=workspace`
- `SCHEMA=default`
- `VOLUME=road_damage`

### Run Commands (Step by Step or Single Command)

```bash
# Single-command end-to-end pipeline (data prep -> Optuna -> evaluation -> download -> pytest)
bash scripts/run_all.sh

# 1. Verify Databricks connection, experiments, and Unity Catalog Volume
python -m src.databricks_setup

# 2. Download/audit RDD2022 subset, create 70/15/15 splits, and sync to Volume
python -m src.prepare_data

# 3. Train a single PyTorch model end-to-end with one command
python -m src.train --model resnet18 --save-best

# 4. Run or resume 25-trial Optuna hyperparameter search (nested MLflow runs + Volume CSV)
python -m src.tune

# 5. Train comparison baselines, reload logged MLflow model, and evaluate once on test set
python -m src.evaluate

# 6. Download final model artifact & test metrics from Databricks to ./outputs/
python -m src.sync_outputs --action download

# 7. View MLflow UI
# Remote (primary): open https://dbc-27a64857-b9db.cloud.databricks.com -> Experiments
# Local MLflow UI (if inspecting a local ./mlruns store):
mlflow ui --port 5000

# 8. Run automated unit & API tests
pytest -v

# 9. Launch FastAPI inference web application locally (http://localhost:7860)
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

---

## 5. Results: Transfer Learning Comparison, Optuna Study & Single-Pass Test Evaluation

### Best Optuna Hyperparameters (25 Trials, Parent Run `678a8558775b4917b64a26d1eb27eea8`)

After benchmarking 1 full 4-epoch trial on all 1,400 training images at `271.9s` (`4.53 min`) on laptop CPU, Optuna ran all **25 genuine trials** for `3` epochs (`early_stopping_patience = 2`) on a stratified `40%` multi-fidelity search fold (`560` train / `200` val) across `image_size in {128, 160}`, `batch_size in {16, 32, 64}`, `lr in [1e-5, 1e-2]`, and `aug_strength in [0, 1]`:

- **Winning Trial**: `#17` (18th trial, nested Run ID `d75934214fb44915ad27a2da0606afc6`)
- **`lr`**: `1.6218e-4` (`0.0001621787`)
- **`batch_size`**: `32`
- **`image_size`**: `160`
- **`aug_strength`**: `0.4867`
- **Search Validation F1**: `0.5810`

### Full-Dataset (`1,400` Train / `300` Val / `300` Test) Model Comparison

All models below were trained on **100% of the training split (`1,400` images)** with early stopping strictly on **Validation F1**.

| Model | Image Size | Val Accuracy | Val F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | MLflow Run ID |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmallCNN (From Scratch) | 160 | 0.5033 | 0.4291 | 0.5800 | 0.4720 | 0.4958 | 0.4836 | `dbffc1bae07e4e50b3f1049ea15243f0` |
| ResNet18 (Pretrained Default)* | 160 | 0.7233 | 0.6640 | 0.7300 | 0.6557 | 0.6723 | 0.6639 | `4d94f3d8a19d4aa6a8f4fb45931b7028` |
| ResNet18 (Pretrained + Optuna Tuned) | 160 | 0.7167 | 0.6444 | 0.7267 | 0.6555 | 0.6555 | 0.6555 | `b01e0d549dfb4413b277f6cac549cdd5` |

*\*Comparability & Test-History Disclosure: During initial development, the test set was evaluated more than once before we found that `CachedRoadDamageDataset(max_side=224)` applied a two-step resize (`600 -> 224 -> 160`) compared to single-step disk inference (`600 -> 160`). `SmallCNN` (`58.00%`) and the final `ResNet18 (Optuna Tuned)` (`72.67%`) were re-verified via a single pass of their reloaded MLflow artifacts on raw disk images, whereas `ResNet18 (Pretrained Default)` (`73.00%`) reflects its logged `224 -> 160` run metric (within `~0.3–0.7%` resize variance); `src/train.py` and `src/evaluate.py` now enforce raw-disk single-pass evaluation for all runs.*

### Key Experimental Findings (Transfer Learning vs. Hyperparameter Tuning)

1. **Transfer learning produced a large, decisive gain**: Fine-tuning ImageNet-pretrained `ResNet18` improved held-out **Test Accuracy by `+14.67` percentage points** (`58.00% -> 72.67%` on identical raw-disk single-pass evaluation) and **Test F1 by `+0.1719`** (`0.4836 -> 0.6555`) compared to training `SmallCNN` from scratch on 1,400 images.
2. **Optuna tuning did not improve test performance over default ResNet18**: Default `ResNet18` achieved `73.00%` test accuracy (`0.6639` F1) while the Optuna-tuned `ResNet18` achieved `72.67%` test accuracy (`0.6555` F1) — a difference of **1 test image out of 300 (`0.33%`)**. Two factors explain this flat tuning outcome: (a) the 25-trial CPU study used a short 3-epoch, 40%-subsample (`200`-image validation) surrogate whose noisy rankings do not guarantee improvement at 8 full-dataset epochs, and (b) the hand-chosen default hyperparameters (`lr = 5e-4, batch_size = 32, image_size = 160, aug_strength = 0.50`) were already very close to Optuna's winning configuration (`lr = 1.62e-4, batch_size = 32, image_size = 160, aug_strength = 0.49`).

### Held-Out Test Confusion Matrix (Reloaded Final MLflow Model `b01e0d549dfb4413b277f6cac549cdd5`)

Evaluated once on the `300`-image held-out test set (`181` undamaged, `119` damaged):
- **Correct Predictions**: `140 + 78 = 218 / 300 = 72.67%` Accuracy
- **Precision**: `78 / (78 + 41) = 78 / 119 = 0.6555`
- **Recall**: `78 / (78 + 41) = 78 / 119 = 0.6555`
- **F1 Score**: `0.6555`

| True \ Predicted | Undamaged (`0`) | Damaged (`1`) |
| --- | ---: | ---: |
| **Undamaged (`0`)** | **140** (TN) | **41** (FP) |
| **Damaged (`1`)** | **41** (FN) | **78** (TP) |

---

## 6. Public Publishing & Deployment Commands (GitHub + Hugging Face Spaces)

### Push to Public GitHub (`Umama2007/road-damage-classifier`)

```powershell
gh auth login -h github.com
gh repo create Umama2007/road-damage-classifier --public --source=. --remote=origin --push
```

### Deploy Public Web App (Render Free Tier, Railway, or Hugging Face Spaces PRO)

Because Hugging Face Spaces now requires a paid **PRO** subscription to host Docker/Gradio CPU containers (`402 Payment Required` on free accounts), this repository includes ready-to-deploy configurations for **Render (Free Tier)**, **Railway**, and **Hugging Face Spaces**:

1. **Render (100% Free Docker Web Service via [`render.yaml`](render.yaml))**:
   - Open https://dashboard.render.com -> **New +** -> **Blueprint** (or **Web Service**) and select `Umama2007/P4AI-3RD`.
   - Choose the **Free** plan and enter `DATABRICKS_HOST`, `DATABRICKS_TOKEN`, and `DATABRICKS_USER` (`CATALOG=workspace`, `SCHEMA=default`, `VOLUME=road_damage` are pre-filled in `render.yaml`).
   - On container boot, [`app/inference.py`](app/inference.py) automatically downloads the logged MLflow model from Databricks into `/app/outputs/` and serves the app at `https://road-damage-classifier-<id>.onrender.com`.
2. **Railway (via [`railway.json`](railway.json) and installed `railway` CLI)**:
   ```powershell
   railway login
   railway init
   railway up
   railway domain
   ```
3. **Hugging Face Spaces (if using a PRO account)**:
   ```powershell
   .\.venv\Scripts\activate
   python scripts/deploy_hf_space.py --space-name road-damage-classifier
   ```

### Why Vercel Serverless Is Unsuitable for the PyTorch Backend
- **Bundle Size Limit**: Vercel AWS Lambda serverless functions enforce a strict **250 MB unzipped deployment bundle limit**, whereas CPU `torch` + `torchvision` + scientific dependencies + a `45 MB` `ResNet18` checkpoint exceed **450–600 MB**.
- **Cold-Start Deserialization**: Ephemeral serverless invocations tear down between requests, forcing repeated `45 MB` weight loads into RAM and multi-second cold starts instead of loading weights **once at process startup** (`FastAPI lifespan`).
- **Persistent Container Fit**: Container hosts like **Hugging Face Spaces (Docker)**, **Render**, or **Railway** keep the Uvicorn worker warm in memory on port `7860` with zero bundle-size failure. (If a Vercel frontend is ever used, it should only host static HTML/JS calling the Hugging Face Spaces `/predict` URL.)

---

## 7. Limitations & Ethical / Safety Notice

1. **Binary Granularity**: Collapsing `D00`, `D10`, `D20`, and `D40` into a single `"damaged"` class treats minor longitudinal cracks and deep axle-breaking potholes equally; municipal repair triage ultimately needs multi-class object detection + severity estimation.
2. **Resolution & Fine Hairline Cracks**: Resizing dashboard photos (`600x600` / `720x720`) down to `160x160` for laptop CPU speed blurs sub-pixel hairline cracks (`D00`/`D10`), explaining part of the false-negative rate (`FN = 41`).
3. **Geographic & Camera Domain Shift**: Trained on Czech Republic and India daytime smartphone/dashboard imagery; performance will degrade at night, in heavy rain/snow, or under different camera mounting angles.
4. **Intra-Country Frame Similarity**: With 2 countries (`< 3`), stratified random splitting can place nearby frames from the same highway survey into train and test sets; evaluating on a completely unseen third country (e.g., Norway or Japan) is recommended before field trials.
5. **Prototype Notice**: **This is a research prototype and is not a certified road inspection.** Decisions impacting public road safety must be verified by qualified civil engineers.
