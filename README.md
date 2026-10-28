# Smart Waste Classification Using Deep Learning and Transfer Learning

> **B.Tech CSE — Computer Vision Mini Project**  
> MobileNetV2 Transfer Learning · Streamlit Web App · 6 Waste Categories

---

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Technology Stack](#technology-stack)
3. [Project Structure](#project-structure)
4. [Quick Start](#quick-start)
5. [Dataset Setup](#dataset-setup)
6. [Training the Model](#training-the-model)
7. [Evaluating the Model](#evaluating-the-model)
8. [Running the Application](#running-the-application)
9. [Running Tests](#running-tests)
10. [Model Architecture](#model-architecture)
11. [Troubleshooting](#troubleshooting)

---

## Project Overview

This project builds an AI-powered waste classification system that identifies waste items from images and classifies them into **6 categories**: Cardboard, Glass, Metal, Paper, Plastic, and Trash.

The system uses **MobileNetV2 transfer learning** (pretrained on ImageNet) with a custom classification head, trained on the [Kaggle Garbage Classification Dataset](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification).

A **Streamlit web application** provides:
- Image upload classification with confidence scores
- Recycling guidance per waste category
- Webcam-based classification
- Model evaluation dashboard
- Session prediction history

---

## Technology Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.11 |
| Deep Learning | TensorFlow 2.15 / Keras |
| Model | MobileNetV2 (Transfer Learning) |
| Computer Vision | OpenCV 4.9, Pillow 10 |
| Web App | Streamlit 1.32 |
| Data Processing | NumPy 1.26, pandas 2.2 |
| Evaluation | scikit-learn 1.4 |
| Visualisation | Matplotlib 3.8, Plotly 5.20 |
| Testing | pytest 8.1 |

---

## Project Structure

```
smart-waste-classification/
├── app.py                        # Streamlit web application
├── requirements.txt              # Python dependencies
├── README.md
├── .gitignore
├── .env.example                  # Environment variable template
│
├── config/
│   ├── config.yaml               # Hyperparameters and paths
│   └── recycling_guidance.json   # Disposal guidance per class
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Dataset pipeline
│   ├── model.py                  # MobileNetV2 architecture
│   ├── train.py                  # Training script
│   ├── evaluate.py               # Evaluation script
│   ├── predict.py                # Inference pipeline
│   └── utils.py                  # Utility functions
│
├── scripts/
│   ├── inspect_dataset.py        # Dataset inspection tool
│   └── prepare_dataset.py        # Dataset preparation
│
├── tests/
│   ├── test_data_loader.py
│   ├── test_prediction.py
│   └── test_preprocessing.py
│
├── data/
│   └── garbage/                  # ← Place dataset here (not in Git)
│       ├── cardboard/
│       ├── glass/
│       ├── metal/
│       ├── paper/
│       ├── plastic/
│       └── trash/
│
├── models/                       # Saved weights (not in Git)
│   └── best_model.keras
│
├── outputs/                      # Training/evaluation outputs
│   ├── training_curves.png
│   ├── class_distribution.png
│   └── evaluation/
│
└── docs/
    ├── PROJECT_REPORT.md
    ├── PRESENTATION_OUTLINE.md
    ├── VIVA_QUESTIONS.md
    └── RESULTS_TEMPLATE.md
```

---

## Quick Start

### Step 1 — Create and activate a virtual environment

```powershell
# From the project root directory
python -m venv venv
.\venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip
```

### Step 2 — Install dependencies

```powershell
pip install -r requirements.txt
```

> **Note:** TensorFlow 2.15 installs CPU support by default on Windows.  
> GPU (CUDA) is optional and not required.

### Step 3 — Download the dataset

1. Visit [Kaggle — Garbage Classification](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)
2. Sign in with a free Kaggle account
3. Click **Download** to get `archive.zip`
4. Extract it so the folder structure is:

```
data/
  garbage/
    cardboard/    ← contains *.jpg images
    glass/
    metal/
    paper/
    plastic/
    trash/
```

If Kaggle extracts into a nested folder (e.g., `Garbage classification/`), the data loader handles this automatically.

#### Alternative: Kaggle API (optional)

```powershell
pip install kaggle

# Place kaggle.json (from your Kaggle account settings) in:
# C:\Users\<YourName>\.kaggle\kaggle.json

kaggle datasets download -d asdasdasasdas/garbage-classification
Expand-Archive -Path garbage-classification.zip -DestinationPath data
```

---

## Dataset Setup

### Inspect the dataset

```powershell
python scripts/inspect_dataset.py
```

Expected output (after download):
```
============================================================
  DATASET INSPECTION REPORT
============================================================
  Dataset root : data/garbage
  Total images : ~2527
  Valid images : ~2527
------------------------------------------------------------
  Class         Total    Valid  Invalid
------------------------------------------------------------
  cardboard       403      403        0
  glass           501      501        0
  metal           410      410        0
  paper           594      594        0
  plastic         482      482        0
  trash           137      137        0
============================================================

  ✅  Dataset looks healthy
```

### Save the class distribution chart

```powershell
python scripts/inspect_dataset.py --save_chart
```

---

## Training the Model

```powershell
# Default settings (from config/config.yaml)
python -m src.train

# Override epochs and batch size
python -m src.train --epochs 20 --batch_size 16

# Skip fine-tuning phase
python -m src.train --no_fine_tuning
```

Training produces:
- `models/best_model.keras` — best validation accuracy checkpoint
- `models/class_names.json` — class index mapping
- `outputs/training_curves.png` — accuracy and loss plots
- `outputs/training_summary.json` — summary metrics
- `outputs/training_history.json` — epoch-by-epoch metrics

**Expected training time (CPU only):**
- Phase 1 (head only, 25 epochs): ~2–4 hours on CPU
- Phase 2 (fine-tuning, 15 epochs): ~2–3 hours on CPU

**To reduce training time:**
Edit `config/config.yaml` and reduce `training.epochs` and `fine_tuning.epochs`.

---

## Evaluating the Model

```powershell
python -m src.evaluate
```

Outputs saved to `outputs/evaluation/`:
- `evaluation_summary.json` — all metrics as JSON
- `classification_report.txt` — per-class metrics
- `confusion_matrix_normalised.png`
- `confusion_matrix.png`
- `roc_curves.png`

---

## Running the Application

```powershell
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

**Pages:**
- 🏠 **Home** — System status, categories overview, how it works
- 🔍 **Classify Image** — Upload and classify waste images
- 📷 **Webcam** — Camera-based classification
- 📊 **Model Evaluation** — Dashboard with real metrics
- 📜 **Prediction History** — Session prediction log
- ℹ️ **About** — Project documentation

If the model is not trained, the app shows a friendly setup guide.

---

## Running Tests

```powershell
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=term-missing -v

# Run a specific test file
pytest tests/test_preprocessing.py -v
```

**Tests that run without the dataset:**
- All `test_preprocessing.py` tests ✅
- All `test_prediction.py` tests ✅
- `TestConfigLoading` in `test_data_loader.py` ✅
- `TestMissingDataset` in `test_data_loader.py` ✅

**Tests that require the dataset:**
- `TestDataLoaderInspection`, `TestDataLoaderCollect`, `TestDataLoaderSplit`

---

## Model Architecture

```
Input Layer          (224, 224, 3)
       ↓
MobileNetV2 Base     ImageNet pretrained, ~2.3M params
  Phase 1: frozen
  Phase 2: upper layers unfrozen
       ↓
GlobalAveragePooling2D
       ↓
Dense(128, relu)
BatchNormalisation
Dropout(0.3)
       ↓
Dense(6, softmax)    Output: [cardboard, glass, metal, paper, plastic, trash]
```

**Training strategy:**
- **Phase 1:** Freeze base, train head with Adam (lr=0.001)
- **Phase 2:** Unfreeze top ~55 layers, fine-tune with Adam (lr=0.0001)

**Callbacks:** EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'tensorflow'`
```powershell
pip install tensorflow==2.15.0
```

### `Could not load dynamic library 'cudart64'` (on CPU-only machine)
This is a warning, not an error. TensorFlow will use CPU automatically.  
Suppress it by setting: `$env:TF_CPP_MIN_LOG_LEVEL = "2"`

### Model not found when launching the app
Train the model first: `python -m src.train`

### Dataset not found
Ensure images are at `data/garbage/cardboard/*.jpg` etc.  
Run `python scripts/inspect_dataset.py` to verify.

### `numpy` compatibility error with TensorFlow
Ensure NumPy 1.26.x is installed: `pip install numpy==1.26.4`

### Streamlit port conflict
```powershell
streamlit run app.py --server.port 8502
```

### `PIL.UnidentifiedImageError` for some images
Corrupted images in the dataset. Run `python scripts/inspect_dataset.py` to identify them and remove or replace them.

### `pytest` can't find `src` module
Run pytest from the project root with the venv active:
```powershell
cd "path\to\project"
.\venv\Scripts\Activate.ps1
pytest tests/ -v
```

---

## Academic Notes

- **No fake metrics** — evaluation metrics are only shown after actual training and evaluation.
- **No data leakage** — train/val/test splits are created with stratification and checked for overlap.
- **Test set isolation** — the test set is never used during model selection or hyperparameter tuning.
- **Reproducibility** — all random operations use the seed from `config.yaml`.

---

*For detailed academic documentation, see `docs/PROJECT_REPORT.md`.*
