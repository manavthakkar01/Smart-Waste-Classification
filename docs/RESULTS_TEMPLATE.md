# Results Template
## Smart Waste Classification — Experiment Record

Fill in this template after running training and evaluation.

---

## Experiment Information

| Field | Value |
|-------|-------|
| Experiment Date | [DATE] |
| Experimenter | [NAME] |
| Hardware | [CPU model / GPU model] |
| OS | [Windows 11 / etc.] |
| Python Version | [3.11.x] |
| TensorFlow Version | [2.15.0] |

---

## Dataset Statistics

Run `python scripts/inspect_dataset.py` to fill this table.

| Class | Total Images | Valid Images | Invalid/Corrupt |
|-------|-------------|--------------|-----------------|
| cardboard | | | |
| glass | | | |
| metal | | | |
| paper | | | |
| plastic | | | |
| trash | | | |
| **TOTAL** | | | |

**Split sizes:**

| Split | Samples |
|-------|---------|
| Train | |
| Validation | |
| Test | |

---

## Training Configuration

Paste final values from `config/config.yaml`:

| Hyperparameter | Value |
|----------------|-------|
| Image size | 224 × 224 |
| Batch size | |
| Phase 1 epochs (max) | |
| Phase 1 learning rate | |
| Phase 2 enabled | Yes / No |
| Phase 2 epochs (max) | |
| Phase 2 learning rate | |
| Fine-tuning from layer | |
| Dropout rate | |
| Dense units | |
| Random seed | |
| Data augmentation | Yes / No |

---

## Training Results (Phase 1 — Head Training)

| Metric | Value |
|--------|-------|
| Epochs actually run (stopped at) | |
| Best validation accuracy | |
| Best validation loss | |
| Final training accuracy | |
| Final training loss | |
| Stopping reason | EarlyStopping / Max epochs reached |
| Training time (approx.) | |

---

## Training Results (Phase 2 — Fine-Tuning)

| Metric | Value |
|--------|-------|
| Epochs actually run | |
| Best validation accuracy | |
| Best validation loss | |
| Training time (approx.) | |

---

## Test Set Evaluation Results

Run `python -m src.evaluate` to fill this table.

### Overall Metrics

| Metric | Value |
|--------|-------|
| **Test Accuracy** | |
| **Macro F1-Score** | |
| **Weighted F1-Score** | |
| Macro Precision | |
| Macro Recall | |
| Number of test samples | |

### Per-Class Metrics

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| cardboard | | | | |
| glass | | | | |
| metal | | | | |
| paper | | | | |
| plastic | | | | |
| trash | | | | |
| **Macro avg** | | | | |
| **Weighted avg** | | | | |

### Per-Class ROC-AUC (if computed)

| Class | AUC |
|-------|-----|
| cardboard | |
| glass | |
| metal | |
| paper | |
| plastic | |
| trash | |
| **Macro AUC** | |

---

## Observations and Analysis

*Fill in after reviewing results:*

### What worked well
-
-

### Surprising findings
-
-

### Classes with lowest performance and possible reasons
-
-

### Confusion matrix key observations
- Most common misclassification:
- Second most common:

---

## Output Files

Check that these files exist after training and evaluation:

- [ ] `models/best_model.keras`
- [ ] `models/class_names.json`
- [ ] `outputs/training_history.json`
- [ ] `outputs/training_summary.json`
- [ ] `outputs/training_curves.png`
- [ ] `outputs/class_distribution.png`
- [ ] `outputs/evaluation/evaluation_summary.json`
- [ ] `outputs/evaluation/classification_report.txt`
- [ ] `outputs/evaluation/confusion_matrix_normalised.png`
- [ ] `outputs/evaluation/confusion_matrix.png`
- [ ] `outputs/evaluation/roc_curves.png`

---

## Test Suite Results

Run `pytest tests/ -v` and record results:

| Test File | Tests Run | Passed | Failed | Skipped |
|-----------|-----------|--------|--------|---------|
| test_preprocessing.py | | | | |
| test_prediction.py | | | | |
| test_data_loader.py | | | | |
| **TOTAL** | | | | |

---

*This template should be completed and submitted as part of the project documentation.*
