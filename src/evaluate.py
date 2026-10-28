"""
src/evaluate.py
Evaluation script for the trained Smart Waste Classification model.

Usage
-----
  python -m src.evaluate

Computes and saves:
  - Test accuracy
  - Per-class precision, recall, F1-score (macro and weighted)
  - Classification report (text)
  - Confusion matrix (image)
  - Optional ROC-AUC (one-vs-rest) when sklearn supports it
  - Evaluation summary JSON

All outputs go to outputs/evaluation/.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from src.utils import ensure_dir, get_project_root, load_class_names, load_config, logger

PROJECT_ROOT = get_project_root()


# ──────────────────────────────────────────────────────────────
# Confusion matrix plot
# ──────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: "np.ndarray",
    class_names: list[str],
    output_dir: Path,
    normalize: bool = True,
) -> None:
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        logger.warning("matplotlib/seaborn not available — skipping confusion matrix plot.")
        return

    if normalize:
        cm_plot = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
        title = "Normalised Confusion Matrix"
    else:
        cm_plot = cm
        fmt = "d"
        title = "Confusion Matrix"

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    fname = "confusion_matrix_normalised.png" if normalize else "confusion_matrix.png"
    plt.savefig(output_dir / fname, dpi=150, bbox_inches="tight")
    logger.info("Saved confusion matrix to %s", output_dir / fname)
    plt.close()


# ──────────────────────────────────────────────────────────────
# ROC-AUC plot
# ──────────────────────────────────────────────────────────────

def compute_roc_auc(
    y_true: "np.ndarray",
    y_prob: "np.ndarray",
    class_names: list[str],
    output_dir: Path,
) -> dict[str, float] | None:
    """Compute and plot one-vs-rest ROC curves. Returns AUC dict or None."""
    try:
        from sklearn.metrics import auc, roc_curve
        from sklearn.preprocessing import label_binarize
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("scikit-learn/matplotlib not available — skipping ROC-AUC.")
        return None

    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    auc_scores: dict[str, float] = {}
    fig, ax = plt.subplots(figsize=(9, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, n_classes))
    for i, (cls, color) in enumerate(zip(class_names, colors)):
        if y_bin[:, i].sum() == 0:
            logger.warning("No positive samples for class '%s' — skipping ROC.", cls)
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        auc_scores[cls] = float(roc_auc)
        ax.plot(fpr, tpr, color=color, lw=1.5,
                label=f"{cls} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-Rest ROC Curves", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curves.png", dpi=150, bbox_inches="tight")
    logger.info("Saved ROC curves to %s", output_dir / "roc_curves.png")
    plt.close()

    return auc_scores


# ──────────────────────────────────────────────────────────────
# Main evaluation function
# ──────────────────────────────────────────────────────────────

def evaluate(config_path: str | Path | None = None) -> dict:
    """
    Evaluate the best saved model on the held-out test set.

    Returns
    -------
    dict containing all computed evaluation metrics.

    Raises
    ------
    FileNotFoundError  If the model or dataset is missing.
    """
    from sklearn.metrics import (
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        accuracy_score,
    )
    import tensorflow as tf

    cfg = load_config(config_path)
    paths_cfg = cfg["paths"]
    output_dir = ensure_dir(PROJECT_ROOT / paths_cfg["outputs_dir"] / "evaluation")

    logger.info("=" * 60)
    logger.info("  Smart Waste Classification — Evaluation")
    logger.info("=" * 60)

    # ── Load model ───────────────────────────────────────────
    model_path = PROJECT_ROOT / paths_cfg["best_model"]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Run training first: python -m src.train"
        )
    logger.info("Loading model from %s", model_path)
    model = tf.keras.models.load_model(str(model_path))

    # ── Load class names ─────────────────────────────────────
    class_names = load_class_names()
    num_classes = len(class_names)
    logger.info("Classes: %s", class_names)

    # ── Load test data ───────────────────────────────────────
    from src.data_loader import DataLoader
    loader = DataLoader(config_path)
    logger.info("Loading test data …")
    X_test, y_test = loader.load_test_arrays()

    if len(X_test) == 0:
        raise RuntimeError("Test set is empty. Check dataset path and splits.")

    logger.info("Test samples: %d", len(X_test))

    # ── Run inference ─────────────────────────────────────────
    logger.info("Running inference on test set …")
    y_prob = model.predict(X_test, verbose=1)       # shape (N, num_classes)
    y_pred = np.argmax(y_prob, axis=1)              # integer predictions

    # ── Core metrics ──────────────────────────────────────────
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    macro_precision = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_test, y_pred, average="macro", zero_division=0))

    cls_report = classification_report(
        y_test, y_pred,
        target_names=class_names,
        zero_division=0,
        output_dict=False,
    )
    cls_report_dict = classification_report(
        y_test, y_pred,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )

    cm = confusion_matrix(y_test, y_pred)

    logger.info("\nClassification Report:\n%s", cls_report)
    logger.info("Test Accuracy  : %.4f", acc)
    logger.info("Macro F1       : %.4f", macro_f1)
    logger.info("Weighted F1    : %.4f", weighted_f1)

    # ── ROC-AUC ─────────────────────────────────────────────
    auc_scores = compute_roc_auc(y_test, y_prob, class_names, output_dir)

    # ── Plots ────────────────────────────────────────────────
    plot_confusion_matrix(cm, class_names, output_dir, normalize=True)
    plot_confusion_matrix(cm, class_names, output_dir, normalize=False)

    # ── Save text report ─────────────────────────────────────
    report_path = output_dir / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(f"Smart Waste Classification — Evaluation Report\n")
        fh.write("=" * 60 + "\n\n")
        fh.write(f"Test Accuracy  : {acc:.4f}\n")
        fh.write(f"Macro F1       : {macro_f1:.4f}\n")
        fh.write(f"Weighted F1    : {weighted_f1:.4f}\n")
        fh.write(f"Macro Precision: {macro_precision:.4f}\n")
        fh.write(f"Macro Recall   : {macro_recall:.4f}\n\n")
        fh.write("Classification Report:\n")
        fh.write(cls_report)
        if auc_scores:
            fh.write("\n\nPer-Class ROC-AUC:\n")
            for cls, score in auc_scores.items():
                fh.write(f"  {cls:<12}: {score:.4f}\n")
    logger.info("Saved classification report to %s", report_path)

    # ── Save JSON summary ─────────────────────────────────────
    eval_summary = {
        "test_accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "num_test_samples": int(len(y_test)),
        "class_names": class_names,
        "per_class_metrics": {
            cls: {
                "precision": float(cls_report_dict[cls]["precision"]),
                "recall": float(cls_report_dict[cls]["recall"]),
                "f1_score": float(cls_report_dict[cls]["f1-score"]),
                "support": int(cls_report_dict[cls]["support"]),
            }
            for cls in class_names
            if cls in cls_report_dict
        },
        "confusion_matrix": cm.tolist(),
        "roc_auc": auc_scores or {},
    }

    summary_path = output_dir / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(eval_summary, fh, indent=2)
    logger.info("Saved evaluation summary to %s", summary_path)

    logger.info("=" * 60)
    logger.info("  Evaluation complete! Results saved to %s", output_dir)
    logger.info("=" * 60)

    return eval_summary


# ──────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate the trained waste classifier.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    try:
        results = evaluate(config_path=args.config)
        print(f"\n  Test Accuracy : {results['test_accuracy']:.4f}")
        print(f"  Macro F1      : {results['macro_f1']:.4f}")
        print(f"  Weighted F1   : {results['weighted_f1']:.4f}")
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
