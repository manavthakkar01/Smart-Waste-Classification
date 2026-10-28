"""
src/train.py
Training script for the Smart Waste Classification model.

Usage
-----
  # From the project root (with venv active):
  python -m src.train

  # Override config values via CLI flags:
  python -m src.train --epochs 30 --batch_size 16 --no_fine_tuning

The script:
  1. Loads and validates the dataset.
  2. Builds the MobileNetV2 transfer-learning model.
  3. Trains the classification head (Phase 1).
  4. Optionally fine-tunes upper base layers (Phase 2).
  5. Saves the best model, class names, training history, and accuracy/loss plots.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Suppress TF verbose startup messages
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# ── Project root on sys.path ────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_loader import DataLoader
from src.model import build_callbacks, build_model, enable_fine_tuning
from src.utils import ensure_dir, get_project_root, load_config, logger, save_history

PROJECT_ROOT = get_project_root()


# ──────────────────────────────────────────────────────────────
# Plotting helpers
# ──────────────────────────────────────────────────────────────

def plot_training_history(history_dict: dict, output_dir: Path) -> None:
    """Save accuracy and loss curves to output_dir."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available — skipping training plots.")
        return

    epochs = range(1, len(history_dict["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(epochs, history_dict["accuracy"], "b-o", markersize=4, label="Training")
    axes[0].plot(epochs, history_dict["val_accuracy"], "r-o", markersize=4, label="Validation")
    axes[0].set_title("Model Accuracy", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(epochs, history_dict["loss"], "b-o", markersize=4, label="Training")
    axes[1].plot(epochs, history_dict["val_loss"], "r-o", markersize=4, label="Validation")
    axes[1].set_title("Model Loss", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    save_path = output_dir / "training_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info("Saved training curves to %s", save_path)
    plt.close()


# ──────────────────────────────────────────────────────────────
# Main training function
# ──────────────────────────────────────────────────────────────

def train(
    epochs: int | None = None,
    batch_size: int | None = None,
    fine_tuning: bool | None = None,
    config_path: str | Path | None = None,
) -> dict:
    """
    Run the full training pipeline.

    Parameters
    ----------
    epochs      : override config epochs (Phase 1)
    batch_size  : override config batch size
    fine_tuning : override config fine_tuning.enabled flag
    config_path : path to config.yaml

    Returns
    -------
    dict with 'phase1_history' and optionally 'phase2_history'
    """
    cfg = load_config(config_path)
    train_cfg = cfg["training"]
    ft_cfg = cfg["fine_tuning"]
    paths_cfg = cfg["paths"]

    # Apply overrides
    if epochs is not None:
        train_cfg["epochs"] = epochs
    if batch_size is not None:
        train_cfg["batch_size"] = batch_size
    do_fine_tuning = fine_tuning if fine_tuning is not None else ft_cfg.get("enabled", True)

    output_dir = ensure_dir(PROJECT_ROOT / paths_cfg["outputs_dir"])
    model_dir = ensure_dir(PROJECT_ROOT / paths_cfg["model_dir"])

    logger.info("=" * 60)
    logger.info("  Smart Waste Classification — Training")
    logger.info("=" * 60)
    logger.info("  Epochs (Phase 1) : %d", train_cfg["epochs"])
    logger.info("  Batch size       : %d", train_cfg["batch_size"])
    logger.info("  Fine-tuning      : %s", do_fine_tuning)
    logger.info("  Output dir       : %s", output_dir)
    logger.info("=" * 60)

    # ── 1. Load datasets ─────────────────────────────────────
    loader = DataLoader(config_path)
    loader.inspect(verbose=True)
    loader.plot_class_distribution(save_path=output_dir / "class_distribution.png")

    train_ds, val_ds, test_ds, class_names = loader.build_datasets(
        batch_size=train_cfg["batch_size"]
    )
    num_classes = len(class_names)
    logger.info("Classes (%d): %s", num_classes, class_names)

    # ── 2. Build model ───────────────────────────────────────
    model = build_model(num_classes=num_classes, config_path=config_path)
    model.summary(print_fn=lambda x: logger.info(x))

    # ── 3. Phase 1 — train classification head ───────────────
    callbacks = build_callbacks(config_path)
    logger.info("Starting Phase 1 — Head-only training …")
    t0 = time.time()

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=train_cfg["epochs"],
        callbacks=callbacks,
        verbose=1,
    )
    elapsed1 = time.time() - t0
    logger.info("Phase 1 complete in %.1f seconds.", elapsed1)

    combined_history = dict(history1.history)

    # ── 4. Phase 2 — fine-tuning (optional) ─────────────────
    phase2_history = {}
    if do_fine_tuning:
        logger.info("Starting Phase 2 — Fine-tuning upper MobileNetV2 layers …")
        model = enable_fine_tuning(model, config_path=config_path)
        callbacks_ft = build_callbacks(config_path)

        t0 = time.time()
        history2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=ft_cfg.get("epochs", 15),
            callbacks=callbacks_ft,
            verbose=1,
        )
        elapsed2 = time.time() - t0
        logger.info("Phase 2 complete in %.1f seconds.", elapsed2)
        phase2_history = dict(history2.history)

        # Append phase 2 metrics to combined history
        for key, vals in phase2_history.items():
            if key in combined_history:
                combined_history[key].extend(vals)
            else:
                combined_history[key] = vals

    # ── 5. Save outputs ──────────────────────────────────────
    save_history(combined_history)
    plot_training_history(combined_history, output_dir)

    # Save a final copy of the model (the checkpoint callback already saves best)
    final_model_path = model_dir / "final_model.keras"
    model.save(str(final_model_path))
    logger.info("Saved final model to %s", final_model_path)

    # Save training summary
    summary = {
        "phase1_epochs_run": len(history1.history["accuracy"]),
        "phase1_best_val_accuracy": float(max(history1.history["val_accuracy"])),
        "phase1_best_val_loss": float(min(history1.history["val_loss"])),
        "fine_tuning_enabled": do_fine_tuning,
        "class_names": class_names,
        "num_classes": num_classes,
    }
    if phase2_history:
        summary["phase2_epochs_run"] = len(phase2_history.get("accuracy", []))
        summary["phase2_best_val_accuracy"] = float(max(phase2_history.get("val_accuracy", [0])))

    summary_path = output_dir / "training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Saved training summary to %s", summary_path)

    logger.info("=" * 60)
    logger.info("  Training complete!")
    logger.info("  Best val accuracy : %.4f", summary["phase1_best_val_accuracy"])
    logger.info("  Best model saved  : %s", model_dir / "best_model.keras")
    logger.info("  Run evaluation    : python -m src.evaluate")
    logger.info("  Launch app        : streamlit run app.py")
    logger.info("=" * 60)

    return {
        "phase1_history": dict(history1.history),
        "phase2_history": phase2_history,
        "summary": summary,
    }


# ──────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Smart Waste Classification model."
    )
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of Phase 1 training epochs (overrides config).")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Batch size (overrides config).")
    parser.add_argument("--no_fine_tuning", action="store_true",
                        help="Skip Phase 2 fine-tuning stage.")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config.yaml (default: config/config.yaml).")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        fine_tuning=not args.no_fine_tuning,
        config_path=args.config,
    )
