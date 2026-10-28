"""
src/data_loader.py
Dataset inspection, validation, splitting, augmentation, and tf.data pipeline
for the Smart Waste Classification project.

Expected dataset layout
-----------------------
data/
  garbage/
    cardboard/  *.jpg *.jpeg *.png …
    glass/
    metal/
    paper/
    plastic/
    trash/

The loader also handles a one-level nested layout such as:
  data/
    garbage/
      Garbage classification/
        cardboard/ …

Usage
-----
>>> from src.data_loader import DataLoader
>>> dl = DataLoader()
>>> info = dl.inspect()
>>> train_ds, val_ds, test_ds = dl.build_datasets()
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np

from src.utils import (
    SUPPORTED_EXTENSIONS,
    ensure_dir,
    get_project_root,
    is_valid_image,
    load_config,
    logger,
    save_class_names,
)

PROJECT_ROOT = get_project_root()


class DataLoader:
    """
    Handles all data-related tasks: discovery, validation, splitting,
    augmentation, and tf.data pipeline construction.
    """

    def __init__(self, config_path: str | Path | None = None):
        self.cfg = load_config(config_path)
        self.dataset_cfg = self.cfg["dataset"]
        self.paths_cfg = self.cfg["paths"]
        self.aug_cfg = self.cfg["augmentation"]

        self.image_size: tuple[int, int] = tuple(self.dataset_cfg["image_size"])  # (H, W)
        self.expected_classes: list[str] = self.dataset_cfg["classes"]
        self.random_seed: int = self.dataset_cfg["random_seed"]
        self.val_split: float = self.dataset_cfg["val_split"]
        self.test_split: float = self.dataset_cfg["test_split"]

        # Resolve dataset root — supports env override
        env_root = os.environ.get("DATASET_ROOT")
        if env_root:
            self.dataset_root = Path(env_root)
        else:
            self.dataset_root = PROJECT_ROOT / self.paths_cfg["dataset_root"]

        self.class_names: list[str] = []
        self.class_to_index: dict[str, int] = {}

    # ──────────────────────────────────────────────────────────
    # Dataset discovery
    # ──────────────────────────────────────────────────────────

    def find_class_directories(self) -> dict[str, Path]:
        """
        Walk the dataset root to find class directories.

        Supports:
        - data/garbage/{class}/
        - data/garbage/{any_parent}/{class}/   (one extra nesting level)

        Returns
        -------
        dict mapping lowercase class name -> Path
        """
        if not self.dataset_root.exists():
            raise FileNotFoundError(
                f"Dataset root not found: {self.dataset_root}\n\n"
                "Please download the Garbage Classification dataset from:\n"
                "  https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification\n"
                "and extract it so that:\n"
                f"  {self.dataset_root}/cardboard/  (and other classes) exist."
            )

        found: dict[str, Path] = {}

        # Direct children
        for child in self.dataset_root.iterdir():
            if child.is_dir() and child.name.lower() in self.expected_classes:
                found[child.name.lower()] = child

        # One level deeper
        if len(found) < len(self.expected_classes):
            for child in self.dataset_root.iterdir():
                if child.is_dir():
                    for grandchild in child.iterdir():
                        name = grandchild.name.lower()
                        if grandchild.is_dir() and name in self.expected_classes and name not in found:
                            found[name] = grandchild

        return found

    # ──────────────────────────────────────────────────────────
    # Inspection / validation
    # ──────────────────────────────────────────────────────────

    def inspect(self, verbose: bool = True) -> dict:
        """
        Inspect the dataset and return a summary dict.

        Parameters
        ----------
        verbose : If True, print a formatted report to stdout.

        Returns
        -------
        dict with keys:
          dataset_root, class_dirs, counts, total, missing_classes,
          invalid_images, valid_counts
        """
        class_dirs = self.find_class_directories()

        counts: dict[str, int] = {}
        valid_counts: dict[str, int] = {}
        invalid_images: dict[str, list[str]] = {}

        for cls in sorted(self.expected_classes):
            if cls not in class_dirs:
                counts[cls] = 0
                valid_counts[cls] = 0
                invalid_images[cls] = []
                continue

            cls_path = class_dirs[cls]
            all_files = [
                f for f in cls_path.iterdir()
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
            ]
            counts[cls] = len(all_files)

            valid = []
            invalid = []
            for f in all_files:
                if is_valid_image(f):
                    valid.append(f)
                else:
                    invalid.append(str(f))

            valid_counts[cls] = len(valid)
            invalid_images[cls] = invalid

        missing = [c for c in self.expected_classes if c not in class_dirs]
        total = sum(counts.values())
        total_valid = sum(valid_counts.values())

        summary = {
            "dataset_root": str(self.dataset_root),
            "class_dirs": {k: str(v) for k, v in class_dirs.items()},
            "counts": counts,
            "valid_counts": valid_counts,
            "invalid_images": invalid_images,
            "total": total,
            "total_valid": total_valid,
            "missing_classes": missing,
        }

        if verbose:
            self._print_inspection_report(summary)

        return summary

    def _print_inspection_report(self, summary: dict) -> None:
        print("\n" + "=" * 60)
        print("  DATASET INSPECTION REPORT")
        print("=" * 60)
        print(f"  Dataset root : {summary['dataset_root']}")
        print(f"  Total images : {summary['total']}")
        print(f"  Valid images : {summary['total_valid']}")
        print("-" * 60)
        print(f"  {'Class':<12} {'Total':>8} {'Valid':>8} {'Invalid':>8}")
        print("-" * 60)
        for cls in sorted(self.expected_classes):
            total = summary["counts"].get(cls, 0)
            valid = summary["valid_counts"].get(cls, 0)
            invalid = total - valid
            flag = " ⚠" if cls in summary["missing_classes"] else ""
            print(f"  {cls:<12} {total:>8} {valid:>8} {invalid:>8}{flag}")
        print("=" * 60)

        if summary["missing_classes"]:
            print(f"\n  ⚠  Missing classes: {summary['missing_classes']}")
        total_invalid = sum(len(v) for v in summary["invalid_images"].values())
        if total_invalid:
            print(f"\n  ⚠  {total_invalid} invalid/corrupt image(s) detected.")
        print()

    # ──────────────────────────────────────────────────────────
    # File collection & splitting
    # ──────────────────────────────────────────────────────────

    def collect_files(self) -> tuple[list[Path], list[int]]:
        """
        Collect all valid image paths and their integer labels.

        Returns
        -------
        (file_paths, labels)  parallel lists
        """
        class_dirs = self.find_class_directories()
        if not class_dirs:
            raise RuntimeError(
                "No class directories found. Check your dataset path and layout."
            )

        present_classes = sorted(class_dirs.keys())
        missing = [c for c in self.expected_classes if c not in class_dirs]
        if missing:
            logger.warning("Missing classes in dataset: %s", missing)

        # Build ordered class list — use all present classes in sorted order
        self.class_names = present_classes
        self.class_to_index = {c: i for i, c in enumerate(self.class_names)}
        save_class_names(self.class_names)

        file_paths: list[Path] = []
        labels: list[int] = []

        for cls in present_classes:
            cls_path = class_dirs[cls]
            cls_idx = self.class_to_index[cls]
            for f in sorted(cls_path.iterdir()):
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
                    if is_valid_image(f):
                        file_paths.append(f)
                        labels.append(cls_idx)

        logger.info(
            "Collected %d valid images across %d classes.",
            len(file_paths), len(present_classes)
        )
        return file_paths, labels

    def split_files(
        self,
        file_paths: list[Path],
        labels: list[int],
    ) -> tuple[
        list[Path], list[int],
        list[Path], list[int],
        list[Path], list[int],
    ]:
        """
        Stratified split into train / val / test sets.

        The test set is held out completely and only used for final evaluation.

        Returns
        -------
        (train_paths, train_labels, val_paths, val_labels, test_paths, test_labels)
        """
        from collections import defaultdict

        rng = random.Random(self.random_seed)

        # Group by label
        groups: dict[int, list[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            groups[label].append(idx)

        train_idx, val_idx, test_idx = [], [], []

        for label, indices in sorted(groups.items()):
            shuffled = indices.copy()
            rng.shuffle(shuffled)
            n = len(shuffled)
            n_test = max(1, int(n * self.test_split))
            n_val = max(1, int(n * self.val_split))

            test_idx.extend(shuffled[:n_test])
            val_idx.extend(shuffled[n_test: n_test + n_val])
            train_idx.extend(shuffled[n_test + n_val:])

        def select(indices: list[int]) -> tuple[list[Path], list[int]]:
            paths = [file_paths[i] for i in indices]
            lbls = [labels[i] for i in indices]
            return paths, lbls

        train_paths, train_labels = select(train_idx)
        val_paths, val_labels = select(val_idx)
        test_paths, test_labels = select(test_idx)

        logger.info(
            "Split: train=%d | val=%d | test=%d",
            len(train_paths), len(val_paths), len(test_paths)
        )
        # Sanity check — no overlap
        assert not set(train_idx) & set(val_idx), "Train/val overlap detected!"
        assert not set(train_idx) & set(test_idx), "Train/test overlap detected!"
        assert not set(val_idx) & set(test_idx), "Val/test overlap detected!"

        return train_paths, train_labels, val_paths, val_labels, test_paths, test_labels

    # ──────────────────────────────────────────────────────────
    # tf.data pipeline
    # ──────────────────────────────────────────────────────────

    def build_datasets(
        self, batch_size: int | None = None
    ) -> tuple:
        """
        Build and return (train_ds, val_ds, test_ds) as tf.data.Dataset objects.

        Each dataset yields (image_batch, label_batch) where:
          - image_batch : float32 tensor, shape (B, H, W, 3), preprocessed for MobileNetV2
          - label_batch : one-hot encoded float32 tensor, shape (B, num_classes)

        Parameters
        ----------
        batch_size : override config batch size if provided

        Returns
        -------
        (train_ds, val_ds, test_ds, class_names)
        """
        import tensorflow as tf
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        if batch_size is None:
            batch_size = self.cfg["training"]["batch_size"]

        file_paths, labels = self.collect_files()
        train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = \
            self.split_files(file_paths, labels)

        num_classes = len(self.class_names)
        h, w = self.image_size

        def load_and_preprocess(path: tf.Tensor, label: tf.Tensor) -> tuple:
            raw = tf.io.read_file(path)
            img = tf.image.decode_image(raw, channels=3, expand_animations=False)
            img = tf.image.resize(img, [h, w])
            img = tf.cast(img, tf.float32)
            img = preprocess_input(img)  # MobileNetV2 preprocessing (scales to [-1, 1])
            label_oh = tf.one_hot(label, num_classes)
            return img, label_oh

        def augment(img: tf.Tensor, label: tf.Tensor) -> tuple:
            """Apply random augmentation for training using only core TF ops."""
            aug = self.aug_cfg
            # Undo MobileNetV2 normalisation to apply augmentation in uint8 space
            img_uint8 = tf.cast((img + 1.0) * 127.5, tf.uint8)

            if aug.get("horizontal_flip", True):
                img_uint8 = tf.image.random_flip_left_right(img_uint8)
            img_uint8 = tf.image.random_brightness(img_uint8, max_delta=0.15)
            img_uint8 = tf.image.random_contrast(img_uint8, lower=0.85, upper=1.15)
            img_uint8 = tf.image.random_saturation(img_uint8, lower=0.85, upper=1.15)
            img_uint8 = tf.clip_by_value(tf.cast(img_uint8, tf.int32), 0, 255)
            img_uint8 = tf.cast(img_uint8, tf.uint8)

            # Re-apply MobileNetV2 preprocessing
            img_back = preprocess_input(tf.cast(img_uint8, tf.float32))
            return img_back, label

        def _paths_to_tf_strings(paths: list[Path]) -> list[str]:
            return [str(p) for p in paths]

        AUTOTUNE = tf.data.AUTOTUNE

        # ── Training dataset ────────────────────────────────
        train_path_ds = tf.data.Dataset.from_tensor_slices(
            (_paths_to_tf_strings(train_paths), train_labels)
        )
        train_ds = (
            train_path_ds
            .shuffle(len(train_paths), seed=self.random_seed, reshuffle_each_iteration=True)
            .map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
            .batch(batch_size)
            .prefetch(AUTOTUNE)
        )

        # ── Validation dataset ──────────────────────────────
        val_path_ds = tf.data.Dataset.from_tensor_slices(
            (_paths_to_tf_strings(val_paths), val_labels)
        )
        val_ds = (
            val_path_ds
            .map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
            .batch(batch_size)
            .prefetch(AUTOTUNE)
        )

        # ── Test dataset ────────────────────────────────────
        test_path_ds = tf.data.Dataset.from_tensor_slices(
            (_paths_to_tf_strings(test_paths), test_labels)
        )
        test_ds = (
            test_path_ds
            .map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
            .batch(batch_size)
            .prefetch(AUTOTUNE)
        )

        logger.info(
            "Datasets ready | train_batches=%d | val_batches=%d | test_batches=%d",
            len(train_ds), len(val_ds), len(test_ds)
        )

        return train_ds, val_ds, test_ds, self.class_names

    # ──────────────────────────────────────────────────────────
    # Numpy arrays (for sklearn evaluation)
    # ──────────────────────────────────────────────────────────

    def load_test_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Load the test split as numpy arrays (for sklearn metrics).

        Returns
        -------
        (X_test, y_test)
          X_test : shape (N, H, W, 3) MobileNetV2-preprocessed float32
          y_test : shape (N,) integer class indices
        """
        import tensorflow as tf
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        file_paths, labels = self.collect_files()
        _, _, _, _, test_paths, test_labels = self.split_files(file_paths, labels)

        h, w = self.image_size
        X_test, y_test = [], []

        for path, label in zip(test_paths, test_labels):
            try:
                raw = tf.io.read_file(str(path))
                img = tf.image.decode_image(raw, channels=3, expand_animations=False)
                img = tf.image.resize(img, [h, w])
                img = tf.cast(img, tf.float32)
                img = preprocess_input(img)
                X_test.append(img.numpy())
                y_test.append(label)
            except Exception as exc:
                logger.warning("Skipping test image %s: %s", path, exc)

        return np.array(X_test, dtype=np.float32), np.array(y_test, dtype=np.int32)

    # ──────────────────────────────────────────────────────────
    # Class distribution chart
    # ──────────────────────────────────────────────────────────

    def plot_class_distribution(
        self, save_path: str | Path | None = None, show: bool = False
    ) -> Path | None:
        """
        Generate and optionally save a bar chart of class distribution.

        Returns the path where the chart was saved, or None if matplotlib
        is not available.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not installed — skipping class distribution chart.")
            return None

        summary = self.inspect(verbose=False)
        counts = summary["counts"]

        classes = list(sorted(counts.keys()))
        values = [counts[c] for c in classes]
        colors = ["#E67E22", "#3498DB", "#95A5A6", "#ECF0F1", "#2ECC71", "#7F8C8D"]

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(classes, values, color=colors[:len(classes)], edgecolor="white", linewidth=0.8)
        ax.set_title("Class Distribution — Garbage Classification Dataset", fontsize=14, fontweight="bold")
        ax.set_xlabel("Waste Category", fontsize=12)
        ax.set_ylabel("Number of Images", fontsize=12)
        ax.set_ylim(0, max(values) * 1.15)

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.01,
                str(val),
                ha="center", va="bottom", fontsize=10
            )

        plt.tight_layout()

        if save_path is None:
            from src.utils import PROJECT_ROOT, ensure_dir
            out_dir = ensure_dir(PROJECT_ROOT / "outputs")
            save_path = out_dir / "class_distribution.png"

        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved class distribution chart to %s", save_path)

        if show:
            plt.show()
        plt.close()

        return Path(save_path)
