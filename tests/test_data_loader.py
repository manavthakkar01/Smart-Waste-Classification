"""
tests/test_data_loader.py
Tests for the DataLoader: class name mapping, dataset detection,
split validation, config loading, and history helpers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

EXPECTED_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_dataset(tmp_path):
    """
    Create a small synthetic dataset with 10 images per class
    under tmp_path/garbage/{class}/*.png.
    """
    from PIL import Image

    dataset_root = tmp_path / "garbage"
    rng = np.random.default_rng(0)

    for cls in EXPECTED_CLASSES:
        cls_dir = dataset_root / cls
        cls_dir.mkdir(parents=True)
        for i in range(10):
            arr = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            img = Image.fromarray(arr)
            img.save(cls_dir / f"{cls}_{i:03d}.png")

    return dataset_root


@pytest.fixture
def loader_with_synthetic_dataset(synthetic_dataset):
    """DataLoader pointed at the synthetic dataset."""
    from src.data_loader import DataLoader
    loader = DataLoader()
    loader.dataset_root = synthetic_dataset
    return loader


# ──────────────────────────────────────────────────────────────
# Tests: Configuration loading
# ──────────────────────────────────────────────────────────────

class TestConfigLoading:
    def test_config_loads_successfully(self):
        from src.utils import load_config
        cfg = load_config()
        assert isinstance(cfg, dict)

    def test_config_has_required_sections(self):
        from src.utils import load_config
        cfg = load_config()
        for section in ["paths", "dataset", "model", "training"]:
            assert section in cfg, f"Section '{section}' missing from config"

    def test_config_expected_classes(self):
        from src.utils import load_config
        cfg = load_config()
        classes = cfg["dataset"]["classes"]
        assert sorted(classes) == sorted(EXPECTED_CLASSES)

    def test_config_image_size(self):
        from src.utils import load_config
        cfg = load_config()
        assert cfg["dataset"]["image_size"] == [224, 224]

    def test_config_num_classes(self):
        from src.utils import load_config
        cfg = load_config()
        assert cfg["model"]["num_classes"] == 6

    def test_config_random_seed_set(self):
        from src.utils import load_config
        cfg = load_config()
        assert "random_seed" in cfg["dataset"]

    def test_missing_config_raises(self, tmp_path):
        from src.utils import load_config
        with pytest.raises(FileNotFoundError):
            load_config(config_path=tmp_path / "nonexistent.yaml")


# ──────────────────────────────────────────────────────────────
# Tests: DataLoader with synthetic dataset
# ──────────────────────────────────────────────────────────────

class TestDataLoaderInspection:
    def test_inspect_returns_dict(self, loader_with_synthetic_dataset):
        summary = loader_with_synthetic_dataset.inspect(verbose=False)
        assert isinstance(summary, dict)

    def test_inspect_finds_all_classes(self, loader_with_synthetic_dataset):
        summary = loader_with_synthetic_dataset.inspect(verbose=False)
        for cls in EXPECTED_CLASSES:
            assert cls in summary["counts"]

    def test_inspect_correct_counts(self, loader_with_synthetic_dataset):
        summary = loader_with_synthetic_dataset.inspect(verbose=False)
        for cls in EXPECTED_CLASSES:
            assert summary["counts"][cls] == 10, \
                f"Expected 10 images for '{cls}', got {summary['counts'][cls]}"

    def test_inspect_no_missing_classes(self, loader_with_synthetic_dataset):
        summary = loader_with_synthetic_dataset.inspect(verbose=False)
        assert summary["missing_classes"] == []

    def test_inspect_total_images(self, loader_with_synthetic_dataset):
        summary = loader_with_synthetic_dataset.inspect(verbose=False)
        assert summary["total"] == 60  # 6 classes × 10 images


class TestDataLoaderCollect:
    def test_collect_files_returns_correct_count(
        self, loader_with_synthetic_dataset, tmp_path
    ):
        loader = loader_with_synthetic_dataset
        # Save class names to tmp path so collect_files doesn't fail
        from src.utils import save_class_names, load_config
        cfg = load_config()
        class_names_path = tmp_path / "class_names.json"

        # Patch save_class_names to write to tmp
        with patch("src.data_loader.save_class_names"):
            paths, labels = loader.collect_files()

        assert len(paths) == 60
        assert len(labels) == 60

    def test_collect_files_labels_in_range(
        self, loader_with_synthetic_dataset
    ):
        with patch("src.data_loader.save_class_names"):
            paths, labels = loader_with_synthetic_dataset.collect_files()
        assert all(0 <= l < 6 for l in labels)

    def test_class_names_set_after_collect(self, loader_with_synthetic_dataset):
        with patch("src.data_loader.save_class_names"):
            loader_with_synthetic_dataset.collect_files()
        assert len(loader_with_synthetic_dataset.class_names) == 6
        assert sorted(loader_with_synthetic_dataset.class_names) == sorted(EXPECTED_CLASSES)


class TestDataLoaderSplit:
    def test_split_no_overlap(self, loader_with_synthetic_dataset):
        """Train, val, and test sets must not overlap."""
        with patch("src.data_loader.save_class_names"):
            paths, labels = loader_with_synthetic_dataset.collect_files()
        train_p, train_l, val_p, val_l, test_p, test_l = \
            loader_with_synthetic_dataset.split_files(paths, labels)

        train_set = set(str(p) for p in train_p)
        val_set = set(str(p) for p in val_p)
        test_set = set(str(p) for p in test_p)

        assert not (train_set & val_set), "Train/val overlap!"
        assert not (train_set & test_set), "Train/test overlap!"
        assert not (val_set & test_set), "Val/test overlap!"

    def test_split_covers_all_samples(self, loader_with_synthetic_dataset):
        """All images should appear in exactly one split."""
        with patch("src.data_loader.save_class_names"):
            paths, labels = loader_with_synthetic_dataset.collect_files()
        train_p, _, val_p, _, test_p, _ = \
            loader_with_synthetic_dataset.split_files(paths, labels)

        total = len(train_p) + len(val_p) + len(test_p)
        assert total == len(paths)

    def test_split_all_classes_represented(self, loader_with_synthetic_dataset):
        """Each split should contain at least one sample per class."""
        with patch("src.data_loader.save_class_names"):
            paths, labels = loader_with_synthetic_dataset.collect_files()
        train_p, train_l, val_p, val_l, test_p, test_l = \
            loader_with_synthetic_dataset.split_files(paths, labels)

        for split_labels, split_name in [
            (train_l, "train"), (val_l, "val"), (test_l, "test")
        ]:
            found = set(split_labels)
            assert len(found) == 6, \
                f"Split '{split_name}' missing classes: found {found}"

    def test_split_reproducible(self, loader_with_synthetic_dataset):
        """Same seed should produce identical splits."""
        with patch("src.data_loader.save_class_names"):
            paths, labels = loader_with_synthetic_dataset.collect_files()

        split1 = loader_with_synthetic_dataset.split_files(paths, labels)
        split2 = loader_with_synthetic_dataset.split_files(paths, labels)

        assert [str(p) for p in split1[0]] == [str(p) for p in split2[0]]


# ──────────────────────────────────────────────────────────────
# Tests: Missing dataset handling
# ──────────────────────────────────────────────────────────────

class TestMissingDataset:
    def test_missing_dataset_root_raises(self):
        from src.data_loader import DataLoader
        loader = DataLoader()
        loader.dataset_root = Path("/nonexistent/data/garbage")
        with pytest.raises(FileNotFoundError):
            loader.find_class_directories()

    def test_inspect_missing_dataset_raises(self):
        from src.data_loader import DataLoader
        loader = DataLoader()
        loader.dataset_root = Path("/nonexistent/path")
        with pytest.raises(FileNotFoundError):
            loader.inspect(verbose=False)


# ──────────────────────────────────────────────────────────────
# Tests: Training history helpers
# ──────────────────────────────────────────────────────────────

class TestHistoryHelpers:
    def test_save_and_load_history(self, tmp_path):
        from src.utils import save_history, load_history
        history = {
            "accuracy": [0.5, 0.6, 0.7],
            "val_accuracy": [0.45, 0.55, 0.65],
            "loss": [1.5, 1.2, 0.9],
            "val_loss": [1.6, 1.3, 1.0],
        }
        path = tmp_path / "history.json"
        save_history(history, history_path=path)
        loaded = load_history(history_path=path)
        assert loaded is not None
        assert loaded["accuracy"] == [0.5, 0.6, 0.7]

    def test_load_history_returns_none_if_missing(self, tmp_path):
        from src.utils import load_history
        result = load_history(history_path=tmp_path / "ghost.json")
        assert result is None

    def test_history_values_are_floats(self, tmp_path):
        from src.utils import save_history, load_history
        history = {"accuracy": [np.float32(0.85), np.float64(0.90)]}
        path = tmp_path / "h.json"
        save_history(history, history_path=path)
        loaded = load_history(history_path=path)
        for v in loaded["accuracy"]:
            assert isinstance(v, float), f"Expected Python float, got {type(v)}"
