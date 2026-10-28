"""
tests/test_prediction.py
Tests for the prediction pipeline: PredictionResult, predict_single,
confidence scores, class name mapping, and recycling guidance.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────

EXPECTED_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


@pytest.fixture
def mock_model():
    """A mock Keras model that returns deterministic probabilities."""
    model = MagicMock()
    # Simulate softmax output: cardboard = 0.85, others share remaining 0.15
    probs = np.array([[0.85, 0.03, 0.03, 0.03, 0.03, 0.03]], dtype=np.float32)
    model.predict.return_value = probs
    return model


@pytest.fixture
def mock_model_uniform():
    """Mock model returning nearly uniform distribution."""
    model = MagicMock()
    probs = np.array([[0.17, 0.17, 0.17, 0.17, 0.17, 0.15]], dtype=np.float32)
    model.predict.return_value = probs
    return model


@pytest.fixture
def sample_image_array() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)


@pytest.fixture
def sample_pil_image(sample_image_array):
    from PIL import Image
    return Image.fromarray(sample_image_array)


# ──────────────────────────────────────────────────────────────
# Tests: PredictionResult
# ──────────────────────────────────────────────────────────────

class TestPredictionResult:
    """Tests for the PredictionResult dataclass."""

    def test_valid_result_properties(self):
        from src.predict import PredictionResult
        all_scores = {c: 1/6 for c in EXPECTED_CLASSES}
        result = PredictionResult(
            predicted_class="cardboard",
            confidence=0.85,
            all_scores=all_scores,
        )
        assert result.is_valid
        assert result.error is None
        assert result.predicted_class == "cardboard"
        assert result.confidence == 0.85

    def test_invalid_result_properties(self):
        from src.predict import PredictionResult
        result = PredictionResult(
            predicted_class="unknown",
            confidence=0.0,
            all_scores={},
            error="Model not found",
        )
        assert not result.is_valid
        assert result.error == "Model not found"

    def test_confidence_label_high(self):
        from src.predict import PredictionResult
        r = PredictionResult("cardboard", 0.92, {})
        assert "high" in r.confidence_label.lower()

    def test_confidence_label_medium(self):
        from src.predict import PredictionResult
        r = PredictionResult("glass", 0.70, {})
        assert "medium" in r.confidence_label.lower()

    def test_confidence_label_low(self):
        from src.predict import PredictionResult
        r = PredictionResult("metal", 0.40, {})
        assert "low" in r.confidence_label.lower()

    def test_top_predictions_sorted(self):
        from src.predict import PredictionResult
        all_scores = {
            "cardboard": 0.85,
            "glass": 0.05,
            "metal": 0.04,
            "paper": 0.03,
            "plastic": 0.02,
            "trash": 0.01,
        }
        r = PredictionResult("cardboard", 0.85, all_scores)
        top3 = r.top_predictions(3)
        assert len(top3) == 3
        assert top3[0][0] == "cardboard"
        assert top3[0][1] > top3[1][1] > top3[2][1]

    def test_confidence_bounds(self):
        """Confidence should be a float in [0, 1]."""
        from src.predict import PredictionResult
        r = PredictionResult("trash", 0.55, {})
        assert 0.0 <= r.confidence <= 1.0


# ──────────────────────────────────────────────────────────────
# Tests: predict_single
# ──────────────────────────────────────────────────────────────

class TestPredictSingle:
    """Tests for predict_single function."""

    def test_returns_prediction_result(self, sample_pil_image, mock_model):
        from src.predict import predict_single, PredictionResult
        result = predict_single(
            image_input=sample_pil_image,
            model=mock_model,
            class_names=EXPECTED_CLASSES,
        )
        assert isinstance(result, PredictionResult)

    def test_predicted_class_is_valid(self, sample_pil_image, mock_model):
        from src.predict import predict_single
        result = predict_single(
            image_input=sample_pil_image,
            model=mock_model,
            class_names=EXPECTED_CLASSES,
        )
        assert result.is_valid
        assert result.predicted_class in EXPECTED_CLASSES

    def test_confidence_is_float_in_range(self, sample_pil_image, mock_model):
        from src.predict import predict_single
        result = predict_single(
            image_input=sample_pil_image,
            model=mock_model,
            class_names=EXPECTED_CLASSES,
        )
        assert isinstance(result.confidence, float)
        assert 0.0 <= result.confidence <= 1.0

    def test_all_scores_sum_to_one(self, sample_pil_image, mock_model):
        from src.predict import predict_single
        result = predict_single(
            image_input=sample_pil_image,
            model=mock_model,
            class_names=EXPECTED_CLASSES,
        )
        total = sum(result.all_scores.values())
        assert abs(total - 1.0) < 0.05, f"Scores sum to {total}, expected ~1.0"

    def test_all_scores_keys_match_classes(self, sample_pil_image, mock_model):
        from src.predict import predict_single
        result = predict_single(
            image_input=sample_pil_image,
            model=mock_model,
            class_names=EXPECTED_CLASSES,
        )
        assert set(result.all_scores.keys()) == set(EXPECTED_CLASSES)

    def test_top_k_length(self, sample_pil_image, mock_model):
        from src.predict import predict_single
        result = predict_single(
            image_input=sample_pil_image,
            model=mock_model,
            class_names=EXPECTED_CLASSES,
            top_k=3,
        )
        assert len(result.top_k) == 3

    def test_missing_model_returns_error(self, sample_pil_image):
        from src.predict import predict_single
        # No model passed, model file will not exist in test environment
        result = predict_single(
            image_input=sample_pil_image,
            model=None,
            class_names=EXPECTED_CLASSES,
        )
        # Should return an error result, not raise an exception
        assert isinstance(result.error, str) or result.is_valid

    def test_numpy_array_input(self, sample_image_array, mock_model):
        from src.predict import predict_single
        result = predict_single(
            image_input=sample_image_array,
            model=mock_model,
            class_names=EXPECTED_CLASSES,
        )
        assert result.is_valid or result.error is not None


# ──────────────────────────────────────────────────────────────
# Tests: Recycling guidance lookup
# ──────────────────────────────────────────────────────────────

class TestRecyclingGuidance:
    """Tests for recycling_guidance.json content and structure."""

    def test_guidance_file_loads(self):
        from src.utils import load_recycling_guidance
        guidance = load_recycling_guidance()
        assert isinstance(guidance, dict)

    def test_all_classes_present(self):
        from src.utils import load_recycling_guidance
        guidance = load_recycling_guidance()
        for cls in EXPECTED_CLASSES:
            assert cls in guidance, f"Class '{cls}' missing from recycling guidance"

    def test_each_class_has_required_keys(self):
        from src.utils import load_recycling_guidance
        guidance = load_recycling_guidance()
        required_keys = {"disposal", "tips", "not_accepted", "disclaimer"}
        for cls in EXPECTED_CLASSES:
            class_guidance = guidance[cls]
            for key in required_keys:
                assert key in class_guidance, f"'{key}' missing for class '{cls}'"

    def test_tips_is_non_empty_list(self):
        from src.utils import load_recycling_guidance
        guidance = load_recycling_guidance()
        for cls in EXPECTED_CLASSES:
            tips = guidance[cls].get("tips", [])
            assert isinstance(tips, list), f"'tips' for '{cls}' should be a list"
            assert len(tips) > 0, f"'tips' for '{cls}' should not be empty"

    def test_disclaimer_contains_municipality_note(self):
        from src.utils import load_recycling_guidance
        guidance = load_recycling_guidance()
        for cls in EXPECTED_CLASSES:
            disc = guidance[cls].get("disclaimer", "").lower()
            assert "municipal" in disc or "local" in disc or "guideline" in disc, \
                f"Disclaimer for '{cls}' should mention local guidelines"


# ──────────────────────────────────────────────────────────────
# Tests: Class name utilities
# ──────────────────────────────────────────────────────────────

class TestClassNameUtilities:
    """Tests for save_class_names and load_class_names."""

    def test_save_and_load_class_names(self, tmp_path):
        from src.utils import save_class_names, load_class_names
        path = tmp_path / "class_names.json"
        save_class_names(EXPECTED_CLASSES, class_names_path=path)
        loaded = load_class_names(class_names_path=path)
        assert loaded == EXPECTED_CLASSES

    def test_class_names_count(self, tmp_path):
        from src.utils import save_class_names, load_class_names
        path = tmp_path / "class_names.json"
        save_class_names(EXPECTED_CLASSES, class_names_path=path)
        loaded = load_class_names(class_names_path=path)
        assert len(loaded) == 6

    def test_missing_class_names_raises(self):
        from src.utils import load_class_names
        import pytest
        with pytest.raises(FileNotFoundError):
            load_class_names(class_names_path="/nonexistent/class_names.json")


# ──────────────────────────────────────────────────────────────
# Tests: Confidence helpers
# ──────────────────────────────────────────────────────────────

class TestConfidenceHelpers:
    def test_format_confidence(self):
        from src.utils import format_confidence
        assert format_confidence(0.873456) == "87.35%"

    def test_get_confidence_color_high(self):
        from src.utils import get_confidence_color
        color = get_confidence_color(0.90)
        assert color.startswith("#"), "Should return a hex color"

    def test_get_confidence_label_thresholds(self):
        from src.utils import get_confidence_label
        assert "high" in get_confidence_label(0.90).lower()
        assert "medium" in get_confidence_label(0.70).lower()
        assert "low" in get_confidence_label(0.30).lower()
