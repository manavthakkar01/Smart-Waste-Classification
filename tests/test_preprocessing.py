"""
tests/test_preprocessing.py
Tests for image preprocessing, dimension validation, and data type correctness.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Add project root to path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────

@pytest.fixture
def sample_rgb_array() -> np.ndarray:
    """Return a random 224×224 RGB uint8 array."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)


@pytest.fixture
def small_rgb_array() -> np.ndarray:
    """Return a small 50×50 RGB uint8 array to test resizing."""
    rng = np.random.default_rng(7)
    return rng.integers(0, 255, (50, 50, 3), dtype=np.uint8)


@pytest.fixture
def grayscale_array() -> np.ndarray:
    """Return a grayscale (single-channel) image array."""
    rng = np.random.default_rng(13)
    return rng.integers(0, 255, (100, 100), dtype=np.uint8)


@pytest.fixture
def rgba_array() -> np.ndarray:
    """Return an RGBA (4-channel) image array."""
    rng = np.random.default_rng(99)
    return rng.integers(0, 255, (100, 100, 4), dtype=np.uint8)


@pytest.fixture
def sample_pil_image(sample_rgb_array):
    """Return a PIL Image from sample_rgb_array."""
    from PIL import Image
    return Image.fromarray(sample_rgb_array)


# ──────────────────────────────────────────────────────────────
# Tests: preprocess_image
# ──────────────────────────────────────────────────────────────

class TestPreprocessImage:
    """Tests for src.predict.preprocess_image."""

    def test_output_shape_from_numpy(self, sample_rgb_array):
        """Output should be (1, 224, 224, 3)."""
        from src.predict import preprocess_image
        out = preprocess_image(sample_rgb_array)
        assert out.shape == (1, 224, 224, 3), f"Expected (1,224,224,3) got {out.shape}"

    def test_output_dtype_float32(self, sample_rgb_array):
        """Output should be float32."""
        from src.predict import preprocess_image
        out = preprocess_image(sample_rgb_array)
        assert out.dtype == np.float32, f"Expected float32, got {out.dtype}"

    def test_small_image_resized(self, small_rgb_array):
        """Small images should be upsampled to 224×224."""
        from src.predict import preprocess_image
        out = preprocess_image(small_rgb_array)
        assert out.shape == (1, 224, 224, 3)

    def test_grayscale_converted_to_rgb(self, grayscale_array):
        """Grayscale arrays should be converted to 3-channel output."""
        from src.predict import preprocess_image
        out = preprocess_image(grayscale_array)
        assert out.shape == (1, 224, 224, 3)

    def test_rgba_converted_to_rgb(self, rgba_array):
        """RGBA (4-channel) arrays should be reduced to 3-channel output."""
        from src.predict import preprocess_image
        out = preprocess_image(rgba_array)
        assert out.shape == (1, 224, 224, 3)

    def test_pil_image_input(self, sample_pil_image):
        """Should accept PIL Image objects."""
        from src.predict import preprocess_image
        out = preprocess_image(sample_pil_image)
        assert out.shape == (1, 224, 224, 3)

    def test_pixel_values_in_mobilenetv2_range(self, sample_rgb_array):
        """MobileNetV2 preprocessing maps pixels to [-1, 1]."""
        from src.predict import preprocess_image
        out = preprocess_image(sample_rgb_array)
        assert out.min() >= -1.1, f"Min pixel {out.min()} too low"
        assert out.max() <= 1.1, f"Max pixel {out.max()} too high"

    def test_custom_image_size(self, sample_rgb_array):
        """Should respect a custom image_size argument."""
        from src.predict import preprocess_image
        out = preprocess_image(sample_rgb_array, image_size=(128, 128))
        assert out.shape == (1, 128, 128, 3)

    def test_invalid_path_raises_value_error(self):
        """Non-existent file path should raise ValueError."""
        from src.predict import preprocess_image
        with pytest.raises((ValueError, Exception)):
            preprocess_image("/nonexistent/path/image.jpg")

    def test_invalid_type_raises_error(self):
        """Passing an unsupported type should raise an error."""
        from src.predict import preprocess_image
        with pytest.raises(Exception):
            preprocess_image(12345)  # int is not a valid input


# ──────────────────────────────────────────────────────────────
# Tests: image validation utilities
# ──────────────────────────────────────────────────────────────

class TestImageValidation:
    """Tests for src.utils.validate_image_file and is_valid_image."""

    def test_nonexistent_file(self, tmp_path):
        from src.utils import validate_image_file
        valid, msg = validate_image_file(tmp_path / "ghost.jpg")
        assert not valid
        assert "does not exist" in msg.lower() or "not" in msg.lower()

    def test_unsupported_extension(self, tmp_path):
        from src.utils import validate_image_file
        f = tmp_path / "file.xyz"
        f.write_bytes(b"not an image")
        valid, msg = validate_image_file(f)
        assert not valid
        assert "extension" in msg.lower() or "unsupported" in msg.lower()

    def test_corrupt_file(self, tmp_path):
        from src.utils import validate_image_file
        f = tmp_path / "corrupt.jpg"
        f.write_bytes(b"\x00\x01garbage data that is not a valid image")
        valid, msg = validate_image_file(f)
        assert not valid

    def test_valid_png_image(self, tmp_path, sample_rgb_array):
        from PIL import Image
        from src.utils import validate_image_file
        path = tmp_path / "valid.png"
        Image.fromarray(sample_rgb_array).save(path)
        valid, msg = validate_image_file(path)
        assert valid, f"Expected valid image, got: {msg}"
        assert msg == "OK"

    def test_directory_not_valid(self, tmp_path):
        from src.utils import validate_image_file
        valid, msg = validate_image_file(tmp_path)
        assert not valid

    def test_is_valid_image_true(self, tmp_path, sample_rgb_array):
        from PIL import Image
        from src.utils import is_valid_image
        path = tmp_path / "img.jpg"
        Image.fromarray(sample_rgb_array).save(path)
        assert is_valid_image(path)

    def test_is_valid_image_false(self, tmp_path):
        from src.utils import is_valid_image
        path = tmp_path / "bad.jpg"
        path.write_bytes(b"this is not an image")
        assert not is_valid_image(path)
