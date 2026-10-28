"""
src/predict.py
Single-image and batch inference pipeline for Smart Waste Classification.

Exposes:
  - preprocess_image(image_input) -> np.ndarray   shape (1, 224, 224, 3)
  - predict_single(image_input, model, class_names) -> PredictionResult
  - predict_batch(image_list, model, class_names) -> list[PredictionResult]

image_input can be:
  - A file path (str or Path)
  - A PIL.Image.Image object
  - A numpy array (H, W, 3) uint8 or float32

Usage
-----
  python -m src.predict --image path/to/image.jpg
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.utils import (
    get_confidence_color,
    get_confidence_label,
    get_project_root,
    load_class_names,
    load_config,
    logger,
    validate_image_file,
)

PROJECT_ROOT = get_project_root()

ImageInput = Union[str, Path, "np.ndarray", "PIL.Image.Image"]


# ──────────────────────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────────────────────

@dataclass
class PredictionResult:
    """Structured result from a single inference pass."""

    predicted_class: str                        # top class name
    confidence: float                           # top class probability [0, 1]
    all_scores: dict[str, float]               # {class_name: probability}
    top_k: list[tuple[str, float]] = field(default_factory=list)  # [(class, prob), …]
    confidence_label: str = ""
    confidence_color: str = ""
    error: str | None = None                   # set if inference failed

    def __post_init__(self):
        if not self.error:
            self.confidence_label = get_confidence_label(self.confidence)
            self.confidence_color = get_confidence_color(self.confidence)

    @property
    def is_valid(self) -> bool:
        return self.error is None

    def top_predictions(self, k: int = 3) -> list[tuple[str, float]]:
        """Return top-k (class, probability) pairs, sorted descending."""
        return sorted(self.all_scores.items(), key=lambda x: x[1], reverse=True)[:k]


# ──────────────────────────────────────────────────────────────
# Image preprocessing
# ──────────────────────────────────────────────────────────────

def preprocess_image(image_input: ImageInput, image_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Load, resize, and preprocess an image for MobileNetV2 inference.

    Parameters
    ----------
    image_input : file path, PIL Image, or numpy array
    image_size  : (height, width) — default (224, 224)

    Returns
    -------
    np.ndarray of shape (1, H, W, 3) and dtype float32,
    scaled to MobileNetV2's expected range [-1, 1].

    Raises
    ------
    ValueError  If the input cannot be converted to a valid image.
    """
    from PIL import Image
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    h, w = image_size

    # ── Convert input to PIL Image ───────────────────────────
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        valid, msg = validate_image_file(path)
        if not valid:
            raise ValueError(f"Invalid image file: {msg}")
        img_pil = Image.open(path).convert("RGB")

    elif isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            # Grayscale → RGB
            image_input = np.stack([image_input] * 3, axis=-1)
        elif image_input.shape[-1] == 4:
            # RGBA → RGB
            image_input = image_input[..., :3]
        img_pil = Image.fromarray(image_input.astype(np.uint8))

    else:
        # Assume PIL Image
        try:
            img_pil = image_input.convert("RGB")
        except Exception as exc:
            raise ValueError(f"Cannot convert input to PIL Image: {exc}") from exc

    # ── Resize and convert to array ──────────────────────────
    img_pil = img_pil.resize((w, h), Image.BILINEAR)
    img_array = np.array(img_pil, dtype=np.float32)   # shape (H, W, 3)

    if img_array.ndim != 3 or img_array.shape[2] != 3:
        raise ValueError(
            f"Unexpected image shape after preprocessing: {img_array.shape}. "
            "Expected (H, W, 3)."
        )

    # ── MobileNetV2 preprocessing ([-1, 1] range) ────────────
    img_array = preprocess_input(img_array)            # modifies in-place-ish
    img_array = np.expand_dims(img_array, axis=0)      # (1, H, W, 3)

    return img_array


# ──────────────────────────────────────────────────────────────
# Single-image prediction
# ──────────────────────────────────────────────────────────────

def predict_single(
    image_input: ImageInput,
    model: "tf.keras.Model | None" = None,
    class_names: list[str] | None = None,
    config_path: str | Path | None = None,
    top_k: int = 3,
) -> PredictionResult:
    """
    Run inference on a single image.

    Parameters
    ----------
    image_input  : file path, PIL Image, or numpy array
    model        : loaded Keras model (loaded automatically if None)
    class_names  : list of class names (loaded from file if None)
    config_path  : path to config.yaml
    top_k        : number of top predictions to include

    Returns
    -------
    PredictionResult
    """
    # ── Load model if needed ─────────────────────────────────
    if model is None:
        from src.model import load_model as _load_model
        try:
            model = _load_model(config_path=config_path)
        except FileNotFoundError as exc:
            return PredictionResult(
                predicted_class="unknown",
                confidence=0.0,
                all_scores={},
                error=str(exc),
            )

    # ── Load class names if needed ───────────────────────────
    if class_names is None:
        try:
            class_names = load_class_names()
        except FileNotFoundError as exc:
            return PredictionResult(
                predicted_class="unknown",
                confidence=0.0,
                all_scores={},
                error=str(exc),
            )

    # ── Preprocess ───────────────────────────────────────────
    try:
        cfg = load_config(config_path)
        img_size = tuple(cfg["dataset"]["image_size"])
        img_array = preprocess_image(image_input, image_size=img_size)
    except Exception as exc:
        logger.error("Preprocessing failed: %s", exc)
        return PredictionResult(
            predicted_class="unknown",
            confidence=0.0,
            all_scores={},
            error=f"Preprocessing error: {exc}",
        )

    # ── Inference ────────────────────────────────────────────
    try:
        probs = model.predict(img_array, verbose=0)[0]  # shape (num_classes,)
    except Exception as exc:
        logger.error("Model inference failed: %s", exc)
        return PredictionResult(
            predicted_class="unknown",
            confidence=0.0,
            all_scores={},
            error=f"Inference error: {exc}",
        )

    # ── Build result ──────────────────────────────────────────
    all_scores = {cls: float(prob) for cls, prob in zip(class_names, probs)}
    top_idx = int(np.argmax(probs))
    top_class = class_names[top_idx]
    top_conf = float(probs[top_idx])

    top_predictions = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    result = PredictionResult(
        predicted_class=top_class,
        confidence=top_conf,
        all_scores=all_scores,
        top_k=top_predictions,
    )

    logger.info(
        "Prediction: %s (%.2f%%) | Top-3: %s",
        top_class,
        top_conf * 100,
        [(c, f"{p*100:.1f}%") for c, p in top_predictions[:3]],
    )

    return result


# ──────────────────────────────────────────────────────────────
# Batch prediction
# ──────────────────────────────────────────────────────────────

def predict_batch(
    image_inputs: list[ImageInput],
    model: "tf.keras.Model | None" = None,
    class_names: list[str] | None = None,
    config_path: str | Path | None = None,
    batch_size: int = 32,
    top_k: int = 3,
) -> list[PredictionResult]:
    """
    Run inference on a list of images efficiently.

    Parameters
    ----------
    image_inputs : list of file paths, PIL Images, or numpy arrays
    model        : loaded Keras model (loaded automatically if None)
    class_names  : class names (loaded from file if None)
    batch_size   : inference batch size
    top_k        : number of top predictions per image

    Returns
    -------
    list[PredictionResult] — one per input
    """
    if model is None:
        from src.model import load_model as _load_model
        try:
            model = _load_model(config_path=config_path)
        except FileNotFoundError as exc:
            error_result = PredictionResult(
                predicted_class="unknown", confidence=0.0,
                all_scores={}, error=str(exc)
            )
            return [error_result] * len(image_inputs)

    if class_names is None:
        try:
            class_names = load_class_names()
        except FileNotFoundError as exc:
            error_result = PredictionResult(
                predicted_class="unknown", confidence=0.0,
                all_scores={}, error=str(exc)
            )
            return [error_result] * len(image_inputs)

    cfg = load_config(config_path)
    img_size = tuple(cfg["dataset"]["image_size"])

    results: list[PredictionResult] = []
    arrays: list[np.ndarray | None] = []
    errors: list[str | None] = []

    for inp in image_inputs:
        try:
            arr = preprocess_image(inp, image_size=img_size)
            arrays.append(arr)
            errors.append(None)
        except Exception as exc:
            arrays.append(None)
            errors.append(str(exc))

    # Build valid batch
    valid_indices = [i for i, a in enumerate(arrays) if a is not None]
    if valid_indices:
        import numpy as np
        batch_array = np.concatenate([arrays[i] for i in valid_indices], axis=0)

        try:
            probs_batch = model.predict(batch_array, batch_size=batch_size, verbose=0)
        except Exception as exc:
            probs_batch = None
            batch_error = str(exc)

        prob_map: dict[int, np.ndarray] = {}
        if probs_batch is not None:
            for j, orig_idx in enumerate(valid_indices):
                prob_map[orig_idx] = probs_batch[j]

    for i, inp in enumerate(image_inputs):
        if errors[i] is not None:
            results.append(PredictionResult(
                predicted_class="unknown", confidence=0.0,
                all_scores={}, error=errors[i]
            ))
            continue

        if i not in prob_map:
            results.append(PredictionResult(
                predicted_class="unknown", confidence=0.0,
                all_scores={}, error="Inference batch failed."
            ))
            continue

        probs = prob_map[i]
        all_scores = {cls: float(p) for cls, p in zip(class_names, probs)}
        top_idx = int(np.argmax(probs))
        top_class = class_names[top_idx]
        top_conf = float(probs[top_idx])
        top_predictions = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results.append(PredictionResult(
            predicted_class=top_class,
            confidence=top_conf,
            all_scores=all_scores,
            top_k=top_predictions,
        ))

    return results


# ──────────────────────────────────────────────────────────────
# Grad-CAM visualization (optional)
# ──────────────────────────────────────────────────────────────

def compute_gradcam(
    image_input: ImageInput,
    model: "tf.keras.Model",
    class_idx: int | None = None,
    last_conv_layer_name: str = "Conv_1",  # MobileNetV2's last conv layer
    image_size: tuple[int, int] = (224, 224),
) -> "np.ndarray | None":
    """
    Compute a Grad-CAM heatmap for a single image.

    Parameters
    ----------
    image_input           : image to explain
    model                 : the Keras model
    class_idx             : target class index (uses argmax if None)
    last_conv_layer_name  : name of the last convolutional layer in the base
    image_size            : (H, W) to resize

    Returns
    -------
    heatmap : np.ndarray of shape (H, W) with values in [0, 1], or None on error.
    """
    try:
        import tensorflow as tf

        img_array = preprocess_image(image_input, image_size=image_size)

        # Build a model that outputs (last_conv_activations, final_predictions)
        try:
            last_conv_layer = model.get_layer(last_conv_layer_name)
        except ValueError:
            # Fallback: search inside the base model (nested)
            last_conv_layer = None
            for layer in model.layers:
                if hasattr(layer, "layers"):
                    for sublayer in layer.layers:
                        if "conv" in sublayer.name.lower() and sublayer.output_shape[-1] >= 64:
                            last_conv_layer = sublayer
            if last_conv_layer is None:
                logger.warning("Could not find a suitable conv layer for Grad-CAM.")
                return None

        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[last_conv_layer.output, model.output],
        )

        with tf.GradientTape() as tape:
            inputs_tf = tf.cast(img_array, tf.float32)
            conv_outputs, predictions = grad_model(inputs_tf)
            if class_idx is None:
                class_idx = int(tf.argmax(predictions[0]))
            loss = predictions[:, class_idx]

        grads = tape.gradient(loss, conv_outputs)  # (1, H', W', C)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # (C,)
        conv_outputs = conv_outputs[0]  # (H', W', C)
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]  # (H', W', 1)
        heatmap = tf.squeeze(heatmap)  # (H', W')
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()

    except Exception as exc:
        logger.warning("Grad-CAM computation failed: %s", exc)
        return None


def overlay_gradcam(
    original_image: "np.ndarray",
    heatmap: "np.ndarray",
    alpha: float = 0.4,
) -> "np.ndarray":
    """
    Overlay a Grad-CAM heatmap on the original image.

    Parameters
    ----------
    original_image : shape (H, W, 3) uint8
    heatmap        : shape (h', w') float [0, 1]
    alpha          : heatmap opacity

    Returns
    -------
    np.ndarray of shape (H, W, 3) uint8
    """
    import cv2

    h, w = original_image.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_coloured = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_coloured = cv2.cvtColor(heatmap_coloured, cv2.COLOR_BGR2RGB)

    overlay = (alpha * heatmap_coloured + (1 - alpha) * original_image).astype(np.uint8)
    return overlay


# ──────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Predict the waste category of an image.")
    parser.add_argument("--image", required=True, help="Path to the image file.")
    parser.add_argument("--top_k", type=int, default=3, help="Number of top predictions to show.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    result = predict_single(args.image, top_k=args.top_k, config_path=args.config)

    if not result.is_valid:
        print(f"\n[ERROR] {result.error}")
        sys.exit(1)

    print(f"\n  Predicted Category : {result.predicted_class.upper()}")
    print(f"  Confidence         : {result.confidence*100:.2f}%  ({result.confidence_label})")
    print(f"\n  Top {args.top_k} Predictions:")
    for i, (cls, prob) in enumerate(result.top_predictions(args.top_k), 1):
        bar = "█" * int(prob * 30)
        print(f"    {i}. {cls:<12} {prob*100:6.2f}%  {bar}")
