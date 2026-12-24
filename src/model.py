
"""
src/model.py
MobileNetV2 transfer-learning model builder for 6-class waste classification.

Architecture
------------
1. MobileNetV2 base (pretrained on ImageNet, frozen during head training)
2. GlobalAveragePooling2D
3. Dense(128, relu) + BatchNormalization
4. Dropout(0.3)
5. Dense(6, softmax)

Two training phases:
  Phase 1 — freeze base, train head only
  Phase 2 — unfreeze upper N layers, fine-tune with low learning rate
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

from src.utils import ensure_dir, get_project_root, load_config, logger

PROJECT_ROOT = get_project_root()


# ============================================================
# BUILD MODEL
# ============================================================

def build_model(
    num_classes: int = 6,
    config_path: str | Path | None = None,
    weights: str | None = "imagenet",
) -> "tf.keras.Model":
    """
    Build and return the MobileNetV2 transfer-learning model.
    """

    import tensorflow as tf
    from tensorflow.keras import layers
    from tensorflow.keras.applications import MobileNetV2

    cfg = load_config(config_path)
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    input_shape = tuple(model_cfg["input_shape"])
    dropout_rate = model_cfg.get("dropout_rate", 0.3)
    dense_units = model_cfg.get("dense_units", 128)

    logger.info(
        "Building MobileNetV2 model | input_shape=%s | num_classes=%d | weights=%s",
        input_shape,
        num_classes,
        weights,
    )

    # Base model
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )

    base_model.trainable = False

    # Classification head
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(
        dense_units,
        activation="relu",
        name="head_dense",
    )(x)

    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="predictions",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="SmartWasteClassifier",
    )

    # Compile
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=train_cfg["learning_rate"]
    )

    model.compile(
        optimizer=optimizer,
        loss=train_cfg["loss"],
        metrics=["accuracy"],
    )

    logger.info(
        "Model built successfully. Total params: %s",
        f"{model.count_params():,}",
    )

    return model


# ============================================================
# ENABLE FINE-TUNING
# ============================================================

def enable_fine_tuning(
    model: "tf.keras.Model",
    config_path: str | Path | None = None,
) -> "tf.keras.Model":
    """
    Unlock upper MobileNetV2 layers and recompile
    with a lower learning rate for Phase 2.
    """

    import tensorflow as tf

    cfg = load_config(config_path)
    ft_cfg = cfg["fine_tuning"]

    unfreeze_from = ft_cfg.get("unfreeze_from_layer", 100)
    lr = ft_cfg.get("learning_rate", 1e-4)

    base_model = model.layers[1]
    base_model.trainable = True

    for layer in base_model.layers[:unfreeze_from]:
        layer.trainable = False

    trainable_count = sum(
        1 for layer in base_model.layers[unfreeze_from:]
        if layer.trainable
    )

    logger.info(
        "Fine-tuning enabled: unfreezing %d layers from index %d.",
        trainable_count,
        unfreeze_from,
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    model.compile(
        optimizer=optimizer,
        loss=cfg["training"]["loss"],
        metrics=["accuracy"],
    )

    return model


# ============================================================
# LOAD MODEL WITH DEPLOYMENT DIAGNOSTICS
# ============================================================

def load_model(
    model_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> "tf.keras.Model":
    """
    Load a saved Keras model with detailed diagnostics.

    Default model:
        config.yaml -> paths.best_model
    """

    import tensorflow as tf
    import keras

    if model_path is None:
        cfg = load_config(config_path)
        model_path = PROJECT_ROOT / cfg["paths"]["best_model"]

    model_path = Path(model_path)

    # Check model existence
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n\n"
            "Please ensure the trained model exists."
        )

    logger.info("=" * 60)
    logger.info("MODEL LOADING DIAGNOSTICS")
    logger.info("=" * 60)

    # Model information
    logger.info("Model path: %s", model_path.resolve())
    logger.info("Model size: %s bytes", model_path.stat().st_size)

    logger.info("Python TensorFlow version: %s", tf.__version__)
    logger.info("Standalone Keras version: %s", keras.__version__)
    logger.info("Keras backend: %s", keras.backend.backend())

    # SHA256 verification (read in chunks)
    sha256 = hashlib.sha256()

    with open(model_path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            sha256.update(chunk)

    logger.info("Model SHA256: %s", sha256.hexdigest())
    logger.info("Starting model deserialization...")

    try:
        model = tf.keras.models.load_model(
            str(model_path),
            compile=False,
        )

        logger.info("MODEL LOADED SUCCESSFULLY!")
        logger.info("Model input shape: %s", model.input_shape)
        logger.info("Model output shape: %s", model.output_shape)
        logger.info("Model parameters: %s", model.count_params())

        logger.info("=" * 60)

        return model

    except Exception:
        logger.exception("MODEL LOADING FAILED")
        raise


# ============================================================
# MODEL SUMMARY
# ============================================================

def get_model_summary(model: "tf.keras.Model") -> str:
    """Return model summary as a string."""

    lines = []

    model.summary(
        print_fn=lambda line: lines.append(line)
    )

    return "\n".join(lines)


# ============================================================
# TRAINING CALLBACKS
# ============================================================

def build_callbacks(
    config_path: str | Path | None = None,
) -> list:
    """
    Build training callbacks based on config.yaml.
    """

    import tensorflow as tf

    cfg = load_config(config_path)

    cb_cfg = cfg["callbacks"]
    paths_cfg = cfg["paths"]

    model_path = (
        ensure_dir(PROJECT_ROOT / paths_cfg["model_dir"])
        / "best_model.keras"
    )

    callbacks = []

    # Early stopping
    es_cfg = cb_cfg["early_stopping"]

    callbacks.append(
        tf.keras.callbacks.EarlyStopping(
            monitor=es_cfg["monitor"],
            patience=es_cfg["patience"],
            restore_best_weights=es_cfg["restore_best_weights"],
            verbose=1,
        )
    )

    # Model checkpoint
    ckpt_cfg = cb_cfg["model_checkpoint"]

    callbacks.append(
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor=ckpt_cfg["monitor"],
            save_best_only=ckpt_cfg["save_best_only"],
            verbose=1,
        )
    )

    # Reduce learning rate
    lr_cfg = cb_cfg["reduce_lr"]

    callbacks.append(
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=lr_cfg["monitor"],
            factor=lr_cfg["factor"],
            patience=lr_cfg["patience"],
            min_lr=lr_cfg["min_lr"],
            verbose=1,
        )
    )

    # TensorBoard
    log_dir = ensure_dir(
        PROJECT_ROOT / "outputs" / "tensorboard_logs"
    )

    callbacks.append(
        tf.keras.callbacks.TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=0,
            write_graph=False,
        )
    )

    return callbacks
