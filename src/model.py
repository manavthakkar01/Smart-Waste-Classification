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
  Phase 2 — unfreeze upper N layers, fine-tune with low learning rate (optional)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.utils import ensure_dir, get_project_root, load_config, logger

PROJECT_ROOT = get_project_root()


def build_model(
    num_classes: int = 6,
    config_path: str | Path | None = None,
    weights: str | None = "imagenet",
) -> "tf.keras.Model":
    """
    Build and return the MobileNetV2 transfer-learning model.

    Parameters
    ----------
    num_classes : number of output classes (default 6)
    config_path : optional path to config.yaml
    weights     : pretrained weights for the base ('imagenet' or None)

    Returns
    -------
    Compiled tf.keras.Model ready for Phase 1 training.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers
    from tensorflow.keras.applications import MobileNetV2

    cfg = load_config(config_path)
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    input_shape = tuple(model_cfg["input_shape"])          # (224, 224, 3)
    dropout_rate = model_cfg.get("dropout_rate", 0.3)
    dense_units = model_cfg.get("dense_units", 128)

    logger.info(
        "Building MobileNetV2 model | input_shape=%s | num_classes=%d | weights=%s",
        input_shape, num_classes, weights
    )

    # ── Base model ──────────────────────────────────────────
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False  # freeze during head-training phase

    # ── Classification head ─────────────────────────────────
    inputs = tf.keras.Input(shape=input_shape, name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(dense_units, activation="relu", name="head_dense")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="SmartWasteClassifier")

    # ── Compile for Phase 1 ─────────────────────────────────
    optimizer = tf.keras.optimizers.Adam(learning_rate=train_cfg["learning_rate"])
    model.compile(
        optimizer=optimizer,
        loss=train_cfg["loss"],
        metrics=["accuracy"],
    )

    logger.info("Model built and compiled. Total params: {:,}".format(model.count_params()))
    return model


def enable_fine_tuning(
    model: "tf.keras.Model",
    config_path: str | Path | None = None,
) -> "tf.keras.Model":
    """
    Unlock the upper layers of the MobileNetV2 base and recompile
    with a lower learning rate for Phase 2 fine-tuning.

    Parameters
    ----------
    model       : the model returned by build_model (already trained Phase 1)
    config_path : optional path to config.yaml

    Returns
    -------
    The same model, now configured for fine-tuning.
    """
    import tensorflow as tf

    cfg = load_config(config_path)
    ft_cfg = cfg["fine_tuning"]
    unfreeze_from = ft_cfg.get("unfreeze_from_layer", 100)
    lr = ft_cfg.get("learning_rate", 1e-4)

    # The base model is the first layer of the functional model
    base_model = model.layers[1]  # index 1 = MobileNetV2 base
    base_model.trainable = True

    # Freeze layers before the unfreeze point
    for layer in base_model.layers[:unfreeze_from]:
        layer.trainable = False

    trainable_count = sum(1 for l in base_model.layers[unfreeze_from:])
    logger.info(
        "Fine-tuning enabled: unfreezing %d layers from index %d onward.",
        trainable_count, unfreeze_from
    )

    # Recompile with lower learning rate
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(
        optimizer=optimizer,
        loss=cfg["training"]["loss"],
        metrics=["accuracy"],
    )

    return model


def load_model(
    model_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> "tf.keras.Model":
    """
    Load and return a saved Keras model from disk.

    Parameters
    ----------
    model_path  : explicit path to the .keras / .h5 file.
                  Defaults to the value in config.yaml → paths.best_model.

    Returns
    -------
    Loaded tf.keras.Model

    Raises
    ------
    FileNotFoundError  If the model file does not exist.
    """
    import tensorflow as tf

    if model_path is None:
        cfg = load_config(config_path)
        model_path = PROJECT_ROOT / cfg["paths"]["best_model"]
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n\n"
            "Please train the model first:\n"
            "  python -m src.train\n\n"
            "Or follow the README for dataset setup and training instructions."
        )

    logger.info("Loading model from %s", model_path)
    model = tf.keras.models.load_model(str(model_path))
    logger.info("Model loaded successfully.")
    return model


def get_model_summary(model: "tf.keras.Model") -> str:
    """Return the model summary as a string."""
    lines = []
    model.summary(print_fn=lambda x: lines.append(x))
    return "\n".join(lines)


def build_callbacks(
    config_path: str | Path | None = None,
) -> list:
    """
    Build and return a list of Keras training callbacks based on config.yaml.

    Returns
    -------
    list of tf.keras.callbacks.*
    """
    import tensorflow as tf

    cfg = load_config(config_path)
    cb_cfg = cfg["callbacks"]
    paths_cfg = cfg["paths"]

    model_path = ensure_dir(PROJECT_ROOT / paths_cfg["model_dir"]) / "best_model.keras"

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

    # Reduce LR on plateau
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

    # TensorBoard logging (optional)
    log_dir = ensure_dir(PROJECT_ROOT / "outputs" / "tensorboard_logs")
    callbacks.append(
        tf.keras.callbacks.TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=0,
            write_graph=False,
        )
    )

    return callbacks
