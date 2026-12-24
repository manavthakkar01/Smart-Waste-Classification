"""
src/utils.py
Utility functions: configuration loading, logging setup, path resolution,
image validation, and miscellaneous helpers.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
import yaml

# Safe UTF-8 console output for Windows cmd/powershell
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ──────────────────────────────────────────────────────────────
# Project root resolution
# ──────────────────────────────────────────────────────────────

def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    # This file lives at <root>/src/utils.py
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = get_project_root()


# ──────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────

def setup_logger(name: str = "smart_waste", level: int = logging.INFO) -> logging.Logger:
    """Create and return a named logger that writes to stdout with colour."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


logger = setup_logger()


# ──────────────────────────────────────────────────────────────
# Configuration loading
# ──────────────────────────────────────────────────────────────

def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """
    Load and return the YAML configuration file.

    Parameters
    ----------
    config_path : optional path to config.yaml.
        Defaults to <project_root>/config/config.yaml.

    Returns
    -------
    dict  The parsed configuration dictionary.

    Raises
    ------
    FileNotFoundError  If the config file does not exist.
    yaml.YAMLError     If the file is not valid YAML.
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "config.yaml"
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            "Ensure config/config.yaml exists in the project root."
        )

    with open(config_path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    logger.debug("Loaded configuration from %s", config_path)
    return config


def load_recycling_guidance(guidance_path: str | Path | None = None) -> dict[str, Any]:
    """Load the recycling guidance JSON file."""
    if guidance_path is None:
        guidance_path = PROJECT_ROOT / "config" / "recycling_guidance.json"
    guidance_path = Path(guidance_path)

    if not guidance_path.exists():
        raise FileNotFoundError(
            f"Recycling guidance file not found: {guidance_path}"
        )

    with open(guidance_path, "r", encoding="utf-8") as fh:
        guidance = json.load(fh)

    return guidance


# ──────────────────────────────────────────────────────────────
# Path helpers
# ──────────────────────────────────────────────────────────────

def resolve_path(relative_path: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    return (PROJECT_ROOT / relative_path).resolve()


def ensure_dir(directory: str | Path) -> Path:
    """Create directory (and parents) if it does not exist. Return the Path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# ──────────────────────────────────────────────────────────────
# Image validation
# ──────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def is_valid_image(path: str | Path) -> bool:
    """
    Return True if *path* points to a readable image file.

    Uses Pillow to attempt opening the file — this catches corrupt files,
    truncated images, and unsupported formats.
    """
    try:
        from PIL import Image, UnidentifiedImageError  # lazy import

        path = Path(path)
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return False
        with Image.open(path) as img:
            img.verify()  # raises if corrupt
        return True
    except Exception:
        return False


def validate_image_file(path: str | Path) -> tuple[bool, str]:
    """
    Validate an image file and return (is_valid, message).

    Returns
    -------
    (True, "OK")                    — file is valid
    (False, <reason string>)        — file is invalid with reason
    """
    path = Path(path)

    if not path.exists():
        return False, f"File does not exist: {path}"
    if not path.is_file():
        return False, f"Path is not a file: {path}"
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False, (
            f"Unsupported extension '{path.suffix}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    try:
        from PIL import Image, UnidentifiedImageError  # lazy import

        with Image.open(path) as img:
            img.verify()
        return True, "OK"
    except Exception as exc:
        return False, f"Image validation failed: {exc}"


# ──────────────────────────────────────────────────────────────
# Class name helpers
# ──────────────────────────────────────────────────────────────

def load_class_names(class_names_path: str | Path | None = None) -> list[str]:
    """
    Load and return the list of class names from the saved JSON file.

    Returns
    -------
    list[str]  Ordered list of class names matching model output indices.

    Raises
    ------
    FileNotFoundError  If the class names file does not exist.
    """
    if class_names_path is None:
        cfg = load_config()
        class_names_path = PROJECT_ROOT / cfg["paths"]["class_names_file"]
    class_names_path = Path(class_names_path)

    if not class_names_path.exists():
        raise FileNotFoundError(
            f"Class names file not found: {class_names_path}\n"
            "Run training first to generate this file."
        )

    with open(class_names_path, "r", encoding="utf-8") as fh:
        class_names = json.load(fh)

    return class_names


def save_class_names(class_names: list[str], class_names_path: str | Path | None = None) -> None:
    """Save class names to JSON."""
    if class_names_path is None:
        cfg = load_config()
        class_names_path = PROJECT_ROOT / cfg["paths"]["class_names_file"]
    class_names_path = Path(class_names_path)
    ensure_dir(class_names_path.parent)

    with open(class_names_path, "w", encoding="utf-8") as fh:
        json.dump(class_names, fh, indent=2)

    logger.info("Saved class names to %s", class_names_path)


# ──────────────────────────────────────────────────────────────
# Training history helpers
# ──────────────────────────────────────────────────────────────

def save_history(history: dict, history_path: str | Path | None = None) -> None:
    """Serialise a Keras History.history dict to JSON."""
    if history_path is None:
        cfg = load_config()
        history_path = PROJECT_ROOT / cfg["paths"]["history_file"]
    history_path = Path(history_path)
    ensure_dir(history_path.parent)

    # Convert numpy floats to Python floats for JSON serialisation
    serialisable = {
        k: [float(v) for v in vals] for k, vals in history.items()
    }
    with open(history_path, "w", encoding="utf-8") as fh:
        json.dump(serialisable, fh, indent=2)

    logger.info("Saved training history to %s", history_path)


def load_history(history_path: str | Path | None = None) -> dict | None:
    """Load training history from JSON. Returns None if the file is missing."""
    if history_path is None:
        cfg = load_config()
        history_path = PROJECT_ROOT / cfg["paths"]["history_file"]
    history_path = Path(history_path)

    if not history_path.exists():
        return None

    with open(history_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ──────────────────────────────────────────────────────────────
# Formatting helpers
# ──────────────────────────────────────────────────────────────

def format_confidence(confidence: float) -> str:
    """Format a confidence float as a percentage string, e.g. '87.34%'."""
    return f"{confidence * 100:.2f}%"


def get_confidence_color(confidence: float) -> str:
    """Return a hex colour string based on confidence level."""
    if confidence >= 0.85:
        return "#1f7a3d"   # green — high confidence
    if confidence >= 0.60:
        return "#8a5a00"   # amber — medium confidence
    return "#b42332"        # red — low confidence


def get_confidence_label(confidence: float) -> str:
    """Return a human-readable confidence label."""
    if confidence >= 0.85:
        return "High Confidence"
    if confidence >= 0.60:
        return "Medium Confidence"
    return "Low Confidence"
