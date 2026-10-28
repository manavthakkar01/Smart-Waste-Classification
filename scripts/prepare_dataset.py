"""
scripts/prepare_dataset.py
Optional script to validate and copy dataset images to data/processed/.

This script:
  1. Reads images from data/garbage/{class}/*.jpg|png|...
  2. Validates each image (readable, correct dimensions)
  3. Copies valid images to data/processed/{class}/
  4. Reports skipped/corrupt files

Usage
-----
  python scripts/prepare_dataset.py
  python scripts/prepare_dataset.py --force   # overwrite existing processed/ files
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_loader import DataLoader
from src.utils import SUPPORTED_EXTENSIONS, ensure_dir, get_project_root, is_valid_image, logger

PROJECT_ROOT = get_project_root()


def prepare(force: bool = False) -> None:
    from src.utils import load_config
    cfg = load_config()
    processed_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["processed_dir"])

    loader = DataLoader()
    try:
        class_dirs = loader.find_class_directories()
    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}\n")
        sys.exit(1)

    total_copied = 0
    total_skipped = 0

    for cls, src_dir in sorted(class_dirs.items()):
        dst_dir = ensure_dir(processed_dir / cls)
        cls_files = [
            f for f in src_dir.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        print(f"\n  Processing class '{cls}' ({len(cls_files)} files) …")

        for src_file in cls_files:
            dst_file = dst_dir / src_file.name
            if dst_file.exists() and not force:
                total_copied += 1
                continue
            if is_valid_image(src_file):
                shutil.copy2(src_file, dst_file)
                total_copied += 1
            else:
                logger.warning("Skipping corrupt/unreadable image: %s", src_file)
                total_skipped += 1

    print(f"\n  ✅  Done. Copied: {total_copied} | Skipped: {total_skipped}")
    print(f"  Processed dataset at: {processed_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare and validate the dataset into data/processed/."
    )
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing files in data/processed/.")
    args = parser.parse_args()
    prepare(force=args.force)
