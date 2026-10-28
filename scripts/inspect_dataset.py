"""
scripts/inspect_dataset.py
Standalone script to inspect the Garbage Classification dataset.

Usage
-----
  python scripts/inspect_dataset.py
  python scripts/inspect_dataset.py --dataset_root data/garbage
  python scripts/inspect_dataset.py --save_chart
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_loader import DataLoader
from src.utils import logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect and validate the Garbage Classification dataset."
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default=None,
        help="Path to the dataset root (default: from config.yaml).",
    )
    parser.add_argument(
        "--save_chart",
        action="store_true",
        help="Save a class distribution chart to outputs/class_distribution.png.",
    )
    parser.add_argument(
        "--show_chart",
        action="store_true",
        help="Display the class distribution chart interactively.",
    )
    args = parser.parse_args()

    loader = DataLoader()

    if args.dataset_root:
        loader.dataset_root = Path(args.dataset_root)

    # Run inspection
    try:
        summary = loader.inspect(verbose=True)
    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}\n")
        sys.exit(1)

    # Overall verdict
    missing = summary["missing_classes"]
    total_invalid = sum(len(v) for v in summary["invalid_images"].values())

    if not missing and total_invalid == 0 and summary["total_valid"] > 0:
        print("  ✅  Dataset looks healthy — all 6 classes found, no corrupt images detected.")
    else:
        if missing:
            print(f"  ⚠   Missing classes: {missing}")
            print("      Ensure the dataset is fully extracted.")
        if total_invalid:
            print(f"  ⚠   {total_invalid} invalid/corrupt image(s) found.")
            print("      Consider removing or replacing them.")

    # Chart
    if args.save_chart or args.show_chart:
        chart_path = loader.plot_class_distribution(show=args.show_chart)
        if chart_path:
            print(f"\n  📊  Chart saved to: {chart_path}")

    # Per-class file listing (if any class has zero images)
    for cls, count in summary["counts"].items():
        if count == 0:
            logger.warning("Class '%s' has 0 images.", cls)


if __name__ == "__main__":
    main()
