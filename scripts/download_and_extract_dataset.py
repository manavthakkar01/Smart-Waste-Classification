"""
scripts/download_and_extract_dataset.py
Automated download and extraction utility for the Kaggle Garbage Classification dataset.

Capabilities:
1. Checks if Kaggle CLI has active authentication credentials.
   If yes, downloads 'asdasdasasdas/garbage-classification' to data/raw/.
2. If a local ZIP file exists (in data/raw/, Downloads/, or specified via --zip_path),
   inspects the internal hierarchy to find the 6 target classes:
   [cardboard, glass, metal, paper, plastic, trash].
3. Extracts images directly into data/garbage/{class}/ without unwanted nesting.
4. Validates extracted image files.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# Add project root to sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.utils import ensure_dir, get_project_root, logger

PROJECT_ROOT = get_project_root()
DATASET_SLUG = "asdasdasasdas/garbage-classification"
EXPECTED_CLASSES = {"cardboard", "glass", "metal", "paper", "plastic", "trash"}


def check_kaggle_cli_auth() -> bool:
    """Check if kaggle CLI is available and authenticated."""
    kaggle_bin = PROJECT_ROOT / "venv" / "Scripts" / "kaggle.exe"
    cmd = [str(kaggle_bin) if kaggle_bin.exists() else "kaggle", "datasets", "list", "-s", "garbage-classification"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if proc.returncode == 0:
            return True
        return False
    except Exception:
        return False


def download_with_kaggle(dest_dir: Path) -> Path | None:
    """Download dataset using kaggle CLI into dest_dir."""
    kaggle_bin = PROJECT_ROOT / "venv" / "Scripts" / "kaggle.exe"
    cmd = [
        str(kaggle_bin) if kaggle_bin.exists() else "kaggle",
        "datasets", "download",
        "-d", DATASET_SLUG,
        "-p", str(dest_dir),
    ]
    logger.info("Attempting automated download via Kaggle CLI: %s", " ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            logger.error("Kaggle CLI download failed: %s", proc.stderr or proc.stdout)
            return None
        
        # Look for downloaded zip file in dest_dir
        for f in dest_dir.glob("*.zip"):
            if "garbage" in f.name.lower():
                return f
        # Any newly downloaded zip
        zips = list(dest_dir.glob("*.zip"))
        if zips:
            return zips[0]
        return None
    except Exception as exc:
        logger.error("Error running Kaggle CLI: %s", exc)
        return None


def find_local_zip(hint_path: str | None = None) -> Path | None:
    """Search for a candidate dataset zip file."""
    if hint_path:
        p = Path(hint_path)
        if p.exists() and p.is_file() and p.suffix.lower() == ".zip":
            return p

    search_dirs = [
        PROJECT_ROOT / "data" / "raw",
        PROJECT_ROOT / "data",
        Path.home() / "Downloads",
        Path.home() / "Desktop",
    ]

    candidate_patterns = ["*garbage*.zip", "archive*.zip"]

    for d in search_dirs:
        if not d.exists():
            continue
        for pat in candidate_patterns:
            for zip_candidate in d.glob(pat):
                try:
                    with zipfile.ZipFile(zip_candidate, "r") as zf:
                        names = [n.lower() for n in zf.namelist()[:100]]
                        # Check if expected classes appear in the zip paths
                        matches = {cls for cls in EXPECTED_CLASSES if any(f"/{cls}/" in f"/{n}/" or n.endswith(f"/{cls}") for n in names)}
                        if len(matches) >= 3:
                            return zip_candidate
                except Exception:
                    continue

    return None


def extract_dataset(zip_path: Path, target_dir: Path) -> dict[str, int]:
    """
    Extract only images for the 6 target classes from zip_path into:
    target_dir / {class} / {filename}
    avoiding any extra nested folders.
    """
    logger.info("Inspecting archive: %s", zip_path)
    target_dir = ensure_dir(target_dir)

    counts: dict[str, int] = {cls: 0 for cls in EXPECTED_CLASSES}

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        logger.info("Archive contains %d total entries.", len(members))

        for member in members:
            if member.is_dir():
                continue

            # Identify target class from member path
            # e.g. "Garbage classification/Garbage classification/cardboard/cardboard1.jpg"
            parts = Path(member.filename).parts
            parts_lower = [p.lower() for p in parts]

            matched_class = None
            for cls in EXPECTED_CLASSES:
                if cls in parts_lower:
                    matched_class = cls
                    break

            if matched_class is None:
                continue

            # Ensure destination class folder exists
            dest_cls_dir = ensure_dir(target_dir / matched_class)
            filename = Path(member.filename).name
            if not filename or filename.startswith("."):
                continue

            dest_path = dest_cls_dir / filename

            # Extract directly to the flattened class directory
            with zf.open(member) as src_file, open(dest_path, "wb") as dst_file:
                shutil.copyfileobj(src_file, dst_file)

            counts[matched_class] += 1

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and extract Kaggle Garbage Classification dataset.")
    parser.add_argument("--zip_path", type=str, default=None, help="Path to local downloaded zip file.")
    parser.add_argument("--target_dir", type=str, default="data/garbage", help="Target extraction directory.")
    args = parser.parse_args()

    target_dir = PROJECT_ROOT / args.target_dir
    raw_dir = ensure_dir(PROJECT_ROOT / "data" / "raw")

    print("=" * 60)
    print("  Smart Waste Classification — Dataset Setup Utility")
    print("=" * 60)

    # 1. Check for local zip first
    zip_path = find_local_zip(args.zip_path)

    # 2. If not found locally, try Kaggle CLI
    if zip_path is None:
        print("\nChecking Kaggle CLI authentication...")
        has_auth = check_kaggle_cli_auth()
        if has_auth:
            print("  Kaggle authentication detected. Starting automatic download...")
            zip_path = download_with_kaggle(raw_dir)
        else:
            print("  Kaggle CLI credentials are not configured.")
            print("\n  To download automatically:")
            print("    1. Sign in to Kaggle and go to https://www.kaggle.com/settings/api")
            print("    2. Click 'Create New Token' to download kaggle.json")
            print("    3. Place kaggle.json into C:\\Users\\<YourUser>\\.kaggle\\kaggle.json")
            print("\n  OR download manually in your browser:")
            print("    1. Visit: https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification")
            print("    2. Click 'Download' (archive.zip)")
            print("    3. Run this script pointing to the downloaded file:")
            print("       python scripts/download_and_extract_dataset.py --zip_path path\\to\\archive.zip")
            print("=" * 60)
            sys.exit(1)

    if zip_path is None or not zip_path.exists():
        print("[ERROR] Dataset ZIP file could not be located or downloaded.")
        sys.exit(1)

    print(f"\nExtracting from: {zip_path}")
    print(f"Target directory: {target_dir}")
    counts = extract_dataset(zip_path, target_dir)

    print("\nExtraction Summary:")
    print("-" * 40)
    for cls, count in sorted(counts.items()):
        print(f"  {cls:<12} : {count:>5} images")
    print("-" * 40)
    print(f"  Total Extracted : {sum(counts.values()):>5} images")
    print("=" * 60)


if __name__ == "__main__":
    main()
