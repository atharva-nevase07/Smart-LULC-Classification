"""CLI script to download, extract, validate, and split the EuroSAT RGB dataset."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import create_or_load_splits, download_eurosat, get_dataset_statistics


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare EuroSAT RGB dataset.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and regenerate train/val/test splits.",
    )
    args = parser.parse_args()

    root = download_eurosat(force=args.force)
    splits_df = create_or_load_splits(force=args.force)
    stats = get_dataset_statistics()

    print("\nDataset Summary:")
    print(f"  Root directory : {root}")
    print(f"  Total images   : {len(splits_df)}")
    if stats:
        print(f"  Classes        : {stats['num_classes']}")
        print(f"  Split counts   : {stats['split_counts']}")


if __name__ == "__main__":
    main()
