"""CLI script to evaluate trained models on the unseen test split."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_BATCH_SIZE, EUROSAT_CLASSES
from src.dataset import create_dataloaders
from src.evaluate import evaluate_all_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained CNN and MobileNetV2 models.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size.")
    parser.add_argument("--smoke-test", action="store_true", help="Evaluate on the smoke-test subset.")
    args = parser.parse_args()

    max_per_class = 25 if args.smoke_test else None
    _, _, test_loader, _ = create_dataloaders(
        batch_size=args.batch_size,
        max_per_class=max_per_class,
    )

    metrics = evaluate_all_models(
        test_loader=test_loader,
        class_names=EUROSAT_CLASSES,
    )
    print("\n[Evaluate] Evaluation and chart generation complete.")
    for model_name, vals in metrics.items():
        print(f"  {model_name}: Accuracy={vals['accuracy']*100:.2f}%, F1={vals['f1_score']*100:.2f}%")


if __name__ == "__main__":
    main()
