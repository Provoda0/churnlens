"""Train ChurnLens from scratch and write deployment artifacts.

Usage:
    python scripts/train.py
    python scripts/train.py --data data/raw/Telco-Customer-Churn.csv --artifacts artifacts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from churnlens.config import ARTIFACTS_DIR, DATA_PATH  # noqa: E402
from churnlens.training import train_and_export  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to the Telco Customer Churn CSV")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR, help="Directory for model artifacts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    card = train_and_export(data_path=args.data, artifacts_dir=args.artifacts)

    mlp = card["metrics"]["mlp"]
    baseline = card["metrics"]["baseline_logistic_regression"]
    print(f"Trained {card['name']} v{card['version']} on {card['dataset']['rows_used']:,} customers")
    print(f"Architecture: {card['architecture']['input_dim']} -> {' -> '.join(map(str, card['architecture']['hidden_dims']))} -> 1 ({card['architecture']['parameters']:,} parameters)")
    print(f"Training: {card['training']['epochs_run']} epochs, best epoch {card['training']['best_epoch']}, validation ROC-AUC {card['training']['best_validation_roc_auc']:.4f}")
    print(f"Decision threshold (validation F1): {card['threshold']:.2f}")
    print()
    print(f"{'Metric':<12}{'MLP':>10}{'Baseline':>12}")
    for metric in ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]:
        print(f"{metric:<12}{mlp[metric]:>10.4f}{baseline[metric]:>12.4f}")
    print()
    print(f"Artifacts written to {args.artifacts.resolve()}")


if __name__ == "__main__":
    main()
