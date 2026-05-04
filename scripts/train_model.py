"""CLI entry point for training the scoring model.

Usage::

    python -m scripts.train_model --n-samples 3000 --random-state 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running this file directly: ``python scripts/train_model.py``
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.logger import get_logger  # noqa: E402
from app.services.scoring_model import ScoringModel  # noqa: E402
from app.services.synthetic_data import generate_dataset, to_dataframe  # noqa: E402

logger = get_logger("train_model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the sustainability scoring model.")
    parser.add_argument("--n-samples", type=int, default=2000, help="Synthetic sample count.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--save-dataset",
        action="store_true",
        help="Persist the generated synthetic dataset to data/synthetic_dataset.csv.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()

    batch = generate_dataset(n_samples=args.n_samples, random_state=args.random_state)

    if args.save_dataset:
        df = to_dataframe(batch)
        settings.synthetic_dataset_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(settings.synthetic_dataset_path, index=False)
        logger.info("Wrote synthetic dataset to %s", settings.synthetic_dataset_path)

    model = ScoringModel()
    metrics = model.train(batch=batch, n_samples=args.n_samples, random_state=args.random_state)
    model.save(settings.model_path)

    print(
        "\nTraining complete:\n"
        f"  backend     : {metrics.backend}\n"
        f"  n_samples   : {metrics.n_samples}\n"
        f"  train R^2   : {metrics.train_r2:.4f}\n"
        f"  test  R^2   : {metrics.test_r2:.4f}\n"
        f"  test  MAE   : {metrics.test_mae:.4f}\n"
        f"  test  RMSE  : {metrics.test_rmse:.4f}\n"
        f"  saved to    : {settings.model_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
