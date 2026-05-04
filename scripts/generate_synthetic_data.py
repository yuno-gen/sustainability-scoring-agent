"""Generate the synthetic dataset and write it to disk.

Usage::

    python -m scripts.generate_synthetic_data --n-samples 5000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.logger import get_logger  # noqa: E402
from app.services.synthetic_data import generate_dataset, to_dataframe  # noqa: E402

logger = get_logger("generate_synthetic_data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic sustainability dataset.")
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    output = Path(args.output) if args.output else settings.synthetic_dataset_path
    output.parent.mkdir(parents=True, exist_ok=True)

    batch = generate_dataset(n_samples=args.n_samples, random_state=args.random_state)
    df = to_dataframe(batch)
    df.to_csv(output, index=False)

    logger.info("Wrote %d rows to %s", len(df), output)
    print(df.head().to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
