"""Cycling Speed vs Road Gradient dataset construction and validation package."""

from __future__ import annotations

import argparse

from cycling_speed_gradient.build_dataset import build_final_dataset
from cycling_speed_gradient.extract_real import extract_real_dataset
from cycling_speed_gradient.generate_synthetic import generate_synthetic_dataset
from cycling_speed_gradient.validate import run_validation


def main() -> None:
    """Run the end-to-end dataset construction and validation pipeline."""
    parser = argparse.ArgumentParser(
        description="Build and validate the 1,000-observation cycling speed vs gradient dataset."
    )
    parser.add_argument(
        "--skip-real-extract",
        action="store_true",
        help="Reuse existing data/raw/real_world_data.csv instead of streaming from Hugging Face.",
    )
    args = parser.parse_args()

    if not args.skip_real_extract:
        extract_real_dataset()
    generate_synthetic_dataset()
    build_final_dataset()
    run_validation()


if __name__ == "__main__":
    main()
