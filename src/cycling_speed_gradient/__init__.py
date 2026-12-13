"""Cycling Speed vs Road Gradient dataset, modeling, evaluation, and visualization package."""

from __future__ import annotations

import argparse


def main() -> None:
    """Run the end-to-end dataset, validation, training, and visualization pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the complete cycling speed vs gradient regression pipeline."
    )
    parser.add_argument(
        "--skip-real-extract",
        action="store_true",
        help="Reuse existing data/raw/real_world_data.csv instead of streaming from Hugging Face.",
    )
    parser.add_argument(
        "--data-only",
        action="store_true",
        help="Run dataset generation and validation without model training and plotting.",
    )
    args = parser.parse_args()

    from cycling_speed_gradient.build_dataset import build_final_dataset
    from cycling_speed_gradient.extract_real import extract_real_dataset
    from cycling_speed_gradient.generate_synthetic import generate_synthetic_dataset
    from cycling_speed_gradient.validate import run_validation

    if not args.skip_real_extract:
        extract_real_dataset()
    generate_synthetic_dataset()
    build_final_dataset()
    run_validation()

    if not args.data_only:
        from cycling_speed_gradient.train import run_training_pipeline
        from cycling_speed_gradient.visualize import generate_all_visualizations

        run_training_pipeline()
        generate_all_visualizations()


if __name__ == "__main__":
    main()
