"""Assemble the final 1,000-observation dataset with a reproducible real-only test split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from cycling_speed_gradient.config import (
    DATASET_COLUMNS,
    PROCESSED_DATASET_CSV,
    REAL_RAW_CSV,
    SPLIT_SEED,
    SYNTHETIC_RAW_CSV,
    TARGET_REAL_COUNT,
    TARGET_SYNTHETIC_COUNT,
    TEST_REAL_FRACTION,
)


def assign_real_only_test_split(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    test_fraction: float = TEST_REAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    """Combine real and synthetic data while reserving a real-only stratified test set."""
    if len(real_df) != TARGET_REAL_COUNT:
        raise ValueError(f"Expected {TARGET_REAL_COUNT} real rows, got {len(real_df)}")
    if len(synth_df) != TARGET_SYNTHETIC_COUNT:
        raise ValueError(
            f"Expected {TARGET_SYNTHETIC_COUNT} synthetic rows, got {len(synth_df)}"
        )

    real_out = real_df.copy()
    synth_out = synth_df.copy()

    # Stratify real-only train/test split across 5 road_gradient quantiles
    grad_bins = pd.qcut(real_out["road_gradient"], q=5, labels=False, duplicates="drop")
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=test_fraction, random_state=seed
    )
    train_idx, test_idx = next(splitter.split(real_out, grad_bins))

    real_splits = np.full(len(real_out), "train", dtype=object)
    real_splits[test_idx] = "test"
    real_out["split"] = real_splits

    # Synthetic data is strictly excluded from test evaluation
    synth_out["split"] = "train"

    combined = pd.concat([real_out, synth_out], ignore_index=True)
    # Double-check zero synthetic leakage and zero athlete overlap
    test_rows = combined[combined["split"] == "test"]
    if (test_rows["data_type"] != "real").any():
        raise AssertionError("Non-real observation leaked into test split!")
    train_aids = set(combined.loc[combined["split"] == "train", "athlete_id"])
    test_aids = set(test_rows["athlete_id"])
    if train_aids & test_aids:
        raise AssertionError("Athlete ID overlap detected between train and test splits!")

    return combined[DATASET_COLUMNS]


def build_final_dataset(
    real_path: Path = REAL_RAW_CSV,
    synth_path: Path = SYNTHETIC_RAW_CSV,
    output_path: Path = PROCESSED_DATASET_CSV,
) -> pd.DataFrame:
    """Load raw real and synthetic CSVs and write the combined processed dataset."""
    real_df = pd.read_csv(real_path)
    synth_df = pd.read_csv(synth_path)
    combined = assign_real_only_test_split(real_df, synth_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False, na_rep="NA")
    print(
        f"[build_dataset] Saved {len(combined)} rows "
        f"(real={len(real_df)}, synthetic={len(synth_df)}, "
        f"test_real={(combined['split'] == 'test').sum()}) to {output_path}"
    )
    return combined


if __name__ == "__main__":
    build_final_dataset()
