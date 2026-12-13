"""Unit tests for dataset assembly and real-only test-split integrity."""

import numpy as np
import pandas as pd

from cycling_speed_gradient.build_dataset import assign_real_only_test_split
from cycling_speed_gradient.config import (
    DATASET_COLUMNS,
    REAL_WEIGHT_PROVENANCE_LABEL,
    SYNTHETIC_WEIGHT_PROVENANCE_LABEL,
    TARGET_REAL_COUNT,
    TARGET_SYNTHETIC_COUNT,
)


def _make_mock_frame(n: int, data_type: str) -> pd.DataFrame:
    rng = np.random.default_rng(123 if data_type == "real" else 456)
    prefix = "OBS" if data_type == "real" else "SYN"
    ath_prefix = "real-ath-" if data_type == "real" else "SYNTH-"
    grad = rng.normal(0.2, 2.0, size=n)
    weight = rng.normal(72.0, 8.5, size=n)
    speed = np.clip(31.0 - 2.5 * grad + rng.normal(0.0, 4.0, size=n), 6.0, 75.0)
    return pd.DataFrame(
        {
            "observation_id": [f"{prefix}_{i:04d}" for i in range(1, n + 1)],
            "road_gradient": np.round(grad, 4),
            "rider_weight": np.round(weight, 4),
            "average_speed": np.round(speed, 4),
            "data_source": ["mock_src"] * n,
            "data_type": [data_type] * n,
            "source_reference": [
                f"osf:10.17605/OSF.IO/6HFPZ|athlete:{ath_prefix}{i}"
                if data_type == "real"
                else f"synthetic_seed:20261213|id:{i}"
                for i in range(1, n + 1)
            ],
            "athlete_id": [f"{ath_prefix}{i}" for i in range(1, n + 1)],
            "activity_id": [f"2020_01_01_00_{i:04d}" if data_type == "real" else "NA" for i in range(1, n + 1)],
            "sport": ["Bike" if data_type == "real" else "Synthetic Road Cycling"] * n,
            "segment_distance_m": [1005.0] * n,
            "segment_duration_s": np.round((1005.0 / (speed / 3.6)), 1),
            "elevation_change_m": np.round(1005.0 * grad / 100.0, 2),
            "gradient_residual_std_m": [0.8 if data_type == "real" else np.nan] * n,
            "ride_athlete_weight_source": [
                REAL_WEIGHT_PROVENANCE_LABEL
                if data_type == "real"
                else SYNTHETIC_WEIGHT_PROVENANCE_LABEL
            ] * n,
            "license": ["CC0-1.0"] * n,
            "osf_sha256": ["a" * 64 if data_type == "real" else "NA"] * n,
        }
    )


def test_real_only_test_split_has_zero_synthetic_and_zero_leakage() -> None:
    real_df = _make_mock_frame(TARGET_REAL_COUNT, "real")
    synth_df = _make_mock_frame(TARGET_SYNTHETIC_COUNT, "synthetic")

    combined = assign_real_only_test_split(real_df, synth_df)
    assert list(combined.columns) == DATASET_COLUMNS
    assert len(combined) == TARGET_REAL_COUNT + TARGET_SYNTHETIC_COUNT

    test_df = combined[combined["split"] == "test"]
    train_df = combined[combined["split"] == "train"]

    assert len(test_df) == int(TARGET_REAL_COUNT * 0.20)
    assert (test_df["data_type"] == "real").all()
    assert (combined.loc[combined["data_type"] == "synthetic", "split"] == "train").all()
    assert not (set(train_df["athlete_id"]) & set(test_df["athlete_id"]))
