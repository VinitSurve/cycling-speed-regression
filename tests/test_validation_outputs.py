"""End-to-end validation tests against the generated dataset artifacts."""

from pathlib import Path

import pandas as pd
import pytest

from cycling_speed_gradient.config import (
    DATASET_COLUMNS,
    EXCLUDED_DEFAULT_WEIGHT_KG,
    PROCESSED_DATASET_CSV,
    REAL_RAW_CSV,
    REAL_WEIGHT_PROVENANCE_LABEL,
    SYNTHETIC_RAW_CSV,
    SYNTHETIC_WEIGHT_PROVENANCE_LABEL,
    TARGET_REAL_COUNT,
    TARGET_SYNTHETIC_COUNT,
    TARGET_TOTAL_COUNT,
)
from cycling_speed_gradient.validate import run_validation


def test_generated_csv_files_exist_and_pass_validation() -> None:
    assert REAL_RAW_CSV.exists()
    assert SYNTHETIC_RAW_CSV.exists()
    assert PROCESSED_DATASET_CSV.exists()

    real_df = pd.read_csv(REAL_RAW_CSV)
    synth_df = pd.read_csv(SYNTHETIC_RAW_CSV)
    proc_df = pd.read_csv(PROCESSED_DATASET_CSV)

    assert len(real_df) == TARGET_REAL_COUNT
    assert len(synth_df) == TARGET_SYNTHETIC_COUNT
    assert len(proc_df) == TARGET_TOTAL_COUNT
    assert list(proc_df.columns) == DATASET_COLUMNS

    assert (real_df["data_type"] == "real").all()
    assert (synth_df["data_type"] == "synthetic").all()
    assert (real_df["ride_athlete_weight_source"] == REAL_WEIGHT_PROVENANCE_LABEL).all()
    assert (synth_df["ride_athlete_weight_source"] == SYNTHETIC_WEIGHT_PROVENANCE_LABEL).all()
    assert (
        proc_df.loc[proc_df["data_type"] == "real", "ride_athlete_weight_source"]
        == "gc_ride_metadata_nondefault"
    ).all()
    assert "gc_ride_metadata_verified" not in set(proc_df["ride_athlete_weight_source"])
    assert real_df["athlete_id"].nunique() == TARGET_REAL_COUNT
    assert (real_df["rider_weight"] != EXCLUDED_DEFAULT_WEIGHT_KG).all()

    test_rows = proc_df[proc_df["split"] == "test"]
    assert len(test_rows) == 160
    assert (test_rows["data_type"] == "real").all()

    summary = run_validation()
    assert summary["status"] == "PASSED"
    assert summary["errors"] == []
    assert summary["provenance_and_leakage"]["invalid_real_weight_source"] == 0
    assert summary["provenance_and_leakage"]["invalid_synth_weight_source"] == 0


def test_validation_rejects_legacy_weight_provenance_label(tmp_path: Path) -> None:
    proc_df = pd.read_csv(PROCESSED_DATASET_CSV)
    bad_proc = proc_df.copy()
    first_real_idx = bad_proc.index[bad_proc["data_type"] == "real"][0]
    bad_proc.loc[first_real_idx, "ride_athlete_weight_source"] = "gc_ride_metadata_verified"

    bad_proc_path = tmp_path / "bad_processed.csv"
    bad_proc.to_csv(bad_proc_path, index=False, na_rep="NA")

    with pytest.raises(AssertionError, match="bad_weight_source=1/0"):
        run_validation(
            processed_path=bad_proc_path,
            summary_json_path=tmp_path / "summary.json",
            figures_dir=tmp_path / "figures",
        )
