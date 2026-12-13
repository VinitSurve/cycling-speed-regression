"""Tests for prediction interface, model persistence, training, and visualizations."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cycling_speed_gradient.config import PROCESSED_DATASET_CSV, PROJECT_ROOT
from cycling_speed_gradient.predict import DEFAULT_MODEL_PATH, load_model, predict_speed
from cycling_speed_gradient.train import run_training_pipeline
from cycling_speed_gradient.visualize import generate_all_visualizations


def test_predict_speed_matches_saved_test_predictions_and_known_physics() -> None:
    model = load_model(DEFAULT_MODEL_PATH)
    df = pd.read_csv(PROCESSED_DATASET_CSV)
    test_preds = pd.read_csv(PROJECT_ROOT / "reports/results/test_predictions.csv")
    test_rows = df[df["split"] == "test"].reset_index(drop=True)

    # Batch predictions must exactly match saved test_predictions.csv
    preds = predict_speed(
        test_rows["road_gradient"].to_numpy(),
        test_rows["rider_weight"].to_numpy(),
        model=model,
    )
    assert isinstance(preds, np.ndarray)
    np.testing.assert_allclose(preds, test_preds["predicted_speed"].to_numpy(), atol=1e-10)

    # Physical sanity on known scalar examples: downhill > flat > steep climb
    v_down = predict_speed(-4.0, 72.0, model=model)
    v_flat = predict_speed(0.0, 72.0, model=model)
    v_climb = predict_speed(6.0, 72.0, model=model)
    assert isinstance(v_down, float)
    assert v_down > v_flat > v_climb > 0.0


def test_predict_speed_rejects_invalid_and_out_of_bounds_inputs() -> None:
    model = load_model(DEFAULT_MODEL_PATH)

    with pytest.raises(ValueError, match="finite"):
        predict_speed(float("nan"), 70.0, model=model)
    with pytest.raises(ValueError, match="finite"):
        predict_speed(0.0, float("inf"), model=model)
    with pytest.raises(ValueError, match="boolean"):
        predict_speed(True, 70.0, model=model)
    with pytest.raises(ValueError, match="numeric"):
        predict_speed("5.0", 70.0, model=model)
    with pytest.raises(ValueError, match="length"):
        predict_speed([0.0, 1.0], [70.0], model=model)
    with pytest.raises(ValueError, match="positive"):
        predict_speed(0.0, -5.0, model=model)
    with pytest.raises(ValueError, match="road_gradient"):
        predict_speed(35.0, 70.0, model=model)
    with pytest.raises(ValueError, match="rider_weight"):
        predict_speed(0.0, 200.0, model=model)


def test_training_and_visualization_pipeline_e2e_in_tmp_dir(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"

    artifacts = run_training_pipeline(
        data_path=PROCESSED_DATASET_CSV,
        model_dir=model_dir,
        results_dir=results_dir,
    )
    assert (model_dir / "final_model.json").exists()
    assert (results_dir / "model_comparison.csv").exists()
    assert (results_dir / "test_predictions.csv").exists()
    assert (results_dir / "training_history.csv").exists()
    assert (results_dir / "mathematical_diagnostics.json").exists()

    comp = artifacts["comparison"]
    assert set(comp["Model"]) == {"Normal Equation", "Batch GD", "SGD", "Mini-batch GD"}
    assert artifacts["model_data"]["training_observations"] == 840
    assert artifacts["model_data"]["testing_observations"] == 160
    assert (
        artifacts["diagnostics"]["svd_verification"]["max_abs_coef_diff_vs_normal_eq"]
        < 1e-12
    )

    generated = generate_all_visualizations(
        data_path=PROCESSED_DATASET_CSV,
        model_path=model_dir / "final_model.json",
        results_dir=results_dir,
        figures_dir=figures_dir,
    )
    assert len(generated) == 12
    for fig_path in generated:
        assert fig_path.exists()
        assert fig_path.stat().st_size > 1000
