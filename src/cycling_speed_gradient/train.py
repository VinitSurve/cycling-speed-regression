"""Train, evaluate, compare, and save cycling speed regression models."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cycling_speed_gradient.evaluation import regression_metrics, residual_analysis
from cycling_speed_gradient.math_foundations import (
    analyze_design_matrix,
    compute_bivariate_summary,
    monte_carlo_coefficient_simulation,
    svd_diagnostics,
)
from cycling_speed_gradient.preprocessing import (
    add_intercept,
    build_feature_matrix_and_target,
    fit_standardizer,
    transform_features,
    unstandardize_coefficients,
)
from cycling_speed_gradient.regression import (
    fit_batch_gradient_descent,
    fit_mini_batch_gradient_descent,
    fit_normal_equation,
    fit_stochastic_gradient_descent,
    predict,
)

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/cycling_speed_dataset.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "reports/results"

FEATURES = ["road_gradient", "rider_weight"]
TARGET = "average_speed"
FINAL_MODEL = "Normal Equation"


def run_training_pipeline(
    data_path: Path = DATA_PATH,
    model_dir: Path = MODEL_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Execute reproducible training, mathematical diagnostics, comparison, and saving."""
    if not data_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {data_path}")

    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    if "split" not in df.columns or "data_type" not in df.columns:
        raise ValueError("Dataset must contain 'split' and 'data_type' columns.")

    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()
    if train.empty or test.empty:
        raise ValueError("Both train and test splits must be non-empty.")
    if (test["data_type"] != "real").any():
        raise ValueError("Test split must contain strictly real observations.")
    if "athlete_id" in df.columns and (set(train["athlete_id"]) & set(test["athlete_id"])):
        raise ValueError("Athlete leakage detected between train and test splits.")

    X_train_raw, y_train = build_feature_matrix_and_target(train, FEATURES, TARGET)
    X_test_raw, y_test = build_feature_matrix_and_target(test, FEATURES, TARGET)

    # Fit standardizer strictly on training features to prevent data leakage.
    means, stds = fit_standardizer(X_train_raw)
    X_train = add_intercept(transform_features(X_train_raw, means, stds))
    X_test = add_intercept(transform_features(X_test_raw, means, stds))

    model_functions = {
        "Normal Equation": lambda: (fit_normal_equation(X_train, y_train), None),
        "Batch GD": lambda: fit_batch_gradient_descent(
            X_train, y_train, learning_rate=0.05, epochs=1000
        ),
        "SGD": lambda: fit_stochastic_gradient_descent(
            X_train,
            y_train,
            learning_rate=0.01,
            epochs=100,
            random_state=42,
        ),
        "Mini-batch GD": lambda: fit_mini_batch_gradient_descent(
            X_train,
            y_train,
            learning_rate=0.01,
            epochs=1000,
            batch_size=32,
            random_state=42,
        ),
    }

    results: list[dict[str, Any]] = []
    histories: list[dict[str, Any]] = []
    trained_models: dict[str, dict[str, Any]] = {}

    for name, train_function in model_functions.items():
        start = time.perf_counter()
        beta, history = train_function()
        runtime = time.perf_counter() - start

        train_predictions = predict(X_train, beta)
        test_predictions = predict(X_test, beta)

        train_metrics = regression_metrics(y_train, train_predictions, len(FEATURES))
        test_metrics = regression_metrics(y_test, test_predictions, len(FEATURES))

        trained_models[name] = {
            "beta": beta,
            "history": history,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "test_predictions": test_predictions,
        }

        results.append(
            {
                "Model": name,
                "Train_MSE": train_metrics["MSE"],
                "Test_MSE": test_metrics["MSE"],
                "Test_RMSE": test_metrics["RMSE"],
                "Test_MAE": test_metrics["MAE"],
                "Test_R2": test_metrics["R2"],
                "Adjusted_R2": test_metrics["Adjusted_R2"],
                "Runtime_seconds": runtime,
            }
        )

        if history is not None:
            for epoch, loss in enumerate(history, start=1):
                histories.append(
                    {
                        "Model": name,
                        "Epoch": epoch,
                        "Training_MSE": loss,
                    }
                )

    comparison = pd.DataFrame(results)
    comparison.to_csv(results_dir / "model_comparison.csv", index=False)

    history_df = pd.DataFrame(histories)
    history_df.to_csv(results_dir / "training_history.csv", index=False)

    # Select the Normal Equation as the final model.
    final_beta = trained_models[FINAL_MODEL]["beta"]
    final_predictions = trained_models[FINAL_MODEL]["test_predictions"]
    original_intercept, original_coefficients = unstandardize_coefficients(
        final_beta, means, stds
    )
    final_test_metrics = regression_metrics(y_test, final_predictions, len(FEATURES))

    model_data: dict[str, Any] = {
        "model": FINAL_MODEL,
        "target": TARGET,
        "features": FEATURES,
        "standardization": {
            "means": means.tolist(),
            "standard_deviations": stds.tolist(),
        },
        "standardized_coefficients": final_beta.tolist(),
        "original_unit_coefficients": {
            "intercept": float(original_intercept),
            FEATURES[0]: float(original_coefficients[0]),
            FEATURES[1]: float(original_coefficients[1]),
        },
        "test_metrics": {key: float(value) for key, value in final_test_metrics.items()},
        "training_observations": int(len(train)),
        "testing_observations": int(len(test)),
    }

    with open(model_dir / "final_model.json", "w", encoding="utf-8") as file:
        json.dump(model_data, file, indent=4)

    prediction_df = pd.DataFrame(
        {
            "observation_id": test["observation_id"].to_numpy(),
            "actual_speed": y_test,
            "predicted_speed": final_predictions,
            "residual": y_test - final_predictions,
        }
    )
    prediction_df.to_csv(results_dir / "test_predictions.csv", index=False)

    # Mathematical, matrix algebra, SVD, Monte Carlo, residual, and entropy diagnostics.
    ne_train_mse = float(trained_models["Normal Equation"]["train_metrics"]["MSE"])
    gd_convergence = {}
    for name in ("Batch GD", "SGD", "Mini-batch GD"):
        hist = trained_models[name]["history"]
        gd_convergence[name] = {
            "epochs": int(len(hist)),
            "initial_train_mse": float(hist[0]),
            "final_train_mse": float(hist[-1]),
            "abs_mse_diff_vs_normal_eq": float(abs(hist[-1] - ne_train_mse)),
        }

    diagnostics: dict[str, Any] = {
        "training_bivariate_summary": compute_bivariate_summary(
            X_train_raw, y_train, FEATURES, TARGET
        ),
        "design_matrix_algebra": {
            "raw_with_intercept": analyze_design_matrix(add_intercept(X_train_raw)),
            "standardized_with_intercept": analyze_design_matrix(X_train),
        },
        "svd_verification": svd_diagnostics(X_train, y_train),
        "residual_analysis_test": residual_analysis(y_test, final_predictions),
        "monte_carlo_coefficient_uncertainty": monte_carlo_coefficient_simulation(
            X_train, y_train, n_simulations=1000, seed=42
        ),
        "gd_convergence_summary": gd_convergence,
    }

    with open(results_dir / "mathematical_diagnostics.json", "w", encoding="utf-8") as file:
        json.dump(diagnostics, file, indent=2)

    return {
        "model_data": model_data,
        "comparison": comparison,
        "diagnostics": diagnostics,
    }


def main() -> None:
    """CLI entrypoint for training pipeline."""
    artifacts = run_training_pipeline()
    model_data = artifacts["model_data"]
    comparison = artifacts["comparison"]
    diag = artifacts["diagnostics"]

    print("\nFINAL MODEL TRAINING REPORT")
    print("===========================")
    print(comparison.round(6).to_string(index=False))

    print("\nSELECTED FINAL MODEL:", FINAL_MODEL)
    print("Original-unit coefficients:")
    print(model_data["original_unit_coefficients"])
    print(
        "SVD max abs diff vs Normal Equation:",
        f"{diag['svd_verification']['max_abs_coef_diff_vs_normal_eq']:.3e}",
    )

    print("\nSAVED OUTPUTS")
    print("Model:", MODEL_DIR / "final_model.json")
    print("Comparison:", RESULTS_DIR / "model_comparison.csv")
    print("Predictions:", RESULTS_DIR / "test_predictions.csv")
    print("Training history:", RESULTS_DIR / "training_history.csv")
    print("Diagnostics:", RESULTS_DIR / "mathematical_diagnostics.json")
    print("\nTraining pipeline completed successfully.")


if __name__ == "__main__":
    main()
