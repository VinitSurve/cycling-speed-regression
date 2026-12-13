"""Train, evaluate, compare, and save cycling speed regression models."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cycling_speed_gradient.preprocessing import (
    fit_standardizer,
    transform_features,
    add_intercept,
)
from cycling_speed_gradient.regression import (
    fit_normal_equation,
    fit_batch_gradient_descent,
    fit_stochastic_gradient_descent,
    fit_mini_batch_gradient_descent,
    predict,
)
from cycling_speed_gradient.evaluation import regression_metrics


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/cycling_speed_dataset.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "reports/results"

FEATURES = ["road_gradient", "rider_weight"]
TARGET = "average_speed"
FINAL_MODEL = "Normal Equation"


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()

    X_train_raw = train[FEATURES].to_numpy()
    X_test_raw = test[FEATURES].to_numpy()

    y_train = train[TARGET].to_numpy()
    y_test = test[TARGET].to_numpy()

    means, stds = fit_standardizer(X_train_raw)

    X_train = add_intercept(
        transform_features(X_train_raw, means, stds)
    )
    X_test = add_intercept(
        transform_features(X_test_raw, means, stds)
    )

    model_functions = {
        "Normal Equation": lambda: (
            fit_normal_equation(X_train, y_train), None
        ),
        "Batch GD": lambda: fit_batch_gradient_descent(
            X_train, y_train, learning_rate=0.05, epochs=1000
        ),
        "SGD": lambda: fit_stochastic_gradient_descent(
            X_train, y_train,
            learning_rate=0.01,
            epochs=100,
            random_state=42,
        ),
        "Mini-batch GD": lambda: fit_mini_batch_gradient_descent(
            X_train, y_train,
            learning_rate=0.01,
            epochs=1000,
            batch_size=32,
            random_state=42,
        ),
    }

    results = []
    histories = []
    trained_models = {}

    for name, train_function in model_functions.items():
        start = time.perf_counter()
        beta, history = train_function()
        runtime = time.perf_counter() - start

        train_predictions = predict(X_train, beta)
        test_predictions = predict(X_test, beta)

        train_metrics = regression_metrics(
            y_train, train_predictions, len(FEATURES)
        )
        test_metrics = regression_metrics(
            y_test, test_predictions, len(FEATURES)
        )

        trained_models[name] = {
            "beta": beta,
            "test_predictions": test_predictions,
        }

        results.append({
            "Model": name,
            "Train_MSE": train_metrics["MSE"],
            "Test_MSE": test_metrics["MSE"],
            "Test_RMSE": test_metrics["RMSE"],
            "Test_MAE": test_metrics["MAE"],
            "Test_R2": test_metrics["R2"],
            "Adjusted_R2": test_metrics["Adjusted_R2"],
            "Runtime_seconds": runtime,
        })

        if history is not None:
            for epoch, loss in enumerate(history, start=1):
                histories.append({
                    "Model": name,
                    "Epoch": epoch,
                    "Training_MSE": loss,
                })

    comparison = pd.DataFrame(results)
    comparison.to_csv(
        RESULTS_DIR / "model_comparison.csv", index=False
    )

    history_df = pd.DataFrame(histories)
    history_df.to_csv(
        RESULTS_DIR / "training_history.csv", index=False
    )

    # Select the Normal Equation as the final model.
    final_beta = trained_models[FINAL_MODEL]["beta"]
    final_predictions = trained_models[FINAL_MODEL]["test_predictions"]

    # Convert standardized coefficients to original feature units.
    original_coefficients = final_beta[1:] / stds
    original_intercept = final_beta[0] - np.sum(
        final_beta[1:] * means / stds
    )

    final_test_metrics = regression_metrics(
        y_test, final_predictions, len(FEATURES)
    )

    model_data = {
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
        "test_metrics": {
            key: float(value)
            for key, value in final_test_metrics.items()
        },
        "training_observations": len(train),
        "testing_observations": len(test),
    }

    with open(MODEL_DIR / "final_model.json", "w") as file:
        json.dump(model_data, file, indent=4)

    # Save test predictions and residuals.
    prediction_df = pd.DataFrame({
        "observation_id": test["observation_id"].to_numpy(),
        "actual_speed": y_test,
        "predicted_speed": final_predictions,
        "residual": y_test - final_predictions,
    })

    prediction_df.to_csv(
        RESULTS_DIR / "test_predictions.csv", index=False
    )

    print("\nFINAL MODEL TRAINING REPORT")
    print("===========================")
    print(comparison.round(6).to_string(index=False))

    print("\nSELECTED FINAL MODEL:", FINAL_MODEL)
    print("Original-unit coefficients:")
    print(model_data["original_unit_coefficients"])

    print("\nSAVED OUTPUTS")
    print("Model:", MODEL_DIR / "final_model.json")
    print("Comparison:", RESULTS_DIR / "model_comparison.csv")
    print("Predictions:", RESULTS_DIR / "test_predictions.csv")
    print("Training history:", RESULTS_DIR / "training_history.csv")

    print("\nTraining pipeline completed successfully.")


if __name__ == "__main__":
    main()
