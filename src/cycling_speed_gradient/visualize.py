"""Generate final regression model visualizations."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/cycling_speed_dataset.csv"
MODEL_PATH = ROOT / "models/final_model.json"
RESULTS_DIR = ROOT / "reports/results"
FIGURES_DIR = ROOT / "reports/figures"


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    predictions = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    history = pd.read_csv(RESULTS_DIR / "training_history.csv")
    comparison = pd.read_csv(RESULTS_DIR / "model_comparison.csv")

    with open(MODEL_PATH) as file:
        model = json.load(file)

    actual = predictions["actual_speed"].to_numpy()
    predicted = predictions["predicted_speed"].to_numpy()
    residuals = predictions["residual"].to_numpy()

    # 1. Actual vs predicted
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(actual, predicted, alpha=0.65)

    x_min = actual.min()
    x_max = actual.max()

    y_min = min(0, predicted.min())
    y_max = max(actual.max(), predicted.max())

    ax.plot(
        [x_min, x_max],
        [x_min, x_max],
        linestyle="--",
        label="Perfect prediction",
    )

    ax.set_xlim(x_min - 1, x_max + 1)
    ax.set_ylim(y_min - 1, y_max + 1)

    ax.set(
        xlabel="Actual speed (km/h)",
        ylabel="Predicted speed (km/h)",
        title="Actual vs Predicted Cycling Speed",
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=200)
    plt.close(fig)

    # 2. Residuals vs predicted
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(predicted, residuals, alpha=0.65)
    ax.axhline(0, linestyle="--")

    ax.set(
        xlabel="Predicted speed (km/h)",
        ylabel="Residual (km/h)",
        title="Residuals vs Predicted Speed",
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residuals_vs_predicted.png", dpi=200)
    plt.close(fig)

    # 3. Regression plane using original-unit coefficients
    coefficients = model["original_unit_coefficients"]

    gradient = np.linspace(
        df["road_gradient"].min(),
        df["road_gradient"].max(),
        40,
    )
    weight = np.linspace(
        df["rider_weight"].min(),
        df["rider_weight"].max(),
        40,
    )

    gradient_grid, weight_grid = np.meshgrid(gradient, weight)

    speed_grid = (
        coefficients["intercept"]
        + coefficients["road_gradient"] * gradient_grid
        + coefficients["rider_weight"] * weight_grid
    )

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        df["road_gradient"],
        df["rider_weight"],
        df["average_speed"],
        alpha=0.25,
        label="Observed data",
    )

    ax.plot_surface(
        gradient_grid,
        weight_grid,
        speed_grid,
        alpha=0.45,
    )

    ax.set(
        xlabel="Road gradient (%)",
        ylabel="Rider weight (kg)",
        zlabel="Average speed (km/h)",
        title="Multiple Linear Regression Plane",
    )

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "regression_plane.png", dpi=200)
    plt.close(fig)

    # 4. Training loss comparison
    fig, ax = plt.subplots(figsize=(9, 6))

    for name, group in history.groupby("Model"):
        ax.plot(
            group["Epoch"],
            group["Training_MSE"],
            label=name,
        )

    ax.set(
        xlabel="Epoch",
        ylabel="Training MSE",
        title="Gradient Descent Convergence Comparison",
    )
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "final_loss_comparison.png", dpi=200)
    plt.close(fig)

    # 5. Model test MSE comparison
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(comparison["Model"], comparison["Test_MSE"])

    ax.set(
        ylabel="Test MSE",
        title="Test Error Comparison Across Regression Algorithms",
    )
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "final_model_comparison.png", dpi=200)
    plt.close(fig)

    print("VISUALIZATION GENERATION COMPLETED")
    print("----------------------------------")

    for path in sorted(FIGURES_DIR.glob("*.png")):
        print(path.name)

    print("\nNew visualizations generated: 5")


if __name__ == "__main__":
    main()
