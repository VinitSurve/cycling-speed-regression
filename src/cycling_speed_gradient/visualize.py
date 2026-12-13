"""Generate all data-exploration, diagnostic, and regression model visualizations."""

from __future__ import annotations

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


def plot_real_vs_synthetic_distributions(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot real vs. synthetic marginal density histograms for key variables."""
    real = df[df["data_type"] == "real"]
    synth = df[df["data_type"] == "synthetic"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    specs = [
        ("road_gradient", "Road Gradient (%)"),
        ("rider_weight", "Rider Weight (kg)"),
        ("average_speed", "Average Speed (km/h)"),
    ]
    for ax, (col, label) in zip(axes, specs):
        ax.hist(
            real[col],
            bins=28,
            density=True,
            alpha=0.55,
            label=f"Real (n={len(real)})",
            color="#1f77b4",
        )
        ax.hist(
            synth[col],
            bins=22,
            density=True,
            alpha=0.55,
            label=f"Synthetic (n={len(synth)})",
            color="#ff7f0e",
        )
        ax.set_xlabel(label)
        ax.set_ylabel("Probability Density")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    fig.suptitle("Real vs. Synthetic Marginal Distributions", fontsize=12)
    fig.tight_layout()
    out_path = figures_dir / "real_vs_synthetic_distributions.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_speed_vs_gradient_scatter(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot average speed vs. road gradient colored by real/synthetic provenance."""
    real = df[df["data_type"] == "real"]
    synth = df[df["data_type"] == "synthetic"]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.scatter(
        real["road_gradient"],
        real["average_speed"],
        alpha=0.45,
        s=18,
        label=f"Real (n={len(real)})",
        color="#1f77b4",
    )
    ax.scatter(
        synth["road_gradient"],
        synth["average_speed"],
        alpha=0.55,
        s=22,
        marker="^",
        label=f"Synthetic (n={len(synth)})",
        color="#ff7f0e",
    )
    ax.set_xlabel("Road Gradient (%)")
    ax.set_ylabel("Average Speed (km/h)")
    ax.set_title("Average Speed vs. Road Gradient by Data Type")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path = figures_dir / "speed_vs_gradient_scatter.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_feature_scatter_plots(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Plot individual feature-vs-target scatter plots with provenance and units."""
    real = df[df["data_type"] == "real"]
    synth = df[df["data_type"] == "synthetic"]
    saved: list[Path] = []

    feature_specs = [
        (
            "road_gradient",
            "Road Gradient (%)",
            "Road Gradient (%) vs. Cycling Speed (km/h)",
            "gradient_vs_speed.png",
        ),
        (
            "rider_weight",
            "Rider Weight (kg)",
            "Rider Weight (kg) vs. Cycling Speed (km/h)",
            "weight_vs_speed.png",
        ),
    ]
    for col, xlabel, title, filename in feature_specs:
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        ax.scatter(
            real[col],
            real["average_speed"],
            alpha=0.5,
            s=20,
            color="#1f77b4",
            label=f"Real (n={len(real)})",
        )
        ax.scatter(
            synth[col],
            synth["average_speed"],
            alpha=0.6,
            s=22,
            marker="^",
            color="#ff7f0e",
            label=f"Synthetic (n={len(synth)})",
        )
        # Overlay marginal linear trend over full dataset
        x_vals = df[col].to_numpy(dtype=np.float64)
        y_vals = df["average_speed"].to_numpy(dtype=np.float64)
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        x_line = np.linspace(float(x_vals.min()), float(x_vals.max()), 100)
        ax.plot(
            x_line,
            slope * x_line + intercept,
            color="#d62728",
            linestyle="--",
            linewidth=1.6,
            label=f"Linear trend (slope={slope:.3f})",
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Average Speed (km/h)")
        ax.set_title(title)
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        out_path = figures_dir / filename
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        saved.append(out_path)
    return saved


def _plot_actual_vs_predicted(predictions: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot actual vs. predicted speeds on the real-only test split."""
    actual = predictions["actual_speed"].to_numpy(dtype=np.float64)
    predicted = predictions["predicted_speed"].to_numpy(dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        actual,
        predicted,
        alpha=0.65,
        color="#1f77b4",
        label=f"Real test observations (n={len(actual)})",
    )
    x_min = float(actual.min())
    x_max = float(actual.max())
    y_min = float(min(0.0, predicted.min()))
    y_max = float(max(actual.max(), predicted.max()))

    ax.plot(
        [x_min, x_max],
        [x_min, x_max],
        linestyle="--",
        color="#d62728",
        label="Perfect prediction (y = x)",
    )
    ax.set_xlim(x_min - 1.0, x_max + 1.0)
    ax.set_ylim(y_min - 1.0, y_max + 1.0)
    ax.set_xlabel("Actual Speed (km/h)")
    ax.set_ylabel("Predicted Speed (km/h)")
    ax.set_title("Actual vs. Predicted Cycling Speed (Real-Only Test Set)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path = figures_dir / "actual_vs_predicted.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _plot_residual_diagnostics(predictions: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Plot residuals vs. predicted speeds and residual error distribution."""
    predicted = predictions["predicted_speed"].to_numpy(dtype=np.float64)
    residuals = predictions["residual"].to_numpy(dtype=np.float64)

    # 1. Residuals vs. Predicted
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        predicted,
        residuals,
        alpha=0.65,
        color="#1f77b4",
        label=f"Test residuals (n={len(residuals)})",
    )
    ax.axhline(0.0, linestyle="--", color="#d62728", label="Zero error line")
    ax.set_xlabel("Predicted Speed (km/h)")
    ax.set_ylabel("Residual (km/h)")
    ax.set_title("Residuals vs. Predicted Speed (Real-Only Test Set)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p1 = figures_dir / "residuals_vs_predicted.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)

    # 2. Two-panel residual analysis (residuals vs. predicted + histogram)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.scatter(predicted, residuals, alpha=0.65, color="#1f77b4", label="Test residuals")
    ax1.axhline(0.0, linestyle="--", color="#d62728", label="Zero error")
    ax1.set_xlabel("Predicted Speed (km/h)")
    ax1.set_ylabel("Residual (km/h)")
    ax1.set_title("Residuals vs. Predicted Speed")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.25)

    res_mean = float(np.mean(residuals))
    res_std = float(np.std(residuals, ddof=1))
    ax2.hist(
        residuals,
        bins=22,
        density=True,
        alpha=0.65,
        color="#1f77b4",
        label=f"Residuals (SD={res_std:.2f} km/h)",
    )
    x_grid = np.linspace(float(residuals.min()), float(residuals.max()), 150)
    normal_pdf = (1.0 / (res_std * np.sqrt(2.0 * np.pi))) * np.exp(
        -0.5 * ((x_grid - res_mean) / res_std) ** 2
    )
    ax2.plot(x_grid, normal_pdf, color="#d62728", linewidth=1.8, label="Normal reference")
    ax2.axvline(0.0, linestyle="--", color="#333333", linewidth=1.2)
    ax2.set_xlabel("Residual (km/h)")
    ax2.set_ylabel("Density")
    ax2.set_title("Residual Error Distribution")
    ax2.legend(frameon=False)
    ax2.grid(alpha=0.25)

    fig.suptitle("Residual Analysis — Normal Equation on Real-Only Test Set", fontsize=12)
    fig.tight_layout()
    p2 = figures_dir / "residual_plot.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    return [p1, p2]


def _plot_regression_plane(df: pd.DataFrame, model: dict, figures_dir: Path) -> Path:
    """Plot 3D regression plane using original-unit model coefficients."""
    coefficients = model["original_unit_coefficients"]
    gradient = np.linspace(float(df["road_gradient"].min()), float(df["road_gradient"].max()), 40)
    weight = np.linspace(float(df["rider_weight"].min()), float(df["rider_weight"].max()), 40)
    gradient_grid, weight_grid = np.meshgrid(gradient, weight)

    speed_grid = (
        coefficients["intercept"]
        + coefficients["road_gradient"] * gradient_grid
        + coefficients["rider_weight"] * weight_grid
    )

    real = df[df["data_type"] == "real"]
    synth = df[df["data_type"] == "synthetic"]

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        real["road_gradient"],
        real["rider_weight"],
        real["average_speed"],
        alpha=0.25,
        color="#1f77b4",
        label=f"Real data (n={len(real)})",
    )
    ax.scatter(
        synth["road_gradient"],
        synth["rider_weight"],
        synth["average_speed"],
        alpha=0.35,
        marker="^",
        color="#ff7f0e",
        label=f"Synthetic data (n={len(synth)})",
    )
    ax.plot_surface(
        gradient_grid,
        weight_grid,
        speed_grid,
        alpha=0.40,
        color="#2ca02c",
    )
    ax.set_xlabel("Road Gradient (%)")
    ax.set_ylabel("Rider Weight (kg)")
    ax.set_zlabel("Average Speed (km/h)")
    ax.set_title("Multiple Linear Regression Plane")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    out_path = figures_dir / "regression_plane.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _plot_gd_loss_and_convergence(history: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Plot gradient descent loss curves and convergence comparison."""
    # 1. Batch GD Loss Curve (linear + log scale)
    batch_hist = history[history["Model"] == "Batch GD"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.plot(batch_hist["Epoch"], batch_hist["Training_MSE"], color="#1f77b4", label="Batch GD MSE")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training MSE ((km/h)^2)")
    ax1.set_title("Batch GD Loss Curve (Linear Scale)")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.25)

    ax2.semilogy(batch_hist["Epoch"], batch_hist["Training_MSE"], color="#1f77b4", label="Batch GD MSE")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Training MSE (log scale)")
    ax2.set_title("Batch GD Loss Curve (Log Scale)")
    ax2.legend(frameon=False)
    ax2.grid(alpha=0.25)
    fig.suptitle("Gradient Descent — Loss Curve", fontsize=12)
    fig.tight_layout()
    p_loss = figures_dir / "gradient_descent_loss.png"
    fig.savefig(p_loss, dpi=200)
    plt.close(fig)

    # 2. First 100 epochs comparison across Batch GD, SGD, Mini-batch GD
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, group in history[history["Epoch"] <= 100].groupby("Model"):
        ax.plot(group["Epoch"], group["Training_MSE"], linewidth=1.8, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training MSE ((km/h)^2)")
    ax.set_title("Gradient Descent Convergence Comparison (Epochs 1–100)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p_comp100 = figures_dir / "gradient_descent_comparison.png"
    fig.savefig(p_comp100, dpi=200)
    plt.close(fig)

    # 3. Full training loss comparison across all epochs
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, group in history.groupby("Model"):
        ax.plot(group["Epoch"], group["Training_MSE"], linewidth=1.8, label=f"{name} (n={len(group)} ep)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training MSE ((km/h)^2)")
    ax.set_title("Full Training Loss Curves Across Gradient Descent Solvers")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p_full = figures_dir / "final_loss_comparison.png"
    fig.savefig(p_full, dpi=200)
    plt.close(fig)

    return [p_loss, p_comp100, p_full]


def _plot_model_comparison(comparison: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot test MSE and test R^2 comparison across regression algorithms."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    models = comparison["Model"].tolist()
    mses = comparison["Test_MSE"].to_numpy(dtype=np.float64)
    r2s = comparison["Test_R2"].to_numpy(dtype=np.float64)

    bars1 = ax1.bar(models, mses, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"][: len(models)])
    ax1.set_ylabel("Test MSE ((km/h)^2)")
    ax1.set_title("Test Mean Squared Error")
    ax1.tick_params(axis="x", rotation=15)
    ax1.set_ylim(0.0, float(mses.max()) * 1.15)
    ax1.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars1, mses):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + float(mses.max()) * 0.02,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    bars2 = ax2.bar(models, r2s, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"][: len(models)])
    ax2.set_ylabel("Test R^2")
    ax2.set_title("Test Coefficient of Determination (R^2)")
    ax2.tick_params(axis="x", rotation=15)
    ax2.set_ylim(0.0, max(0.65, float(r2s.max()) * 1.2))
    ax2.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars2, r2s):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle("Model Comparison Across Regression Algorithms (Real-Only Test Set)", fontsize=12)
    fig.tight_layout()
    out_path = figures_dir / "final_model_comparison.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def generate_all_visualizations(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate all required EDA, diagnostic, and regression visualizations."""
    for required in (
        data_path,
        model_path,
        results_dir / "test_predictions.csv",
        results_dir / "training_history.csv",
        results_dir / "model_comparison.csv",
    ):
        if not required.exists():
            raise FileNotFoundError(f"Required input artifact missing: {required}")

    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    predictions = pd.read_csv(results_dir / "test_predictions.csv")
    history = pd.read_csv(results_dir / "training_history.csv")
    comparison = pd.read_csv(results_dir / "model_comparison.csv")
    with open(model_path, encoding="utf-8") as file:
        model = json.load(file)

    generated: list[Path] = []
    generated.append(plot_real_vs_synthetic_distributions(df, figures_dir))
    generated.append(plot_speed_vs_gradient_scatter(df, figures_dir))
    generated.extend(_plot_feature_scatter_plots(df, figures_dir))
    generated.append(_plot_actual_vs_predicted(predictions, figures_dir))
    generated.extend(_plot_residual_diagnostics(predictions, figures_dir))
    generated.append(_plot_regression_plane(df, model, figures_dir))
    generated.extend(_plot_gd_loss_and_convergence(history, figures_dir))
    generated.append(_plot_model_comparison(comparison, figures_dir))
    return generated


def main() -> None:
    """CLI entrypoint to generate all visualizations."""
    generated = generate_all_visualizations()
    print("VISUALIZATION GENERATION COMPLETED")
    print("----------------------------------")
    for path in generated:
        print(path.name)
    print(f"\nVisualizations generated: {len(generated)}")


if __name__ == "__main__":
    main()
