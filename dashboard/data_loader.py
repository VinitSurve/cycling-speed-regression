"""Read-only data and artifact loader for the Streamlit presentation dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "cycling_speed_dataset.csv"
FINAL_MODEL_PATH = PROJECT_ROOT / "models" / "final_model.json"
VALIDATION_SUMMARY_PATH = PROJECT_ROOT / "reports" / "validation_summary.json"
MODEL_COMPARISON_PATH = PROJECT_ROOT / "reports" / "results" / "model_comparison.csv"
TRAINING_HISTORY_PATH = PROJECT_ROOT / "reports" / "results" / "training_history.csv"
TEST_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "results" / "test_predictions.csv"
MATH_DIAGNOSTICS_PATH = PROJECT_ROOT / "reports" / "results" / "mathematical_diagnostics.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

FIGURE_FILES: list[tuple[str, str, str, str]] = [
    (
        "Exploratory Analysis",
        "gradient_vs_speed.png",
        "Road Gradient (%) vs. Cycling Speed (km/h)",
        "Full dataset (N=1,000: 800 real, 200 synthetic) with univariate linear trendline (-2.723 km/h per %); training Pearson r = -0.6555.",
    ),
    (
        "Exploratory Analysis",
        "weight_vs_speed.png",
        "Rider Weight (kg) vs. Cycling Speed (km/h)",
        "Full dataset (N=1,000) showing wide speed scatter at every body weight (univariate trend +0.034 km/h/kg; training r = +0.0623) and the missing 75.0 kg unset-default notch.",
    ),
    (
        "Exploratory Analysis",
        "speed_vs_gradient_scatter.png",
        "Average Speed vs. Road Gradient by Data Type",
        "Clean exploratory scatter highlighting consistent steep climb deceleration (+2% to +14.18%) and faster descent speeds (-8.78% to -2%) across provenance types.",
    ),
    (
        "Exploratory Analysis",
        "real_vs_synthetic_distributions.png",
        "Real vs. Synthetic Marginal Distributions",
        "Density histograms comparing Real (n=800) vs. Synthetic (n=200): Kolmogorov-Smirnov p=0.1666 (gradient), p=0.7581 (weight), and p=0.2659 (speed). Note the 75.0 kg notch in real rider weight.",
    ),
    (
        "Regression Surface",
        "regression_plane.png",
        "Fitted 3D Multiple Linear Regression Plane",
        "All 1,000 observations alongside the Normal Equation surface (Speed = 28.529107 - 2.773733 × Gradient + 0.026803 × Weight) shown as the green semi-transparent plane (unlabeled in frozen legend box).",
    ),
    (
        "Optimization & Convergence",
        "gradient_descent_loss.png",
        "Batch Gradient Descent Loss Curve (Linear & Log Scale)",
        "Monotonic training MSE decay from 788.0693 to 44.290893 over 1,000 epochs (lr=0.05), converging within 7.11e-15 of the Normal Equation optimum.",
    ),
    (
        "Optimization & Convergence",
        "gradient_descent_comparison.png",
        "Gradient Descent Convergence Comparison (Epochs 1-100)",
        "Comparison across the first 100 epochs: SGD (840 single-sample updates/epoch) and Mini-batch GD (batch_size=32, 27 updates/epoch) reach near-minimal MSE earlier per epoch than Batch GD.",
    ),
    (
        "Optimization & Convergence",
        "final_loss_comparison.png",
        "Full Training Loss Horizon Across Gradient Descent Solvers",
        "Complete training MSE trajectories: Batch GD (1,000 ep -> 44.290893), Mini-batch GD (1,000 ep -> 44.293317), and SGD (100 ep -> 44.295973).",
    ),
    (
        "Model Evaluation & Residuals",
        "final_model_comparison.png",
        "Model Comparison Across Regression Algorithms (Real-Only Test Set)",
        "Test MSE (~41.89) and Test R² (~0.4961) across Normal Equation, Batch GD, SGD, and Mini-batch GD evaluated on the strictly real-only holdout test split (n=160).",
    ),
    (
        "Model Evaluation & Residuals",
        "actual_vs_predicted.png",
        "Actual vs. Predicted Cycling Speed (Real-Only Test Set)",
        "Test predictions (n=160, R²=0.4961, RMSE=6.4719 km/h) vs. y=x diagonal. Extreme uphill test point OBS_0005 (+14.1801%, actual 9.1649 km/h) yields unconstrained negative prediction (-8.7656 km/h).",
    ),
    (
        "Model Evaluation & Residuals",
        "residuals_vs_predicted.png",
        "Residuals vs. Predicted Speed (Real-Only Test Set)",
        "Residuals (y - y_hat) scatter around zero (mean +0.2982 km/h, r(pred, res) = -0.0919); vertical spread reflects unmeasured power output, wind, drafting, and terrain confounders.",
    ),
    (
        "Model Evaluation & Residuals",
        "residual_plot.png",
        "Two-Panel Residual Analysis & Error Normality Distribution",
        "Residuals vs. predicted values alongside error histogram (SD=6.49 km/h, IQR=7.75 km/h, skewness=+0.282, excess kurtosis=+0.386) overlaid with fitted Normal density curve.",
    ),
]


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load the frozen cleaned dataset without modification."""
    return pd.read_csv(DATASET_PATH)


@st.cache_data(show_spinner=False)
def load_final_model() -> dict[str, Any]:
    """Load saved Normal Equation parameters and standardization statistics."""
    return json.loads(FINAL_MODEL_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_validation_summary() -> dict[str, Any]:
    """Load verified dataset audit and distribution comparison JSON."""
    return json.loads(VALIDATION_SUMMARY_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_model_comparison() -> pd.DataFrame:
    """Load frozen 4-solver comparison metrics CSV."""
    return pd.read_csv(MODEL_COMPARISON_PATH)


@st.cache_data(show_spinner=False)
def load_training_history() -> pd.DataFrame:
    """Load frozen gradient descent epoch MSE trajectories."""
    return pd.read_csv(TRAINING_HISTORY_PATH)


@st.cache_data(show_spinner=False)
def load_test_predictions() -> pd.DataFrame:
    """Load frozen real-only test predictions and residuals CSV."""
    return pd.read_csv(TEST_PREDICTIONS_PATH)


@st.cache_data(show_spinner=False)
def load_math_diagnostics() -> dict[str, Any]:
    """Load frozen mathematical diagnostics JSON."""
    return json.loads(MATH_DIAGNOSTICS_PATH.read_text(encoding="utf-8"))


def get_figure_catalog() -> list[dict[str, Any]]:
    """Return metadata and paths for all 12 verified visualization figures."""
    return [
        {
            "category": cat,
            "filename": fname,
            "title": title,
            "caption": caption,
            "path": FIGURES_DIR / fname,
        }
        for cat, fname, title, caption in FIGURE_FILES
    ]
