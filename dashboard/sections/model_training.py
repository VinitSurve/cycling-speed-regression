"""Page 5: Model Training — frozen algorithms, hyperparameter choices, and convergence curves."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from components import render_banner, render_callout, render_table
from data_loader import (
    load_final_model,
    load_math_diagnostics,
    load_model_comparison,
    load_training_history,
)


def render() -> None:
    """Render the Model Training walkthrough page using only saved training outputs."""
    fm = load_final_model()
    diag = load_math_diagnostics()
    comp = load_model_comparison()
    hist = load_training_history()

    alg_raw = diag["design_matrix_algebra"]["raw_with_intercept"]
    alg_std = diag["design_matrix_algebra"]["standardized_with_intercept"]
    svd_v = diag["svd_verification"]
    gd = diag["gd_convergence_summary"]

    render_banner(
        "Optimization & Conditioning · Frozen Run Data",
        "Model Training & Gradient Descent Mechanics",
        "Read-only examination of Normal Equation closed-form solving and Batch GD, SGD, and Mini-batch GD trajectories.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Condition No. (Raw X)", f"{alg_raw['condition_number']:.2f}", "Unscaled units", delta_color="off", delta_arrow="off")
    c2.metric("Condition No. (Scaled)", f"{alg_std['condition_number']:.4f}", "99.81% drop (κ ≈ 1)", delta_color="off", delta_arrow="off")
    c3.metric("Normal Eq. Train MSE", f"{comp.loc[comp['Model']=='Normal Equation', 'Train_MSE'].iloc[0]:.6f}", "Exact global minimum", delta_color="off", delta_arrow="off")
    c4.metric("SVD vs Normal Eq Diff", f"{svd_v['max_abs_coef_diff_vs_normal_eq']:.2e}", "Machine epsilon match", delta_color="off", delta_arrow="off")

    st.subheader("1. Four Solvers Implemented & Frozen Hyperparameters")
    solvers_df = pd.DataFrame(
        [
            {
                "Algorithm": "Normal Equation (Selected)",
                "Formulation": "beta = solve(X^T X, X^T y)",
                "Epochs": "Closed-form (1 solve)",
                "Learning Rate": "N/A",
                "Batch Size": "Full (840)",
                "Initial Train MSE": "N/A",
                "Final Train MSE": f"{float(comp.loc[comp['Model'] == 'Normal Equation', 'Train_MSE'].iloc[0]):.6f}",
                "Abs MSE Diff vs NE": "0.000e+00",
            },
            {
                "Algorithm": "Batch GD",
                "Formulation": "Full-batch gradient avg/epoch",
                "Epochs": str(gd["Batch GD"]["epochs"]),
                "Learning Rate": "0.05 (fixed)",
                "Batch Size": "840 (full)",
                "Initial Train MSE": f"{gd['Batch GD']['initial_train_mse']:.4f}",
                "Final Train MSE": f"{gd['Batch GD']['final_train_mse']:.6f}",
                "Abs MSE Diff vs NE": f"{gd['Batch GD']['abs_mse_diff_vs_normal_eq']:.3e}",
            },
            {
                "Algorithm": "Stochastic GD (SGD)",
                "Formulation": "Single-sample shuffled updates",
                "Epochs": str(gd["SGD"]["epochs"]),
                "Learning Rate": "0.01 / sqrt(epoch+1)",
                "Batch Size": "1 (840 steps/ep)",
                "Initial Train MSE": f"{gd['SGD']['initial_train_mse']:.4f}",
                "Final Train MSE": f"{gd['SGD']['final_train_mse']:.6f}",
                "Abs MSE Diff vs NE": f"{gd['SGD']['abs_mse_diff_vs_normal_eq']:.6f}",
            },
            {
                "Algorithm": "Mini-batch GD",
                "Formulation": "Shuffled mini-batch slices",
                "Epochs": str(gd["Mini-batch GD"]["epochs"]),
                "Learning Rate": "0.01 (fixed)",
                "Batch Size": "32 (27 steps/ep)",
                "Initial Train MSE": f"{gd['Mini-batch GD']['initial_train_mse']:.4f}",
                "Final Train MSE": f"{gd['Mini-batch GD']['final_train_mse']:.6f}",
                "Abs MSE Diff vs NE": f"{gd['Mini-batch GD']['abs_mse_diff_vs_normal_eq']:.6f}",
            },
        ]
    )
    render_table(solvers_df, {"Initial Train MSE", "Final Train MSE", "Abs MSE Diff vs NE"})

    st.subheader("2. Interactive Convergence Curve Explorer (training_history.csv)")
    opt1, opt2, opt3 = st.columns([1.2, 1.0, 0.8])
    chosen_models = opt1.multiselect(
        "Solvers to Plot",
        ["Batch GD", "Mini-batch GD", "SGD"],
        default=["Batch GD", "Mini-batch GD", "SGD"],
    )
    max_ep = opt2.slider("Epoch Window Upper Bound", min_value=10, max_value=1000, value=120, step=10)
    log_y = opt3.checkbox("Logarithmic MSE Y-Axis", value=False)

    ne_mse = float(comp.loc[comp["Model"] == "Normal Equation", "Train_MSE"].iloc[0])
    fig, ax = plt.subplots(figsize=(9.5, 4.1), dpi=130)
    colors = {"Batch GD": "#1f77b4", "Mini-batch GD": "#ff7f0e", "SGD": "#2ca02c"}
    for m in chosen_models:
        sub = hist[(hist["Model"] == m) & (hist["Epoch"] <= max_ep)]
        if not sub.empty:
            ax.plot(sub["Epoch"], sub["Training_MSE"], label=m, linewidth=2.0, color=colors[m])
    ax.axhline(ne_mse, color="#d62728", linestyle=":", linewidth=1.6, label=f"Normal Equation ({ne_mse:.4f})")
    if log_y:
        ax.set_yscale("log")
    ax.set_title(f"Training MSE Convergence (Epochs 1–{max_ep})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training MSE ((km/h)^2)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        render_callout(
            "Why Standardization Was Essential Before Training",
            f"Road gradient spans [-8.8, +14.2]% while weight spans [45.5, 115.3] kg. "
            f"Standardizing strictly on training statistics (means={fm['standardization']['means'][0]:.4f}%, {fm['standardization']['means'][1]:.2f} kg) "
            f"drops condition number κ from <b>{alg_raw['condition_number']:.2f}</b> to <b>{alg_std['condition_number']:.4f}</b>, "
            f"making Batch GD converge smoothly without gradient oscillation.",
            variant="info",
        )
    with col_b:
        render_callout(
            "Algorithm Tradeoffs for Viva Defense",
            "<b>Normal Equation</b> finds the exact minimum directly in 31 µs (optimal for p=2 features). "
            "<b>SGD</b> jumps down fastest per epoch (840 updates inside Epoch 1 -> MSE 45.10) but runs slower per wall-clock second (0.239 s for 100 ep). "
            "<b>Mini-batch GD</b> balances vectorized batch speed (0.160 s for 1,000 ep) with gentle stochastic noise (+0.0024 above minimum MSE).",
            variant="viva",
        )

    with st.expander("Inspect Epoch Loss Snapshot Rows (training_history.csv)"):
        ep_pick = st.multiselect("Inspect Specific Epochs", [1, 2, 5, 10, 20, 50, 100, 500, 1000], default=[1, 5, 10, 50, 100, 1000])
        st.dataframe(hist[hist["Epoch"].isin(ep_pick)], width="stretch", hide_index=True)
