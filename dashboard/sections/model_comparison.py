"""Page 6: Model Comparison — saved metrics, coefficients, real-only baseline, and test residuals."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from components import render_banner, render_callout, render_table
from data_loader import (
    load_final_model,
    load_math_diagnostics,
    load_model_comparison,
    load_test_predictions,
    load_validation_summary,
)


def render() -> None:
    """Render consolidated evaluation comparison strictly from frozen JSON/CSV outputs."""
    fm = load_final_model()
    comp = load_model_comparison()
    diag = load_math_diagnostics()
    val = load_validation_summary()
    test_preds = load_test_predictions()

    tm = fm["test_metrics"]
    oc = fm["original_unit_coefficients"]
    sc = fm["standardized_coefficients"]
    ro = val["baseline_ols_on_real_test"]["real_only_train"]
    cb = val["baseline_ols_on_real_test"]["combined_train"]
    res = diag["residual_analysis_test"]
    mc = diag["monte_carlo_coefficient_uncertainty"]

    render_banner(
        "Evaluation & Selection Audit · n = 160 Real-Only Test",
        "Model Comparison & Final Selection Justification",
        "Verified comparison across Normal Equation, Batch GD, SGD, and Mini-batch GD on the strictly unseen real holdout split.",
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Final Model", "Normal Eq.", "Closed-Form (3x3)", delta_color="off", delta_arrow="off")
    m2.metric("Test MSE", f"{tm['MSE']:.4f}", "(km/h)^2", delta_color="off", delta_arrow="off")
    m3.metric("Test RMSE", f"{tm['RMSE']:.4f}", "km/h", delta_color="off", delta_arrow="off")
    m4.metric("Test MAE", f"{tm['MAE']:.4f}", "km/h", delta_color="off", delta_arrow="off")
    m5.metric("Test R² / Adj R²", f"{tm['R2']:.4f}", f"Adj: {tm['Adjusted_R2']:.4f}", delta_color="off", delta_arrow="off")

    st.subheader("1. Consolidated Performance Table (reports/results/model_comparison.csv)")
    comp_disp = comp.copy()
    comp_disp["Epochs"] = comp_disp["Model"].map(
        {"Normal Equation": "Closed-form", "Batch GD": "1,000", "SGD": "100", "Mini-batch GD": "1,000"}
    )
    comp_disp["Runtime (ms)"] = (comp_disp["Runtime_seconds"] * 1000.0).map(lambda x: f"{x:.3f}")
    for c_num in ("Train_MSE", "Test_MSE", "Test_RMSE", "Test_MAE", "Test_R2", "Adjusted_R2"):
        comp_disp[c_num] = comp_disp[c_num].map(lambda x: f"{x:.6f}")
    cols_order = [
        "Model",
        "Epochs",
        "Train_MSE",
        "Test_MSE",
        "Test_RMSE",
        "Test_MAE",
        "Test_R2",
        "Adjusted_R2",
        "Runtime (ms)",
    ]
    render_table(comp_disp[cols_order], {"Train_MSE", "Test_MSE", "Test_RMSE", "Test_MAE", "Test_R2", "Adjusted_R2", "Runtime (ms)"})

    comp_plot = comp.copy()
    comp_plot["Runtime (ms)"] = comp_plot["Runtime_seconds"] * 1000.0
    st.subheader("2. Interactive Metric Visualizer")
    metric_choice = st.selectbox(
        "Select Comparison Metric",
        ["Test_MSE", "Test_RMSE", "Test_MAE", "Test_R2", "Adjusted_R2", "Runtime (ms)"],
    )
    fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=130)
    vals = comp_plot[metric_choice].to_numpy()
    palette = ["#15803d" if m == fm["model"] else "#1d5b8f" for m in comp_plot["Model"]]
    bars = ax.bar(comp_plot["Model"], vals, color=palette, width=0.52)
    ax.set_title(f"Algorithm Comparison — {metric_choice} (Green = Selected Final Model)")
    ax.set_ylabel(metric_choice)
    ax.set_ylim(0, float(vals.max()) * 1.18)
    ax.grid(axis="y", alpha=0.25)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            float(v) + float(vals.max()) * 0.025,
            f"{v:.4f}" if metric_choice != "Runtime (ms)" else f"{v:.3f} ms",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.subheader("3. Final Model Coefficients & Uncertainty (final_model.json & mathematical_diagnostics.json)")
    coef_df = pd.DataFrame(
        [
            {
                "Parameter": "Intercept (β₀)",
                "Standardized β": round(sc[0], 6),
                "Original-Unit Coef": round(oc["intercept"], 6),
                "Unit": "km/h",
                "MC 95% CI (Std Units)": f"[{mc['beta_ci95_lower'][0]:.4f}, {mc['beta_ci95_upper'][0]:.4f}]",
                "Statistical Interpretation": "Baseline speed at 0% grade & 0 kg (evaluated at 70 kg, 0% -> 30.4053 km/h)",
            },
            {
                "Parameter": "road_gradient (β₁)",
                "Standardized β": round(sc[1], 6),
                "Original-Unit Coef": round(oc["road_gradient"], 6),
                "Unit": "km/h per %",
                "MC 95% CI (Std Units)": f"[{mc['beta_ci95_lower'][1]:.4f}, {mc['beta_ci95_upper'][1]:.4f}]",
                "Statistical Interpretation": "Strong negative effect strictly below zero (~2.77 km/h speed loss per +1% grade)",
            },
            {
                "Parameter": "rider_weight (β₂)",
                "Standardized β": round(sc[2], 6),
                "Original-Unit Coef": round(oc["rider_weight"], 6),
                "Unit": "km/h per kg",
                "MC 95% CI (Std Units)": f"[{mc['beta_ci95_lower'][2]:.4f}, {mc['beta_ci95_upper'][2]:.4f}]",
                "Statistical Interpretation": "95% interval CONTAINS ZERO — positive slope is NOT statistically established",
            },
        ]
    )
    render_table(coef_df, {"Standardized β", "Original-Unit Coef"})
    st.caption(
        "Note: Per project freeze rules, only the selected final model (`Normal Equation`) coefficients are serialized inside `models/final_model.json`. "
        "SVD pseudoinverse coefficients match Normal Equation within 4.441e-15, and Batch GD Train MSE agrees within 7.105e-15."
    )

    c_l, c_r = st.columns(2, gap="large")
    with c_l:
        st.subheader("4. Real-Only vs. Combined Training Check")
        base_df = pd.DataFrame(
            [
                {"Train Set": f"Real-Only ({ro['n_train']} real)", "Test R²": ro["test_r2"], "Test RMSE (km/h)": ro["test_rmse_kmh"], "Test MAE (km/h)": ro["test_mae_kmh"]},
                {"Train Set": f"Combined ({cb['n_train']}: 640 real + 200 synth)", "Test R²": cb["test_r2"], "Test RMSE (km/h)": cb["test_rmse_kmh"], "Test MAE (km/h)": cb["test_mae_kmh"]},
            ]
        )
        render_table(base_df, {"Test R²", "Test RMSE (km/h)", "Test MAE (km/h)"})
        render_callout(
            "Why Normal Equation Wins Selection",
            "Mini-batch GD scores 0.000011 higher Test R² (0.496108 vs 0.496097) purely from finite-sample jitter on 160 test rows, while having slightly worse Train MSE (44.293317 vs 44.290893). Normal Equation reaches the exact closed-form minimum in <b>0.031 ms</b> with zero tuning.",
            variant="viva",
        )

    with c_r:
        st.subheader("5. Real-Only Test Residual Diagnostics (n = 160)")
        res_table = pd.DataFrame(
            [
                {"Statistic": "Mean / Median Residual", "Value": f"{res['mean']:+.4f} / {res['median']:+.4f} km/h"},
                {"Statistic": "Residual SD / IQR", "Value": f"{res['std']:.4f} / {res['iqr']:.4f} km/h"},
                {"Statistic": "Min / Max Residual", "Value": f"{res['min']:+.4f} / {res['max']:+.4f} km/h"},
                {"Statistic": "Skewness / Excess Kurtosis", "Value": f"{res['skewness']:+.4f} / {res['excess_kurtosis']:+.4f}"},
                {"Statistic": "Corr(Predicted, Residual)", "Value": f"{res['corr_predicted_vs_residual']:.4f}"},
            ]
        )
        render_table(res_table)

    with st.expander("Inspect Real-Only Test Predictions & Extreme Negative Extrapolation (test_predictions.csv)"):
        st.markdown("Sorted by predicted speed ascending — notice `OBS_0005` (+14.1801% gradient) yields `-8.7656 km/h`:")
        st.dataframe(test_preds.sort_values("predicted_speed"), width="stretch", hide_index=True)
