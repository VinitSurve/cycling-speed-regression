"""Page 7: Prediction Lab — live inference via cycling_speed_gradient.predict using saved scaling."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from cycling_speed_gradient.config import (
    MAX_RIDER_WEIGHT_KG,
    MAX_ROAD_GRADIENT_PCT,
    MIN_RIDER_WEIGHT_KG,
    MIN_ROAD_GRADIENT_PCT,
)
from cycling_speed_gradient.predict import load_model, predict_speed

from components import render_banner, render_callout
from data_loader import load_final_model, load_test_predictions


PRESETS = {
    "Reference Example (+5.0% grade, 70.0 kg)": (5.0, 70.0, None),
    "Flat Reference Ride (0.0% grade, 70.0 kg)": (0.0, 70.0, None),
    "Steep Climb Test Case OBS_0005 (+14.1801%, 76.0 kg)": (14.1801, 76.0, 9.1649),
    "Custom Input Below": None,
}


def render() -> None:
    """Render the interactive Prediction Lab page."""
    fm = load_final_model()
    saved_model = load_model()
    test_preds = load_test_predictions()

    means = np.asarray(fm["standardization"]["means"], dtype=np.float64)
    stds = np.asarray(fm["standardization"]["standard_deviations"], dtype=np.float64)
    beta_std = np.asarray(fm["standardized_coefficients"], dtype=np.float64)
    oc = fm["original_unit_coefficients"]

    render_banner(
        "Live Inference · cycling_speed_gradient.predict",
        "Prediction Lab (Trained Normal Equation Model)",
        "Compute predictions via saved training standardization statistics without altering or retraining the frozen model.",
    )

    preset_choice = st.selectbox("Choose Viva Demonstration Preset or Enter Custom Values", list(PRESETS.keys()))

    if "pred_grad" not in st.session_state:
        st.session_state["pred_grad"] = 5.0
    if "pred_weight" not in st.session_state:
        st.session_state["pred_weight"] = 70.0

    preset_vals = PRESETS[preset_choice]
    if preset_vals is not None:
        grad_default, wt_default, actual_obs = preset_vals
    else:
        grad_default = st.session_state["pred_grad"]
        wt_default = st.session_state["pred_weight"]
        actual_obs = None

    c_in1, c_in2 = st.columns(2, gap="large")
    with c_in1:
        road_gradient = st.number_input(
            f"Road Gradient (%) [{MIN_ROAD_GRADIENT_PCT:.1f} to {MAX_ROAD_GRADIENT_PCT:.1f}]",
            min_value=float(MIN_ROAD_GRADIENT_PCT),
            max_value=float(MAX_ROAD_GRADIENT_PCT),
            value=float(grad_default),
            step=0.25,
            format="%.4f",
        )
    with c_in2:
        rider_weight = st.number_input(
            f"Rider Weight (kg) [{MIN_RIDER_WEIGHT_KG:.1f} to {MAX_RIDER_WEIGHT_KG:.1f}]",
            min_value=float(MIN_RIDER_WEIGHT_KG),
            max_value=float(MAX_RIDER_WEIGHT_KG),
            value=float(wt_default),
            step=0.5,
            format="%.2f",
        )

    st.session_state["pred_grad"] = float(road_gradient)
    st.session_state["pred_weight"] = float(rider_weight)

    # Call frozen prediction interface strictly using loaded saved model
    pred_kmh = float(
        predict_speed(
            road_gradient=road_gradient,
            rider_weight=rider_weight,
            model=saved_model,
            enforce_physical_bounds=True,
        )
    )

    z_grad = (road_gradient - float(means[0])) / float(stds[0])
    z_weight = (rider_weight - float(means[1])) / float(stds[1])
    pred_orig_check = float(
        oc["intercept"] + oc["road_gradient"] * road_gradient + oc["rider_weight"] * rider_weight
    )
    est_60km_hours = (60.0 / pred_kmh) if pred_kmh > 0.0 else None

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Predicted Speed", f"{pred_kmh:.4f} km/h", f"{pred_kmh:.6f} exact", delta_color="off", delta_arrow="off")
    k2.metric("Grade Z-Score", f"{z_grad:+.4f} SD", f"Mean {means[0]:.4f}%, SD {stds[0]:.4f}%", delta_color="off", delta_arrow="off")
    k3.metric("Weight Z-Score", f"{z_weight:+.4f} SD", f"Mean {means[1]:.2f} kg, SD {stds[1]:.2f} kg", delta_color="off", delta_arrow="off")
    if est_60km_hours is not None:
        k4.metric("Approx. 60 km Time", f"{est_60km_hours:.2f} hrs", "Planning heuristic only", delta_color="off", delta_arrow="off")
    else:
        k4.metric("Physical Regime", "Negative (< 0)", "Linear boundary exceeded", delta_color="off", delta_arrow="off")

    if pred_kmh < 0.0:
        render_callout(
            "Unconstrained Linear Extrapolation Warning (Physical Impossibility)",
            f"At gradient <code>{road_gradient:+.2f}%</code> and weight <code>{rider_weight:.2f} kg</code>, the unconstrained OLS hyperplane predicts <b>{pred_kmh:.4f} km/h (&lt; 0)</b>, which is physically impossible. Consistent with strict statistical reporting, predictions are <b>not silently clipped</b>; linear extrapolation breaks down above ~11% grade.",
            variant="warn",
        )
    elif actual_obs is not None:
        st.info(f"Observed real speed for this test record: **{actual_obs:.4f} km/h**.")
    else:
        st.caption(
            "Cycling club usage note: treat output as an approximate pacing estimate (uncertainty ±6.47 km/h RMSE), not a guaranteed ride time or safety margin."
        )

    c_trace, c_plot = st.columns([1.0, 1.15], gap="large")
    with c_trace:
        st.subheader("Step-by-Step Model Calculation")
        st.markdown("**1. Feature Standardization (Training Statistics Only)**")
        st.latex(
            rf"z_{{\text{{grad}}}} = \frac{{{road_gradient:.4f} - {means[0]:.6f}}}{{{stds[0]:.6f}}} = {z_grad:+.6f}"
        )
        st.latex(
            rf"z_{{\text{{weight}}}} = \frac{{{rider_weight:.2f} - {means[1]:.6f}}}{{{stds[1]:.6f}}} = {z_weight:+.6f}"
        )
        st.markdown("**2. Linear Dot Product & Verification**")
        st.latex(
            rf"\begin{{aligned}} \hat{{y}} &= {beta_std[0]:.6f} + ({beta_std[1]:.6f})({z_grad:+.6f}) \\ &\quad + ({beta_std[2]:.6f})({z_weight:+.6f}) = {pred_kmh:.6f}\;\text{{km/h}} \end{{aligned}}"
        )
        st.code(
            f"# Equivalent physical-unit formula:\n"
            f"Speed = {oc['intercept']:.6f} + ({oc['road_gradient']:.6f}) * ({road_gradient:.4f})\n"
            f"        + ({oc['rider_weight']:.6f}) * ({rider_weight:.2f})\n"
            f"      = {pred_orig_check:.6f} km/h  (|diff| = {abs(pred_kmh - pred_orig_check):.2e})",
            language="text",
        )

    with c_plot:
        st.subheader(f"Predicted Speed Profile vs. Road Gradient (at {rider_weight:.1f} kg)")
        g_grid = np.linspace(-10.0, 15.0, 160)
        s_grid = oc["intercept"] + oc["road_gradient"] * g_grid + oc["rider_weight"] * rider_weight
        zero_cross = -(oc["intercept"] + oc["rider_weight"] * rider_weight) / oc["road_gradient"]

        fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=130)
        ax.plot(g_grid, s_grid, color="#1d5b8f", linewidth=2.2, label=f"OLS Line (Weight = {rider_weight:.1f} kg)")
        ax.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.2, label=f"Zero speed crossing ({zero_cross:.2f}%)")
        ax.scatter([road_gradient], [pred_kmh], color="#d62728", s=110, zorder=5, edgecolors="black", label=f"Active ({road_gradient:.2f}%, {pred_kmh:.2f} km/h)")
        ax.set_xlabel("Road Gradient (%)")
        ax.set_ylabel("Predicted Average Speed (km/h)")
        ax.set_title("Linear Sensitivity & Extrapolation Boundary")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.2, frameon=False)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with st.expander("Check Saved Extreme Real Test Case Summary (test_predictions.csv)"):
        st.dataframe(test_preds[test_preds["observation_id"] == "OBS_0005"], width="stretch", hide_index=True)
