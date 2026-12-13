"""Page 8: Viva Preparation — searchable, interactive examiner Q&A trainer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components import render_banner, render_callout, render_table
from data_loader import load_final_model, load_math_diagnostics, load_validation_summary


def render() -> None:
    """Render interactive external viva Q&A preparation page."""
    fm = load_final_model()
    diag = load_math_diagnostics()
    val = load_validation_summary()

    oc = fm["original_unit_coefficients"]
    tm = fm["test_metrics"]
    alg_raw = diag["design_matrix_algebra"]["raw_with_intercept"]
    alg_std = diag["design_matrix_algebra"]["standardized_with_intercept"]
    svd_v = diag["svd_verification"]
    biv = diag["training_bivariate_summary"]
    mc = diag["monte_carlo_coefficient_uncertainty"]
    res = diag["residual_analysis_test"]
    gd = diag["gd_convergence_summary"]
    ig = biv["information_gain_on_target"]
    ro = val["baseline_ols_on_real_test"]["real_only_train"]

    render_banner(
        "External Viva Defense · Comprehensive Q&A Bank",
        "Viva Preparation & Examiner Defense Trainer",
        "Practice concise spoken explanations and verify exact project metrics for theory, code, dataset provenance, and limitations.",
    )

    cheat = pd.DataFrame(
        [
            {"Item": "Dataset Composition", "Exact Audited Value": "1,000 total (800 real GCOD/GCclean CC0-1.0 + 200 NumPy physics simulations)"},
            {"Item": "Train / Test Split", "Exact Audited Value": "840 Train (640 real + 200 synth) / 160 Strictly Real-Only Holdout Test"},
            {"Item": "Final Selected Equation", "Exact Audited Value": f"Speed = {oc['intercept']:.6f} - {abs(oc['road_gradient']):.6f} * Gradient + {oc['rider_weight']:.6f} * Weight"},
            {"Item": "Real Test Accuracy", "Exact Audited Value": f"MSE={tm['MSE']:.4f}, RMSE={tm['RMSE']:.4f} km/h, MAE={tm['MAE']:.4f} km/h, R²={tm['R2']:.4f}, Adj R²={tm['Adjusted_R2']:.4f}"},
            {"Item": "Reference Prediction (5%, 70 kg)", "Exact Audited Value": "16.5367 km/h (16.536686 km/h exact)"},
            {"Item": "Weight Uncertainty (95% MC CI)", "Exact Audited Value": f"[{mc['beta_ci95_lower'][2]:.4f}, {mc['beta_ci95_upper'][2]:.4f}] standardized — spans zero (not established)"},
            {"Item": "Extreme Negative Case", "Exact Audited Value": "OBS_0005 (+14.1801%, 76 kg): actual 9.1649 km/h, unconstrained pred -8.7656 km/h"},
        ]
    )
    st.subheader("Rapid Viva Cheat Sheet")
    render_table(cheat)

    qa_bank = [
        ("Regression & OLS", "Why did you choose Multiple Linear Regression and select the Normal Equation?", f"Multiple Linear Regression gives a transparent parametric baseline linking cycling speed to gradient and rider weight. Since p=2 predictors gives a 3x3 system with condition number {alg_std['condition_number']:.4f}, Normal Equation solves (XᵀX)β=Xᵀy analytically in ~31 µs with zero hyperparameter sensitivity, outperforming iterative approximations."),
        ("Linear Algebra", "What do rank=3, positive determinant, and κ=1.0526 tell an examiner about X?", f"Rank 3 out of 3 proves no feature is collinear. Positive det(XᵀX) = {alg_std['gram_determinant']:,.1f} guarantees unique invertibility. Standardizing slashes condition number κ from {alg_raw['condition_number']:.2f} to {alg_std['condition_number']:.4f}, eliminating zig-zagging during Gradient Descent."),
        ("SVD & Pseudoinverse", "How does SVD verify the Normal Equation without explicitly inverting XᵀX?", f"Thin SVD factors X = UΣVᵀ with singular values [29.7160, 28.9828, 28.2304] and builds Moore-Penrose X⁺ = VΣ⁺Uᵀ. Reconstructing X succeeds within {svd_v['max_reconstruction_error']:.2e}, and X⁺y matches Normal Equation coefficients within {svd_v['max_abs_coef_diff_vs_normal_eq']:.2e}."),
        ("Descriptive & Matrix Math", "What correlations exist between features and cycling speed?", f"On n=840 training observations, r(gradient, speed) = {biv['correlation_matrix'][0][2]:.4f} (strong negative), r(weight, speed) = {biv['correlation_matrix'][1][2]:+.4f} (weak), and predictor collinearity r(gradient, weight) = {biv['correlation_matrix'][0][1]:.4f}."),
        ("Optimization & GD", "Compare Batch GD, SGD, and Mini-batch GD in convergence speed vs accuracy.", f"Batch GD (lr=0.05, 1,000 ep) matches Normal Eq Train MSE within {gd['Batch GD']['abs_mse_diff_vs_normal_eq']:.2e}. Mini-batch GD (b=32, lr=0.01, 1,000 ep) ends within {gd['Mini-batch GD']['abs_mse_diff_vs_normal_eq']:.6f}. Decayed SGD (100 ep, 0.01/sqrt(t+1)) drops fastest per epoch and finishes within {gd['SGD']['abs_mse_diff_vs_normal_eq']:.6f}."),
        ("Evaluation & Metrics", "Why did Mini-batch GD have slightly higher Test R² (0.496108) than Normal Equation (0.496097)?", "Training MSE proves Normal Equation achieves the true minimum (44.290893 vs 44.293317). A +0.000011 R² flip across 160 holdout samples is pure finite-sample noise rather than optimization superiority."),
        ("Residuals & Normality", "What do test residuals say about model fit?", f"Mean test residual is +{res['mean']:.4f} km/h, SD is {res['std']:.4f} km/h, skewness +{res['skewness']:.4f}, excess kurtosis +{res['excess_kurtosis']:.4f}, and r(predicted, residual) = {res['corr_predicted_vs_residual']:.4f}. Central residuals stay balanced while steep climbs (+14.18%) cause large positive error due to linear downward extrapolation."),
        ("Monte Carlo Simulation", "What does the 1,000-trial Monte Carlo simulation show, and what is it NOT estimating?", f"Residual bootstrap resampling (seed=42) estimates sampling uncertainty of OLS coefficients β̂, NOT single-ride exceedance probabilities. Standardized rider_weight 95% CI [{mc['beta_ci95_lower'][2]:.4f}, {mc['beta_ci95_upper'][2]:.4f}] crosses zero, so weight's positive effect is not statistically established."),
        ("Entropy & Info Gain", "Why compute Shannon Entropy and Information Gain for continuous regression?", f"Quantile binning into 5 bins tests predictive association without linearity assumptions. Baseline speed entropy H(Y) = {ig['road_gradient']['target_entropy_bits']:.4f} bits; gradient yields {ig['road_gradient']['normalized_information_gain']*100:.2f}% normalized IG vs {ig['rider_weight']['normalized_information_gain']*100:.2f}% for weight."),
        ("Dataset Provenance", "How did you obtain 800 real rider weights without fabrication, and what is the 75.0 kg rule?", "All 800 real segments come from CC0-1.0 GoldenCheetah GCOD/GCclean (one ~1 km segment per unique athlete) matched against ride metadata. GoldenCheetah sets 75.0 kg as an unset default, so all 75.0 kg entries were excluded (also excluding genuine 75 kg cyclists). Remaining weights are non-default metadata (`gc_ride_metadata_nondefault`), not lab-measured."),
        ("Dataset Integrity", "Did the 200 synthetic observations inflate your real-world test score?", f"No. All 200 synthetic physics rides stay isolated inside training. On the identical 160 real holdout set, training on real-only rides (n=640) reaches Test R² = {ro['test_r2']:.4f} vs combined (n=840) R² = {tm['R2']:.4f}."),
        ("Limitations & Club Advice", "Explain all key limitations and how a cycling club should safely use predictions.", "Limitations: unconstrained negative speeds on extreme climbs (OBS_0005 -> -8.77 km/h), statistically inconclusive weight effect, missing confounders (Watts, wind, drafting, aero, traffic), 97.8% male cohort skew, excluded 75 kg riders, and correlation != causation. Clubs should treat predictions strictly as an approximate timing baseline (~16.5 km/h on 5% climb at 70 kg), not a guarantee or safety guide."),
    ]

    c1, c2, c3 = st.columns([1.2, 1.2, 0.8])
    cats = ["All Categories"] + list(dict.fromkeys(x[0] for x in qa_bank))
    sel_cat = c1.selectbox("Filter Viva Topic", cats)
    kw = c2.text_input("Search Question / Answer Keyword", "")
    quiz_mode = c3.checkbox("Quiz Mode (Collapse Answers)", value=True)

    shown = qa_bank if sel_cat == "All Categories" else [x for x in qa_bank if x[0] == sel_cat]
    if kw.strip():
        q = kw.strip().lower()
        shown = [x for x in shown if q in x[0].lower() or q in x[1].lower() or q in x[2].lower()]

    st.caption(f"Showing **{len(shown)}** viva questions.")
    for idx, (cat, question, answer) in enumerate(shown, start=1):
        with st.expander(f"Q{idx} [{cat}]: {question}", expanded=not quiz_mode):
            st.markdown(answer)

    render_callout(
        "Closing Viva Reminder",
        "Always emphasize honesty over exaggerated accuracy: <b>R² = 0.4961</b> with negative slope <b>−2.7737 km/h per %</b> gradient, uncertain weight effect, strictly real-only holdout testing, and from-scratch NumPy implementation verified to machine precision.",
        variant="info",
    )
