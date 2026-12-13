"""Page 1: Project Overview — problem statement, dataset scope, workflow, and outcomes."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components import render_banner, render_callout, render_table
from data_loader import (
    load_dataset,
    load_final_model,
    load_math_diagnostics,
    load_model_comparison,
    load_validation_summary,
)


def render() -> None:
    """Render the Project Overview presentation page."""
    fm = load_final_model()
    val = load_validation_summary()
    comp = load_model_comparison()
    diag = load_math_diagnostics()
    df = load_dataset()

    tm = fm["test_metrics"]
    oc = fm["original_unit_coefficients"]
    counts = val["counts"]
    ex_pred = oc["intercept"] + oc["road_gradient"] * 5.0 + oc["rider_weight"] * 70.0

    render_banner(
        "MCA Major Project · Case Study 33",
        "Cycling Speed vs Road Gradient — Multiple Linear Regression",
        "Interactive Academic Presentation Dashboard backed exclusively by audited dataset, model, and diagnostic artifacts.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Observations", f"{counts['total']:,}", f"{counts['real']} Real + {counts['synthetic']} Synth", delta_color="off", delta_arrow="off")
    c2.metric("Real-Only Test Set", f"{counts['test_real_only']}", f"0% Synth Leak ({counts['train_total']} train)", delta_color="off", delta_arrow="off")
    c3.metric("Final Model Test R²", f"{tm['R2']:.4f}", f"RMSE {tm['RMSE']:.2f} | MAE {tm['MAE']:.2f}", delta_color="off", delta_arrow="off")
    c4.metric("Ref (5%, 70 kg)", f"{ex_pred:.4f} km/h", f"Solver: {fm['model']}", delta_color="off", delta_arrow="off")

    st.markdown("### Final Fitted Regression Equation")
    st.latex(
        rf"\widehat{{\text{{Average Speed}}}} \;=\; {oc['intercept']:.6f} - {abs(oc['road_gradient']):.6f}\,\text{{Gradient}}\;(\%) + {oc['rider_weight']:.6f}\,\text{{Weight}}\;(\text{{kg}})"
    )

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.subheader("1. Problem Statement & Motivation")
        st.markdown(
            """
            Road cyclists face large pace changes across hills because climbing forces riders to work
            directly against gravity, while flat segments are governed mainly by aerodynamic drag and power output.
            This project quantifies how **road gradient (%)** and **rider body weight (kg)** relate to observed
            **average cycling speed (km/h)** across ~1 km steady-grade outdoor segments so cycling clubs can plan
            route pacing realistically.

            **Core Objectives:**
            - Obtain **800 genuine outdoor rider segments** without fabricating missing body weights.
            - Generate **200 physics-simulated synthetic training observations** strictly labeled and isolated from test evaluation.
            - Implement all linear regression, matrix algebra, SVD, Gradient Descent, Monte Carlo, and entropy math **from scratch using NumPy**.
            - Evaluate fairly on an unseen **160-observation real-only holdout split** and document limitations transparently.
            """
        )

    with col_right:
        st.subheader("2. Technology Stack & Verification")
        stack_df = pd.DataFrame(
            [
                {"Layer": "Numerical Computing & Linear Algebra", "Tools Used": "Python 3.13, NumPy (float64)", "Role in Project": "Feature matrix X, Normal Equation, SVD pseudoinverse, GD solvers, Monte Carlo, Entropy/IG"},
                {"Layer": "Data Engineering & Validation", "Tools Used": "Pandas, SciPy, PyArrow, Faker", "Role in Project": "GCclean Parquet ingestion, KS / Mann-Whitney checks, synthetic IDs, CSV auditing"},
                {"Layer": "Visualization & Presentation", "Tools Used": "Matplotlib, Jupyter, Streamlit", "Role in Project": "12 audited figures, executed academic notebook, and read-only viva presentation app"},
                {"Layer": "Automated QA & Testing", "Tools Used": "pytest (19 unit & e2e tests)", "Role in Project": "Guards against leakage, legacy labels, solver divergence, and numerical drift"},
            ]
        )
        render_table(stack_df)

        ro = val["baseline_ols_on_real_test"]["real_only_train"]
        render_callout(
            "Validation & Provenance Integrity",
            f"Validation status: <b>{val['status']}</b> (0 errors across {len(df):,} rows). "
            f"Training on real-only rides (n=640) yields Test R² = <b>{ro['test_r2']:.4f}</b> vs. combined (n=840) Test R² = <b>{tm['R2']:.4f}</b> — confirming synthetic records do not inflate real-world performance.",
            variant="info",
        )

    st.subheader("3. End-to-End Pipeline Workflow")
    workflow_df = pd.DataFrame(
        [
            {"Stage": "1. Real Extraction", "Script / Module": "extract_real.py", "Input -> Output": "GCOD / GCclean v0.7 (560,567 rides) -> 800 unique riders (seed 20261212)"},
            {"Stage": "2. Synthetic Physics", "Script / Module": "generate_synthetic.py", "Input -> Output": "Cycling power-balance bisection -> 200 train-only rows (seed 20261213)"},
            {"Stage": "3. Audit & Split", "Script / Module": "validate.py / build_dataset.py", "Input -> Output": "1,000 rows -> 840 Train / 160 Real-Only Test (seed 20261214)"},
            {"Stage": "4. Preprocessing", "Script / Module": "preprocessing.py", "Input -> Output": "Train-only z-score scaling (cond 553.37 -> 1.0526) + intercept"},
            {"Stage": "5. Model Training", "Script / Module": "regression.py / train.py", "Input -> Output": "Normal Eq., Batch GD, SGD, Mini-batch GD + final_model.json"},
            {"Stage": "6. Math Diagnostics", "Script / Module": "math_foundations.py / evaluation.py", "Input -> Output": "Matrix algebra, SVD, residuals, 1,000-trial MC CIs, Entropy IG"},
            {"Stage": "7. Delivery & Lab", "Script / Module": "predict.py / dashboard/", "Input -> Output": "Exact inference on new (gradient, weight) inputs & viva walkthrough"},
        ]
    )
    render_table(workflow_df)

    st.subheader("4. Honest Scientific Conclusions & Practical Guidance")
    mc = diag["monte_carlo_coefficient_uncertainty"]
    render_callout(
        "Key Limitations & Non-Causality (Must Highlight in Viva)",
        f"1. <b>Correlation ≠ Causation:</b> Associations reflect observational riding pace, not controlled constant-watt experiments.<br>"
        f"2. <b>Uncertain Rider Weight Effect:</b> Standardized 95% Monte Carlo interval is <code>[{mc['beta_ci95_lower'][2]:.4f}, {mc['beta_ci95_upper'][2]:.4f}]</code>, which contains zero.<br>"
        f"3. <b>Unconstrained Negative Predictions:</b> Steep climb <code>OBS_0005</code> (+14.1801%) predicts <code>-8.7656 km/h</code> (actual 9.1649 km/h) because unconstrained linear planes cross 0 near +11% grade.<br>"
        f"4. <b>Unexplained Variance (50.39%):</b> Power output (Watts), wind, drafting, aerodynamics, and traffic are not in the 2-feature dataset.<br>"
        f"5. <b>Cohort & Metadata Constraints:</b> Real pool is strongly male-skewed (1,728 male vs 38 female), and GoldenCheetah's <code>75.0 kg</code> unset default exclusion also omits genuine 75 kg cyclists.",
        variant="warn",
    )
    render_callout(
        "Cycling Club Route-Pacing Recommendation",
        "Group leaders can use this model strictly as an <b>approximate planning baseline</b> (~2.8 km/h average pace drop per +1% road gradient, or ~16.5 km/h on steady 5% climbs for a 70 kg rider) to estimate checkpoint arrival windows — never as a guaranteed speed or safety threshold.",
        variant="viva",
    )

    with st.expander("Preview Frozen Model Comparison Summary Table"):
        render_table(comp)
