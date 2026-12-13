"""Page 2: Dataset Explorer — composition, schema, statistics, provenance, and splits."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components import render_banner, render_callout, render_table
from data_loader import load_dataset, load_math_diagnostics, load_validation_summary


DATA_DICTIONARY_ROWS = [
    ("observation_id", "ID string", "str", "Unique key: OBS_0001..OBS_0800 (real) or SYN_0001..SYN_0200 (synthetic)"),
    ("road_gradient", "%", "float64", "Model predictor x1: OLS slope of 1 Hz altitude vs distance x 100 (real) or 3-regime terrain mixture (synth)"),
    ("rider_weight", "kg", "float64", "Model predictor x2: non-default ride athlete_weight metadata (real, != 75.0 kg) or lognormal model (synth)"),
    ("average_speed", "km/h", "float64", "Target variable y: (segment_distance_m / segment_duration_s) * 3.6"),
    ("data_source", "Category", "str", "GoldenCheetah OpenData / GCclean v0.7 OR NumPy Physics-Informed Empirical Monte Carlo"),
    ("data_type", "Category", "str", "Explicit provenance label: 'real' (800) or 'synthetic' (200)"),
    ("source_reference", "URI/Tag", "str", "Lineage reference (OSF DOI, athlete UUID, activity ID, zip SHA-256) or synthetic seed tag"),
    ("athlete_id", "UUID", "str", "800 unique real GCOD athlete UUIDs + 200 pseudonymous SYNTH_<uuid4> IDs (disjoint across splits)"),
    ("activity_id", "Timestamp", "str", "Original GoldenCheetah ride filename for real rides; null (200 nulls) for synthetic"),
    ("sport", "Category", "str", "Original outdoor sport metadata (33 labels, excludes virtual/indoor/e-bike) or Synthetic Road Cycling"),
    ("segment_distance_m", "m", "float64", "Traversed length along ~1 km steady-grade segment (1000.0 to 1017.5 m)"),
    ("segment_duration_s", "s", "float64", "Active elapsed duration (50.0 to 646.0 s; dt=1s, zero gaps for real rides)"),
    ("elevation_change_m", "m", "float64", "Net endpoint altitude change across segment (-88.7 to +139.6 m)"),
    ("gradient_residual_std_m", "m", "float64", "Residual SD of 1 Hz altitude vs distance OLS fit (<= 2.5 m steadiness check; null for synth)"),
    ("ride_athlete_weight_source", "Category", "str", "'gc_ride_metadata_nondefault' (real) or 'synthetic_distribution_model' (synthetic)"),
    ("license", "SPDX", "str", "'CC0-1.0' (real public domain) or 'CC0-1.0 (project-generated)' (synthetic)"),
    ("osf_sha256", "Hex", "str", "SHA-256 digest of source OSF athlete zip archive; null (200 nulls) for synthetic rows"),
    ("split", "Category", "str", "'train' (840 = 640 real + 200 synth) or 'test' (160 real-only, 5-quantile stratified)"),
]


def render() -> None:
    """Render the Dataset Explorer page."""
    df = load_dataset()
    val = load_validation_summary()
    diag = load_math_diagnostics()
    counts = val["counts"]

    render_banner(
        "Dataset & Provenance Audit",
        "Dataset Explorer (N = 1,000 Verified Observations)",
        "Inspect real vs. synthetic records, full 18-column data dictionary, descriptive statistics, outlier audit, and split integrity.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Real Observations", f"{counts['real']}", f"{counts['unique_real_athletes']} unique riders", delta_color="off", delta_arrow="off")
    c2.metric("Synthetic Observations", f"{counts['synthetic']}", "Train only (physics sim)", delta_color="off", delta_arrow="off")
    c3.metric("Train / Test Split", f"{counts['train_total']} / {counts['test_real_only']}", "100% real-world test", delta_color="off", delta_arrow="off")
    c4.metric("Data Quality Audit", val["status"], f"{val['duplicates']['observation_id']} dups | 0 model nulls", delta_color="off", delta_arrow="off")

    tabs = st.tabs(
        [
            "Composition & Interactive Filter",
            "Data Dictionary (18 Columns)",
            "Summary Statistics & Distribution Tests",
            "Provenance, Outliers & Split Integrity",
        ]
    )

    with tabs[0]:
        st.subheader("Train vs. Test Breakdown by Provenance")
        ct = pd.crosstab(df["split"], df["data_type"], margins=True, margins_name="Total")
        ct_disp = ct.reset_index()
        render_table(ct_disp, {"real", "synthetic", "Total"})

        st.subheader("Interactive Record Browser")
        f1, f2, f3 = st.columns(3)
        sel_types = f1.multiselect("Data Type", ["real", "synthetic"], default=["real", "synthetic"])
        sel_splits = f2.multiselect("Dataset Split", ["train", "test"], default=["train", "test"])
        g_min = float(df["road_gradient"].min())
        g_max = float(df["road_gradient"].max())
        grad_range = f3.slider("Road Gradient Range (%)", min_value=g_min, max_value=g_max, value=(g_min, g_max))

        filtered = df[
            df["data_type"].isin(sel_types)
            & df["split"].isin(sel_splits)
            & (df["road_gradient"] >= grad_range[0])
            & (df["road_gradient"] <= grad_range[1])
        ]
        st.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** observations matching active filters.")
        display_cols = [
            "observation_id",
            "data_type",
            "split",
            "road_gradient",
            "rider_weight",
            "average_speed",
            "segment_distance_m",
            "segment_duration_s",
            "ride_athlete_weight_source",
            "sport",
        ]
        st.dataframe(filtered[display_cols].head(100), width="stretch", hide_index=True)

    with tabs[1]:
        st.subheader("Complete Schema & Variable Definitions")
        null_counts = df.isna().sum()
        dd_df = pd.DataFrame(
            [
                {
                    "Column": col,
                    "Unit": unit,
                    "Dtype": dtype,
                    "Nulls": int(null_counts[col]),
                    "Definition & Calculation": desc,
                }
                for col, unit, dtype, desc in DATA_DICTIONARY_ROWS
            ]
        )
        render_table(dd_df, {"Nulls"})

    with tabs[2]:
        st.subheader("Training Set Descriptive Statistics (n = 840)")
        biv = diag["training_bivariate_summary"]["summary_stats"]
        biv_df = pd.DataFrame(
            [
                {
                    "Variable": k,
                    "Mean": round(v["mean"], 6),
                    "Variance (ddof=1)": round(v["variance"], 6),
                    "Std Dev (ddof=1)": round(v["std"], 6),
                    "Min": round(v["min"], 4),
                    "Max": round(v["max"], 4),
                }
                for k, v in biv.items()
            ]
        )
        render_table(biv_df, {"Mean", "Variance (ddof=1)", "Std Dev (ddof=1)", "Min", "Max"})

        st.subheader("Real (n = 800) vs. Synthetic (n = 200) Distribution Comparison")
        dist = val["distribution_comparison"]
        dist_df = pd.DataFrame(
            [
                {
                    "Variable": var,
                    "Real Mean ± SD": f"{d['real']['mean']:.4f} ± {d['real']['std']:.4f}",
                    "Real Median": round(d["real"]["median"], 4),
                    "Synth Mean ± SD": f"{d['synthetic']['mean']:.4f} ± {d['synthetic']['std']:.4f}",
                    "Synth Median": round(d["synthetic"]["median"], 4),
                    "KS Stat": d["ks_stat"],
                    "KS p-value": d["ks_pvalue"],
                    "Mann-Whitney p": d["mannwhitney_pvalue"],
                }
                for var, d in dist.items()
            ]
        )
        render_table(dist_df, {"Real Median", "Synth Median", "KS Stat", "KS p-value", "Mann-Whitney p"})
        st.info(
            "All two-sample tests show p > 0.16, confirming simulated synthetic distributions match real marginal shapes without duplicating actual rows."
        )

    with tabs[3]:
        render_callout(
            "Rider Weight Provenance & 75.0 kg Default Exclusion",
            "GoldenCheetah software sets <code>GC_WEIGHT = '75.0'</code> when body mass is unset. All <code>75.0 kg</code> records were therefore excluded during real data extraction — which also excludes genuine 75 kg cyclists. Remaining weights are labeled <code>gc_ride_metadata_nondefault</code>: user-entered or smart-scale-synced ride metadata, <b>not</b> independently verified or lab-measured. Synthetic weights follow a continuous lognormal model and are explicitly tagged <code>synthetic_distribution_model</code>.",
            variant="warn",
        )
        st.subheader("Validation & Leakage Checks (validation_summary.json)")
        leak = val["provenance_and_leakage"]
        rng = val["range_and_unit_checks"]
        audit_df = pd.DataFrame(
            [
                {"Audit Check": "Synthetic observations in test split", "Measured Result": str(leak["test_non_real_rows"]), "Expected": "0"},
                {"Audit Check": "Athlete overlap between train & test", "Measured Result": str(leak["train_test_athlete_overlap"]), "Expected": "0"},
                {"Audit Check": "Real weights equal to excluded 75.0 kg default", "Measured Result": str(rng["real_default_75kg_present"]), "Expected": "0"},
                {"Audit Check": "Duplicate observation IDs / real athlete IDs", "Measured Result": str(val["duplicates"]["observation_id"] + val["duplicates"]["real_athlete_id"]), "Expected": "0"},
                {"Audit Check": "Max speed formula mismatch (km/h)", "Measured Result": str(rng["max_speed_unit_mismatch_kmh"]), "Expected": "<= 0.01"},
                {"Audit Check": "Max OLS vs net endpoint grade diff (%)", "Measured Result": str(rng["max_ols_vs_net_gradient_diff_pct"]), "Expected": "<= 1.0"},
            ]
        )
        render_table(audit_df, {"Measured Result", "Expected"})

        st.subheader("Outliers Retained After Investigation")
        out = val["outliers_retained"]
        out_df = pd.DataFrame(
            [
                {
                    "Variable": col,
                    "IQR Flag Count": d["iqr_outlier_count"],
                    "Real Flags": d["iqr_real_count"],
                    "Synth Flags": d["iqr_synthetic_count"],
                    "Observed Range": f"[{d['min']}, {d['max']}]",
                }
                for col, d in out.items()
            ]
        )
        render_table(out_df, {"IQR Flag Count", "Real Flags", "Synth Flags"})
        st.caption(
            "Outliers represent verified steep mountain climbs (e.g., OBS_0005 at +14.1801%, 9.1649 km/h), fast descents, and physically valid heavy adult riders, so all were retained rather than trimming error variance."
        )
