"""Comprehensive data validation, outlier investigation, and distribution diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cycling_speed_gradient.config import (
    EXCLUDED_DEFAULT_WEIGHT_KG,
    MAX_AVERAGE_SPEED_KMH,
    MAX_RIDER_WEIGHT_KG,
    MAX_ROAD_GRADIENT_PCT,
    MAX_SEGMENT_DIST_M,
    MAX_SEGMENT_DURATION_S,
    MIN_AVERAGE_SPEED_KMH,
    MIN_RIDER_WEIGHT_KG,
    MIN_ROAD_GRADIENT_PCT,
    MIN_SEGMENT_DIST_M,
    MIN_SEGMENT_DURATION_S,
    PROCESSED_DATASET_CSV,
    REAL_RAW_CSV,
    REAL_WEIGHT_PROVENANCE_LABEL,
    REPORTS_FIGURES_DIR,
    SOURCE_LICENSE,
    SYNTHETIC_RAW_CSV,
    SYNTHETIC_WEIGHT_PROVENANCE_LABEL,
    TARGET_REAL_COUNT,
    TARGET_SYNTHETIC_COUNT,
    TARGET_TOTAL_COUNT,
    VALIDATION_SUMMARY_JSON,
)


def _iqr_outliers(series: pd.Series) -> pd.Series:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return (series < lower) | (series > upper)


def run_validation(
    real_path: Path = REAL_RAW_CSV,
    synth_path: Path = SYNTHETIC_RAW_CSV,
    processed_path: Path = PROCESSED_DATASET_CSV,
    summary_json_path: Path = VALIDATION_SUMMARY_JSON,
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> dict[str, Any]:
    """Run full validation suite on raw and processed cycling datasets."""
    real_df = pd.read_csv(real_path, keep_default_na=True, na_values=["NA", ""])
    synth_df = pd.read_csv(synth_path, keep_default_na=True, na_values=["NA", ""])
    df = pd.read_csv(processed_path, keep_default_na=True, na_values=["NA", ""])

    errors: list[str] = []

    # 1. Exact row counts & data_type labels
    if len(real_df) != TARGET_REAL_COUNT:
        errors.append(f"real_world_data row count {len(real_df)} != {TARGET_REAL_COUNT}")
    if len(synth_df) != TARGET_SYNTHETIC_COUNT:
        errors.append(
            f"synthetic_data row count {len(synth_df)} != {TARGET_SYNTHETIC_COUNT}"
        )
    if len(df) != TARGET_TOTAL_COUNT:
        errors.append(f"processed dataset row count {len(df)} != {TARGET_TOTAL_COUNT}")
    if int((df["data_type"] == "real").sum()) != TARGET_REAL_COUNT:
        errors.append("Processed dataset real count mismatch")
    if int((df["data_type"] == "synthetic").sum()) != TARGET_SYNTHETIC_COUNT:
        errors.append("Processed dataset synthetic count mismatch")

    # 2. Missing values checks
    required_all_cols = [
        "observation_id",
        "road_gradient",
        "rider_weight",
        "average_speed",
        "data_source",
        "data_type",
        "source_reference",
        "athlete_id",
        "sport",
        "segment_distance_m",
        "segment_duration_s",
        "elevation_change_m",
        "ride_athlete_weight_source",
        "license",
        "split",
    ]
    null_counts_all = {col: int(df[col].isna().sum()) for col in required_all_cols}
    for col, n_null in null_counts_all.items():
        if n_null > 0:
            errors.append(f"Unexpected {n_null} nulls in required column {col}")

    real_only_cols = ["activity_id", "gradient_residual_std_m", "osf_sha256"]
    real_mask = df["data_type"] == "real"
    null_counts_real_only = {
        col: int(df.loc[real_mask, col].isna().sum()) for col in real_only_cols
    }
    for col, n_null in null_counts_real_only.items():
        if n_null > 0:
            errors.append(f"Unexpected {n_null} nulls in real-row column {col}")

    # 3. Duplicate and independence checks
    dup_obs_ids = int(df["observation_id"].duplicated().sum())
    dup_real_athletes = int(df.loc[real_mask, "athlete_id"].duplicated().sum())
    dup_real_pairs = int(
        df.loc[real_mask, ["athlete_id", "activity_id"]].duplicated().sum()
    )
    dup_feature_triplets = int(
        df[["road_gradient", "rider_weight", "average_speed"]].duplicated().sum()
    )
    if dup_obs_ids > 0 or dup_real_athletes > 0 or dup_real_pairs > 0:
        errors.append(
            f"Duplicates found: obs_id={dup_obs_ids}, real_athletes={dup_real_athletes}, "
            f"real_pairs={dup_real_pairs}"
        )

    # 4. Data-type & finite checks
    numeric_cols = [
        "road_gradient",
        "rider_weight",
        "average_speed",
        "segment_distance_m",
        "segment_duration_s",
        "elevation_change_m",
    ]
    non_finite = {}
    for col in numeric_cols:
        vals = pd.to_numeric(df[col], errors="coerce")
        bad = int((~np.isfinite(vals)).sum())
        non_finite[col] = bad
        if bad > 0:
            errors.append(f"Non-finite values in {col}: {bad}")

    # 5. Range, physical plausibility, and unit consistency checks
    range_violations = {
        "road_gradient_out_of_bounds": int(
            (
                (df["road_gradient"] < MIN_ROAD_GRADIENT_PCT)
                | (df["road_gradient"] > MAX_ROAD_GRADIENT_PCT)
            ).sum()
        ),
        "rider_weight_out_of_bounds": int(
            (
                (df["rider_weight"] < MIN_RIDER_WEIGHT_KG)
                | (df["rider_weight"] > MAX_RIDER_WEIGHT_KG)
            ).sum()
        ),
        "real_default_75kg_present": int(
            (df.loc[real_mask, "rider_weight"] == EXCLUDED_DEFAULT_WEIGHT_KG).sum()
        ),
        "average_speed_out_of_bounds": int(
            (
                (df["average_speed"] < MIN_AVERAGE_SPEED_KMH)
                | (df["average_speed"] > MAX_AVERAGE_SPEED_KMH)
            ).sum()
        ),
        "segment_distance_out_of_bounds": int(
            (
                (df["segment_distance_m"] < MIN_SEGMENT_DIST_M)
                | (df["segment_distance_m"] > MAX_SEGMENT_DIST_M)
            ).sum()
        ),
        "segment_duration_out_of_bounds": int(
            (
                (df["segment_duration_s"] < MIN_SEGMENT_DURATION_S)
                | (df["segment_duration_s"] > MAX_SEGMENT_DURATION_S)
            ).sum()
        ),
    }
    for k, v in range_violations.items():
        if v > 0:
            errors.append(f"Range violation {k}: {v}")

    # Unit consistency check: speed = (dist_m / dur_s) * 3.6
    calc_speed = (df["segment_distance_m"] / df["segment_duration_s"]) * 3.6
    max_speed_mismatch = float((calc_speed - df["average_speed"]).abs().max())
    if max_speed_mismatch > 0.05:
        errors.append(f"Unit consistency mismatch in average_speed: max={max_speed_mismatch}")

    # Real OLS vs net elevation consistency check
    real_net_grad = (
        df.loc[real_mask, "elevation_change_m"] / df.loc[real_mask, "segment_distance_m"]
    ) * 100.0
    max_grad_diff = float((real_net_grad - df.loc[real_mask, "road_gradient"]).abs().max())

    # 6. Provenance & split leakage checks
    test_mask = df["split"] == "test"
    synth_mask = df["data_type"] == "synthetic"
    test_non_real = int((df.loc[test_mask, "data_type"] != "real").sum())
    train_aids = set(df.loc[~test_mask, "athlete_id"])
    test_aids = set(df.loc[test_mask, "athlete_id"])
    athlete_leakage = len(train_aids & test_aids)
    bad_real_prov = int(
        (~df.loc[real_mask, "source_reference"].str.startswith("osf:10.17605/OSF.IO/6HFPZ|")).sum()
    )
    bad_real_license = int((df.loc[real_mask, "license"] != SOURCE_LICENSE).sum())
    bad_real_sha = int(
        (~df.loc[real_mask, "osf_sha256"].astype(str).str.match(r"^[0-9a-f]{64}$")).sum()
    )
    bad_synth_prov = int(
        (~df.loc[synth_mask, "source_reference"].str.startswith("synthetic_seed:")).sum()
    )
    bad_real_weight_source = int(
        (df.loc[real_mask, "ride_athlete_weight_source"] != REAL_WEIGHT_PROVENANCE_LABEL).sum()
    )
    bad_synth_weight_source = int(
        (
            df.loc[synth_mask, "ride_athlete_weight_source"]
            != SYNTHETIC_WEIGHT_PROVENANCE_LABEL
        ).sum()
    )
    if (
        test_non_real
        or athlete_leakage
        or bad_real_prov
        or bad_real_license
        or bad_real_sha
        or bad_synth_prov
        or bad_real_weight_source
        or bad_synth_weight_source
    ):
        errors.append(
            f"Provenance/split error: test_non_real={test_non_real}, "
            f"leakage={athlete_leakage}, bad_prov={bad_real_prov}/{bad_synth_prov}, "
            f"bad_lic={bad_real_license}, bad_sha={bad_real_sha}, "
            f"bad_weight_source={bad_real_weight_source}/{bad_synth_weight_source}"
        )

    # 7. Outlier investigation (retained, documented, never silently dropped)
    outlier_summary: dict[str, Any] = {}
    for col in ["road_gradient", "rider_weight", "average_speed"]:
        iqr_flags = _iqr_outliers(df[col])
        z_scores = (df[col] - df[col].mean()) / df[col].std(ddof=1)
        z_flags = z_scores.abs() > 3.0
        sample_outliers = df.loc[
            iqr_flags,
            [
                "observation_id",
                "data_type",
                "road_gradient",
                "rider_weight",
                "average_speed",
                "sport",
            ],
        ].head(8)
        outlier_summary[col] = {
            "iqr_outlier_count": int(iqr_flags.sum()),
            "iqr_real_count": int((iqr_flags & real_mask).sum()),
            "iqr_synthetic_count": int((iqr_flags & synth_mask).sum()),
            "z_gt_3_count": int(z_flags.sum()),
            "min": round(float(df[col].min()), 4),
            "max": round(float(df[col].max()), 4),
            "sample_records": sample_outliers.to_dict(orient="records"),
        }

    # 8. Real-vs-synthetic distribution comparison
    dist_comparison: dict[str, Any] = {}
    for col in ["road_gradient", "rider_weight", "average_speed"]:
        r_vals = df.loc[real_mask, col].to_numpy()
        s_vals = df.loc[synth_mask, col].to_numpy()
        ks_stat, ks_p = stats.ks_2samp(r_vals, s_vals)
        mw_stat, mw_p = stats.mannwhitneyu(r_vals, s_vals, alternative="two-sided")
        dist_comparison[col] = {
            "real": {
                "mean": round(float(np.mean(r_vals)), 4),
                "std": round(float(np.std(r_vals, ddof=1)), 4),
                "median": round(float(np.median(r_vals)), 4),
                "q05": round(float(np.quantile(r_vals, 0.05)), 4),
                "q25": round(float(np.quantile(r_vals, 0.25)), 4),
                "q75": round(float(np.quantile(r_vals, 0.75)), 4),
                "q95": round(float(np.quantile(r_vals, 0.95)), 4),
            },
            "synthetic": {
                "mean": round(float(np.mean(s_vals)), 4),
                "std": round(float(np.std(s_vals, ddof=1)), 4),
                "median": round(float(np.median(s_vals)), 4),
                "q05": round(float(np.quantile(s_vals, 0.05)), 4),
                "q25": round(float(np.quantile(s_vals, 0.25)), 4),
                "q75": round(float(np.quantile(s_vals, 0.75)), 4),
                "q95": round(float(np.quantile(s_vals, 0.95)), 4),
            },
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 4),
            "mannwhitney_pvalue": round(float(mw_p), 4),
        }

    real_corr = (
        df.loc[real_mask, ["road_gradient", "rider_weight", "average_speed"]]
        .corr()
        .round(4)
        .to_dict()
    )
    synth_corr = (
        df.loc[synth_mask, ["road_gradient", "rider_weight", "average_speed"]]
        .corr()
        .round(4)
        .to_dict()
    )

    # 9. Baseline Multiple Linear Regression check on real-only test split
    features = ["road_gradient", "rider_weight"]
    train_real = df[(df["split"] == "train") & real_mask]
    train_all = df[df["split"] == "train"]
    test_real = df[test_mask]

    ols_results: dict[str, Any] = {}
    for label, train_sub in [("real_only_train", train_real), ("combined_train", train_all)]:
        model = LinearRegression()
        model.fit(train_sub[features], train_sub["average_speed"])
        preds = model.predict(test_real[features])
        ols_results[label] = {
            "n_train": int(len(train_sub)),
            "n_test_real": int(len(test_real)),
            "intercept": round(float(model.intercept_), 4),
            "coef_road_gradient": round(float(model.coef_[0]), 4),
            "coef_rider_weight": round(float(model.coef_[1]), 4),
            "test_r2": round(float(r2_score(test_real["average_speed"], preds)), 4),
            "test_rmse_kmh": round(
                float(root_mean_squared_error(test_real["average_speed"], preds)), 4
            ),
            "test_mae_kmh": round(
                float(mean_absolute_error(test_real["average_speed"], preds)), 4
            ),
        }

    # 10. Diagnostic plots
    figures_dir.mkdir(parents=True, exist_ok=True)
    _save_diagnostic_figures(df, figures_dir)

    summary = {
        "status": "PASSED" if not errors else "FAILED",
        "errors": errors,
        "counts": {
            "total": int(len(df)),
            "real": int(real_mask.sum()),
            "synthetic": int(synth_mask.sum()),
            "train_total": int((~test_mask).sum()),
            "train_real": int(len(train_real)),
            "train_synthetic": int((~test_mask & synth_mask).sum()),
            "test_real_only": int(len(test_real)),
            "unique_real_athletes": int(df.loc[real_mask, "athlete_id"].nunique()),
        },
        "missing_values": {
            "required_all": null_counts_all,
            "real_only_metadata": null_counts_real_only,
        },
        "duplicates": {
            "observation_id": dup_obs_ids,
            "real_athlete_id": dup_real_athletes,
            "real_athlete_activity": dup_real_pairs,
            "exact_feature_triplets": dup_feature_triplets,
        },
        "range_and_unit_checks": {
            **range_violations,
            "max_speed_unit_mismatch_kmh": round(max_speed_mismatch, 6),
            "max_ols_vs_net_gradient_diff_pct": round(max_grad_diff, 4),
        },
        "provenance_and_leakage": {
            "test_non_real_rows": test_non_real,
            "train_test_athlete_overlap": athlete_leakage,
            "invalid_real_source_ref": bad_real_prov,
            "invalid_real_license": bad_real_license,
            "invalid_real_sha256": bad_real_sha,
            "invalid_synth_source_ref": bad_synth_prov,
            "invalid_real_weight_source": bad_real_weight_source,
            "invalid_synth_weight_source": bad_synth_weight_source,
        },
        "outliers_retained": outlier_summary,
        "distribution_comparison": dist_comparison,
        "correlations": {"real": real_corr, "synthetic": synth_corr},
        "baseline_ols_on_real_test": ols_results,
    }

    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[validate] Status={summary['status']}, errors={len(errors)}, summary saved to {summary_json_path}")
    if errors:
        raise AssertionError(f"Validation failed: {errors}")
    return summary


def _save_diagnostic_figures(df: pd.DataFrame, figures_dir: Path) -> None:
    """Create distribution comparison and speed-vs-gradient diagnostic plots."""
    real = df[df["data_type"] == "real"]
    synth = df[df["data_type"] == "synthetic"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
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
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
    fig.suptitle("Real vs. Synthetic Marginal Distributions", fontsize=12)
    fig.tight_layout()
    fig.savefig(figures_dir / "real_vs_synthetic_distributions.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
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
    fig.savefig(figures_dir / "speed_vs_gradient_scatter.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_validation()
