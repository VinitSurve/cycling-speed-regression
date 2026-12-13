"""Generate 200 synthetic cycling observations using NumPy + cycling physics Monte Carlo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from faker import Faker

from cycling_speed_gradient.config import (
    MAX_AVERAGE_SPEED_KMH,
    MAX_RIDER_WEIGHT_KG,
    MAX_ROAD_GRADIENT_PCT,
    MIN_AVERAGE_SPEED_KMH,
    MIN_RIDER_WEIGHT_KG,
    MIN_ROAD_GRADIENT_PCT,
    REAL_RAW_CSV,
    SOURCE_LICENSE,
    SYNTHETIC_DATA_SOURCE_NAME,
    SYNTHETIC_RAW_CSV,
    SYNTHETIC_SEED,
    SYNTHETIC_WEIGHT_PROVENANCE_LABEL,
    TARGET_SYNTHETIC_COUNT,
)

GRAVITY_MS2 = 9.80665
AIR_DENSITY_KGM3 = 1.20


def _solve_steady_cycling_speed_ms(
    power_w: float,
    gradient_pct: float,
    total_mass_kg: float,
    cda_m2: float,
    crr: float,
    wind_ms: float,
) -> float:
    """Solve the steady-state road-cycling power-balance equation for ground speed (m/s)."""
    theta = np.arctan(gradient_pct / 100.0)
    f_grav_roll = total_mass_kg * GRAVITY_MS2 * (crr * np.cos(theta) + np.sin(theta))

    lo, hi = 1.5, 22.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        v_rel = mid + wind_ms
        f_aero = 0.5 * AIR_DENSITY_KGM3 * cda_m2 * v_rel * abs(v_rel)
        p_req = mid * (f_aero + f_grav_roll)
        if p_req < power_w:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate_synthetic_dataset(
    n_obs: int = TARGET_SYNTHETIC_COUNT,
    seed: int = SYNTHETIC_SEED,
    real_path: Path = REAL_RAW_CSV,
    output_path: Path = SYNTHETIC_RAW_CSV,
) -> pd.DataFrame:
    """Generate `n_obs` synthetic records calibrated to real summary distributions and physics."""
    if not real_path.exists():
        raise FileNotFoundError(
            f"Real dataset not found at {real_path}. Extract real data first."
        )
    real_df = pd.read_csv(real_path)
    print(
        "[generate_synthetic] Real reference stats: "
        f"n={len(real_df)}, grad_mean={real_df['road_gradient'].mean():.3f}%, "
        f"weight_mean={real_df['rider_weight'].mean():.2f} kg, "
        f"speed_mean={real_df['average_speed'].mean():.2f} km/h"
    )

    rng = np.random.default_rng(seed)
    fake = Faker()
    fake.seed_instance(seed)

    # 1. Road gradient (%): 3-regime terrain mixture (flat / rolling / alpine)
    gradients: list[float] = []
    while len(gradients) < n_obs:
        regime_draw = float(rng.random())
        if regime_draw < 0.55:
            g = float(rng.normal(0.0, 0.45))
        elif regime_draw < 0.88:
            g = float(rng.normal(0.25, 1.45))
        else:
            g = float(rng.normal(1.50, 4.30))
        if max(-10.0, MIN_ROAD_GRADIENT_PCT) <= g <= min(14.5, MAX_ROAD_GRADIENT_PCT):
            gradients.append(round(g, 4))

    # 2. Rider body weight (kg): right-skewed lognormal calibrated to real riders
    weights: list[float] = []
    while len(weights) < n_obs:
        w = float(rng.lognormal(mean=np.log(71.3), sigma=0.128))
        if max(46.0, MIN_RIDER_WEIGHT_KG) <= w <= min(115.0, MAX_RIDER_WEIGHT_KG):
            weights.append(round(w, 2))

    # 3. Physics-informed cycling equilibrium speed + stochastic effort/wind/traffic variation
    rows: list[dict[str, Any]] = []
    for idx, (grad_pct, rider_kg) in enumerate(zip(gradients, weights), start=1):
        bike_mass_kg = float(rng.uniform(7.5, 10.5))
        total_mass_kg = rider_kg + bike_mass_kg
        crr = float(rng.uniform(0.004, 0.006))
        cda = float(np.clip(rng.normal(0.35, 0.045), 0.24, 0.48))
        wind_ms = float(rng.normal(0.0, 2.3))

        base_power = 160.0 + 0.45 * (rider_kg - 72.0) + float(rng.normal(0.0, 52.0))
        if grad_pct < -1.5:
            coast_factor = float(np.clip(1.0 + 0.14 * (grad_pct + 1.5), 0.12, 1.0))
            eff_power = max(25.0, base_power * coast_factor)
        else:
            climb_effort = 1.0 + 0.045 * max(0.0, grad_pct)
            eff_power = float(np.clip(base_power * climb_effort, 70.0, 420.0))

        v_eq_kmh = (
            _solve_steady_cycling_speed_ms(
                power_w=eff_power,
                gradient_pct=grad_pct,
                total_mass_kg=total_mass_kg,
                cda_m2=cda,
                crr=crr,
                wind_ms=wind_ms,
            )
            * 3.6
        )
        noise_kmh = float(rng.normal(0.0, 1.8 + 0.4 * max(0.0, -grad_pct)))
        speed_kmh = float(
            np.clip(v_eq_kmh + noise_kmh, max(6.0, MIN_AVERAGE_SPEED_KMH), min(72.0, MAX_AVERAGE_SPEED_KMH))
        )

        # Simulated 1-km segment distance & duration consistent with speed_kmh
        seg_dist_m = round(float(rng.uniform(1000.0, 1012.0)), 2)
        seg_dur_s = round(seg_dist_m / (speed_kmh / 3.6), 1)
        exact_speed_kmh = round((seg_dist_m / seg_dur_s) * 3.6, 4)
        elev_change_m = round(seg_dist_m * (grad_pct / 100.0), 2)

        synth_athlete_id = f"SYNTH_{fake.uuid4()}"
        rows.append(
            {
                "observation_id": f"SYN_{idx:04d}",
                "road_gradient": grad_pct,
                "rider_weight": rider_kg,
                "average_speed": exact_speed_kmh,
                "data_source": SYNTHETIC_DATA_SOURCE_NAME,
                "data_type": "synthetic",
                "source_reference": f"synthetic_seed:{seed}|generator:physics_monte_carlo_v1",
                "athlete_id": synth_athlete_id,
                "activity_id": "NA",
                "sport": "Synthetic Road Cycling",
                "segment_distance_m": seg_dist_m,
                "segment_duration_s": seg_dur_s,
                "elevation_change_m": elev_change_m,
                "gradient_residual_std_m": np.nan,
                "ride_athlete_weight_source": SYNTHETIC_WEIGHT_PROVENANCE_LABEL,
                "license": f"{SOURCE_LICENSE} (project-generated)",
                "osf_sha256": "NA",
            }
        )

    df_synth = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_synth.to_csv(output_path, index=False, na_rep="NA")
    print(f"[generate_synthetic] Saved {len(df_synth)} synthetic observations to {output_path}")
    return df_synth


if __name__ == "__main__":
    generate_synthetic_dataset()
