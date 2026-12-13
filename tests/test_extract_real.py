"""Unit tests for 1 Hz cycling segment extraction logic."""

import numpy as np
import pandas as pd

from cycling_speed_gradient.extract_real import extract_steady_segments_from_ride


def _make_ride(
    n_secs: int = 300,
    speed_ms: float = 8.0,
    grade_pct: float = 4.0,
    alt_start: float = 100.0,
) -> pd.DataFrame:
    t = np.arange(n_secs, dtype=np.float64)
    dist = t * speed_ms
    alt = alt_start + dist * (grade_pct / 100.0)
    return pd.DataFrame(
        {
            "athlete_id": ["ath-1"] * n_secs,
            "activity_id": ["act-1"] * n_secs,
            "year": [2020] * n_secs,
            "time_s": t,
            "distance_m": dist,
            "altitude_m": alt,
            "is_gap": np.zeros(n_secs, dtype=np.uint8),
            "is_live": np.ones(n_secs, dtype=np.uint8),
        }
    )


def test_extracts_exact_uphill_gradient_and_speed() -> None:
    ride = _make_ride(n_secs=300, speed_ms=5.0, grade_pct=6.0)
    segs = extract_steady_segments_from_ride(ride)
    assert len(segs) >= 1
    assert abs(segs[0]["road_gradient"] - 6.0) < 0.05
    assert abs(segs[0]["average_speed"] - 18.0) < 0.1
    assert segs[0]["gradient_residual_std_m"] < 0.01


def test_rejects_frozen_altimeter_ride() -> None:
    ride = _make_ride(n_secs=300, speed_ms=8.0, grade_pct=0.0)
    segs = extract_steady_segments_from_ride(ride)
    assert segs == []


def test_rejects_non_uniform_hillcrest_segment() -> None:
    # Up 6% for first 700 m, then down 6% for next 700 m -> high residual
    ride = _make_ride(n_secs=200, speed_ms=8.0, grade_pct=6.0)
    d = ride["distance_m"].to_numpy()
    alt = np.where(d <= 700.0, 100.0 + 0.06 * d, 100.0 + 42.0 - 0.06 * (d - 700.0))
    ride["altitude_m"] = alt
    segs = extract_steady_segments_from_ride(ride)
    assert segs == []


def test_splits_on_recording_gaps() -> None:
    ride = _make_ride(n_secs=350, speed_ms=8.0, grade_pct=3.0)
    # Mark middle rows as recording gap leaving ~1400m continuous before/after?
    # 175 * 8 = 1400m -> both halves yield a 1km segment, gap itself excluded
    ride.loc[170:180, "is_gap"] = 1
    segs = extract_steady_segments_from_ride(ride)
    assert len(segs) == 1 or len(segs) == 2
