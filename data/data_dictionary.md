# Data Dictionary

This document defines every column in `data/raw/real_world_data.csv`, `data/raw/synthetic_data.csv`, and `data/processed/cycling_speed_dataset.csv`.

## 1. Model Variables

| Column | Data Type | Unit | Allowed Range / Values | Description |
|---|---|---|---|---|
| `road_gradient` | `float64` | `%` | `[-15.0, +20.0]` | Mean road slope over the cycling segment. For real observations, computed as the ordinary least squares (OLS) linear slope of recorded `altitude_m` against cumulative `distance_m` ($\times 100$) across a contiguous ~1 km steady-grade active segment. Positive values indicate climbs; negative values indicate descents. |
| `rider_weight` | `float64` | `kg` | `[45.0, 125.0]` (`75.0` excluded in real data) | Cyclist's body mass in kilograms. For real observations, taken from non-default ride-level `athlete_weight` metadata in GoldenCheetah OpenData (self-reported or smart-scale-synced, not independently verified or laboratory-measured). All `75.0 kg` values are excluded because GoldenCheetah uses `75.0 kg` as an unset-weight default, which also excludes genuine `75 kg` riders. Does not include bicycle or kit weight. |
| `average_speed` | `float64` | `km/h` | `[5.0, 80.0]` | Average cycling speed over the segment, computed as $(\text{segment\_distance\_m} / \text{segment\_duration\_s}) \times 3.6$ for real observations and from the generative model for synthetic observations. |

---

## 2. Identification, Provenance, and Split Columns

| Column | Data Type | Unit | Allowed Range / Values | Description |
|---|---|---|---|---|
| `observation_id` | `string` | — | `OBS_0001`–`OBS_0800` (real), `SYN_0001`–`SYN_0200` (synthetic) | Unique primary identifier for each observation across the final 1,000-row dataset. |
| `data_source` | `string` | — | `GoldenCheetah OpenData / GCclean v0.7` or `NumPy Physics-Informed Empirical Monte Carlo` | Human-readable name of the originating dataset or synthetic generator. |
| `data_type` | `string` | — | `real` or `synthetic` | Explicit provenance flag distinguishing measured real-world segments (`real`, $n=800$) from simulated observations (`synthetic`, $n=200$). |
| `source_reference` | `string` | — | `osf:10.17605/OSF.IO/6HFPZ\|athlete:...` or `synthetic_seed:20261213\|...` | Machine-traceable reference linking each real row to its OSF DOI, pseudonymous `athlete_id`, `activity_id`, and source archive SHA-256 prefix, or linking each synthetic row to its random seed and generator version. |
| `athlete_id` | `string` | — | UUID (real) or `SYNTH_<uuid>` (synthetic) | Pseudonymous rider identifier. Real observations contain 800 strictly distinct athletes (1 observation per athlete) to eliminate repeated-measures pseudoreplication and train/test rider leakage. |
| `activity_id` | `string` | — | `YYYY_MM_DD_HH_MM_SS` (real) or `NA` (synthetic) | GoldenCheetah local activity timestamp identifier within `athlete_id`. |
| `sport` | `string` | — | Cycling label (e.g. `Bike`, `Rennrad`, `Road`, `Unspecified`, or `Synthetic Road Cycling`) | Activity label recorded in GoldenCheetah (cleaned to exclude indoor trainers, virtual rides, running, and e-bikes). |
| `segment_distance_m` | `float64` | `m` | `[1000.0, 1200.0]` | Measured path distance covered by the ~1 km observation window. |
| `segment_duration_s` | `float64` | `s` | `[45.0, 900.0]` | Elapsed active pedaling time across the segment (`is_gap == 0`, `is_live == 1`). |
| `elevation_change_m` | `float64` | `m` | Realized $\Delta h$ | Net endpoint elevation change ($h_{\text{end}} - h_{\text{start}}$) over the segment. |
| `gradient_residual_std_m` | `float64` | `m` | `[0.0, 2.5]` (real) or `NaN` (synthetic) | Standard deviation of 1 Hz altitude residuals around the fitted linear grade line; measures grade uniformity across the 1 km window. |
| `ride_athlete_weight_source` | `string` | — | `gc_ride_metadata_nondefault` or `synthetic_distribution_model` | Provenance label indicating whether `rider_weight` comes from non-default ride-level GoldenCheetah `athlete_weight` metadata (`gc_ride_metadata_nondefault`) or the synthetic distribution model (`synthetic_distribution_model`). |
| `license` | `string` | — | `CC0-1.0` or `CC0-1.0 (project-generated)` | License governing reuse and redistribution of the record. |
| `osf_sha256` | `string` | — | 64-char hex SHA-256 (real) or `NA` (synthetic) | SHA-256 digest of the source athlete zip archive in OSF project `6hfpz` (from `GCclean` `manifest.parquet`). |
| `split` | `string` | — | `train` or `test` | Reproducible evaluation split (`cycling_speed_dataset.csv` only). `test` contains **only** `real` observations ($n=160$, 20% of real data); `train` contains the remaining `real` ($n=640$) and all `synthetic` ($n=200$) observations ($n=840$). |
