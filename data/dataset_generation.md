# Dataset Generation, Validation, and Statistical Integrity

This document details how the 1,000-observation dataset (`800` real + `200` synthetic) was constructed, validated, and partitioned for Multiple Linear Regression (**`average_speed` ~ `road_gradient` + `rider_weight`**).

---

## 1. Real-World Data Extraction Methodology (`n = 800`)

### 1.1 Source Selection & Filtering
- **Primary Datasets:** `GoldenCheetah/gcclean` (v0.7) and `GoldenCheetah/opendata-test`, both derived from the **GoldenCheetah OpenData Project** (`osf.io/6hfpz`, DOI `10.17605/OSF.IO/6HFPZ`, **CC0 1.0 Public Domain**).
- **Ride Eligibility Filters:**
  1. Channel presence (`data_flags`): must include GPS (`G`), Altitude (`A`), Distance (`D`), Speed (`S`), and must **not** contain Running dynamics (`R`).
  2. Sport filtering: excludes virtual cycling (`Zwift`, `Watopia`, `Tour of London`, `Innsbruck`, `Richmond`, `Yorkshire`, `NYC`, `Rouvy`, `Bkool`, `Tacx`), indoor trainers/rollers (`Turbo`, `Rollers`, `Rolle`, `NEO`, `Kickr`, `Wattbike`, `Indoor`, `HT`), and motorized e-bikes (`EBikeRide`, `pedelec`).
  3. Duration & sensor liveness: `active_measured_s >= 600` seconds and ride-level altitude span `max(altitude_m) - min(altitude_m) >= 5.0 m` (rejects stuck/frozen barometers while preserving genuinely flat 1 km segments).
  4. **Non-Default Rider Weight Filtering:** Cross-referenced `GCclean` `athlete_years.median_body_mass_kg` with raw ride-level `athlete_weight` metadata from `GoldenCheetah/opendata-test`. Excluded missing/invalid weights, weights outside `[45.0, 125.0] kg`, and all `75.0 kg` values (because GoldenCheetah uses `75.0 kg` as an unset-weight default, which also excludes genuine `75 kg` riders). Remaining values are non-default ride-level `athlete_weight` metadata—self-reported or smart-scale-synced, not independently verified or laboratory-measured—and **zero rider weights were fabricated or imputed**.
- **Candidate Pool Size:** `560,567` eligible outdoor rides across **`1,766` distinct real athletes**.

### 1.2 Independent Segment Extraction (1 Observation per Athlete)
- **Random Seed:** `REAL_SAMPLING_SEED = 20261212` (paired with per-athlete SHA-256 deterministic RNG so extraction is independent of multi-threaded network scheduling).
- **Sampling Unit:** Exactly **1 contiguous ~1 km steady-grade outdoor segment** (`1000–1200 m`, `45–900 s`) from 1 randomly selected qualifying ride of **800 strictly distinct athletes** (sampled across all 58 `GCclean` Parquet partitions). Choosing one segment per athlete eliminates repeated-measures pseudoreplication and prevents athlete leakage across train/test splits.
- **Contiguity & Glitch Guards:** `is_gap == 0`, `is_live == 1`, `dt == 1.0 s`, `0.5 m <= dd <= 30.0 m/s`, `|d_alt| <= 5.0 m/s`.
- **Variable Calculations:**
  - `road_gradient (%)`: Ordinary least squares (OLS) linear slope of 1 Hz `altitude_m` against `distance_m` ($\times 100$). Requires altitude residual $\text{SD} \le 2.5\text{ m}$ and $|\text{OLS gradient} - \text{net gradient}| \le 1.0\%$ so hillcrests or valleys whose endpoints cancel to 0% are excluded.
  - `average_speed (km/h)`: $(\text{segment\_distance\_m} / \text{segment\_duration\_s}) \times 3.6$.
  - `rider_weight (kg)`: Non-default ride-level `athlete_weight` metadata (`!= 75.0 kg`) from `GoldenCheetah/opendata-test` (`ride_athlete_weight_source = "gc_ride_metadata_nondefault"`), not independently verified or laboratory-measured.

---

## 2. Synthetic Data Generation Methodology (`n = 200`)

Synthetic generation was implemented **only after** finalizing the real schema and inspecting the 800 real observations (`src/cycling_speed_gradient/generate_synthetic.py`). No real observations were copied or perturbed.

- **Reproducible Seed:** `SYNTHETIC_SEED = 20261213` (`numpy.random.default_rng(20261213)`). `Faker` (seeded with `20261213`) was used strictly to create pseudonymous `SYNTH_<uuid4>` athlete identifiers, never for numerical modeling.
- **Marginal Distributions (Calibrated to Real Summary Statistics):**
  - `road_gradient (%)`: Three-regime Gaussian terrain mixture representing flat (`55%`, $\mathcal{N}(0.0, 0.45^2)$), rolling (`33%`, $\mathcal{N}(0.25, 1.45^2)$), and steep hill/mountain (`12%`, $\mathcal{N}(1.50, 4.30^2)$) segments, bounded within `[-10.0%, +14.5%]`.
  - `rider_weight (kg)`: Continuous right-skewed Lognormal distribution ($\mu = \ln(71.3)$, $\sigma = 0.128$), bounded within `[46.0, 115.0] kg` and rounded to `0.01 kg`.
- **Physics-Informed Speed Model (`average_speed`):**
  For each synthetic rider-segment pair, equilibrium ground speed $v$ ($\text{m/s}$) is solved numerically via bisection from the steady-state road-cycling power balance equation:
  $$P_{\text{eff}} = v \left(\frac{1}{2} \rho \, C_d A \, (v + v_{\text{wind}}) |v + v_{\text{wind}}| + m_{\text{sys}} g \left(C_{rr} \cos\theta + \sin\theta\right)\right)$$
  with randomized physical parameters:
  - Bicycle + gear mass $m_{\text{bike}} \sim \mathcal{U}(7.5, 10.5)\text{ kg}$ ($m_{\text{sys}} = \text{rider\_weight} + m_{\text{bike}}$)
  - Rolling resistance $C_{rr} \sim \mathcal{U}(0.004, 0.006)$, drag area $C_d A \sim \mathcal{N}(0.35, 0.045^2)\text{ m}^2$, air density $\rho = 1.20\text{ kg/m}^3$
  - Wind speed $v_{\text{wind}} \sim \mathcal{N}(0, 2.3^2)\text{ m/s}$
  - Rider effort power $P_{\text{base}} = 160 + 0.45 (\text{rider\_weight} - 72) + \mathcal{N}(0, 52^2)\text{ W}$, adjusted upward slightly on climbs and downward on descents (`< -1.5%`) to reflect real-world coasting/braking
  - Additional heteroscedastic traffic/pacing noise $\epsilon_v \sim \mathcal{N}(0, (1.8 + 0.4 \max(0, -\text{road\_gradient}))^2)\text{ km/h}$, clipped to `[6.0, 72.0] km/h`.
- **Simulated Segment Consistency:** `segment_distance_m ~ Uniform(1000, 1012)`, `segment_duration_s` rounded to `0.1 s`, and `average_speed` computed exactly as `(segment_distance_m / segment_duration_s) * 3.6`.

---

## 3. Validation Results & Outlier Investigation

All automated checks (`src/cycling_speed_gradient/validate.py`, summary in [validation_summary.json](../reports/validation_summary.json)) passed with **0 errors**:

- **Counts:** `1,000` total (`800` real from `800` unique athletes + `200` synthetic).
- **Missing Values & Duplicates:** `0` unexpected missing values; `0` duplicate `observation_id`s, `0` duplicate real `athlete_id`s, `0` duplicate `(athlete_id, activity_id)` pairs, and `0` identical `(road_gradient, rider_weight, average_speed)` triplets.
- **Range & Unit Consistency:** `0` out-of-bounds values; `0` real rows at `75.0 kg`; max arithmetic speed discrepancy `0.000189 km/h`.
- **Outliers Retained (Not Silently Removed):**
  - `road_gradient`: 141 IQR flags (`122` real, `19` synthetic), range `[-8.78%, +14.18%]`. Extreme real values reflect genuine steep mountain ascents (e.g., `OBS_0005`: `+14.18%` at `9.16 km/h`, altitude residual SD `1.08 m`) and fast descents (`OBS_0242`: `-7.16%` at `65.41 km/h`, residual SD `0.70 m`).
  - `rider_weight`: 8 real IQR flags (`98.0–115.29 kg`), retained as physically plausible heavy adult riders (`[45.5, 115.29] kg`).
  - `average_speed`: 33 IQR flags (`26` real, `7` synthetic; range `[5.58, 72.07] km/h`), representing legitimate slow steep climbs, fast descents, or slow flat recovery/urban riding (`OBS_0464`: `5.58 km/h` at `0.01%`). All outliers are physically plausible and retained so regression error variance is not artificially suppressed.

---

## 4. Real vs. Synthetic Distribution Comparison

| Variable | Real ($n=800$) Mean ± SD (Median) | Synthetic ($n=200$) Mean ± SD (Median) | KS $p$-value | Mann-Whitney $p$-value |
|---|---|---|---|---|
| `road_gradient` (%) | $0.280 \pm 2.209$ ($0.004$) | $0.248 \pm 1.978$ ($0.110$) | `0.1666` | `0.3164` |
| `rider_weight` (kg) | $71.902 \pm 9.352$ ($71.00$) | $71.500 \pm 9.324$ ($70.97$) | `0.7581` | `0.7778` |
| `average_speed` (km/h) | $29.641 \pm 8.675$ ($29.415$) | $30.147 \pm 9.631$ ($30.534$) | `0.2659` | `0.4287` |

**Correlations:**
- Real: $r(\text{gradient}, \text{speed}) = -0.675$, $r(\text{weight}, \text{speed}) = +0.018$, $r(\text{gradient}, \text{weight}) = -0.017$
- Synthetic: $r(\text{gradient}, \text{speed}) = -0.633$, $r(\text{weight}, \text{speed}) = +0.103$, $r(\text{gradient}, \text{weight}) = +0.0001$

---

## 5. Statistical Integrity, Limitations, and Leakage Prevention

1. **Real-Only Test Split (`SPLIT_SEED = 20261214`):**
   - `160` real observations (`20%` of the 800 real rows, stratified across 5 `road_gradient` quantiles) are reserved strictly in `split == "test"`.
   - All `200` synthetic observations and the remaining `640` real observations reside in `split == "train"` (`n = 840`).
   - Baseline OLS evaluated on the **real-only test set** ($n=160$) achieves:
     - Trained on `real` only ($n=640$): $R^2 = 0.4976$, $\text{RMSE} = 6.4624\text{ km/h}$, $\text{MAE} = 4.9796\text{ km/h}$
     - Trained on `real + synthetic` ($n=840$): $R^2 = 0.4961$, $\text{RMSE} = 6.4719\text{ km/h}$, $\text{MAE} = 4.9970\text{ km/h}$
   - Synthetic records do **not** inflate real-world test performance.
2. **Data-Source Limitations:**
   - `rider_weight` reflects non-default ride-level `athlete_weight` metadata (user-entered or smart-scale-synced in GoldenCheetah), not independently verified or laboratory-measured weights, and excludes bicycle + kit mass.
   - All `75.0 kg` values are excluded because GoldenCheetah uses `75.0 kg` as an unset-weight default; this also excludes genuine `75 kg` riders and creates a deliberate notch at `75.0 kg` in the real weight distribution (not present in the continuous synthetic distribution).
   - `road_gradient` is inferred from noisy 1 Hz barometric/GPS altitude rather than LiDAR road surveys.
3. **Sampling Bias:**
   - GoldenCheetah users are self-selected endurance athletes using power meters and training software; in the eligible pool of 1,766 athletes, **97.8% (`1,728`) are male** and **2.2% (`38`) are female**. Results do not generalize blindly to casual utility cyclists or balanced general populations.
4. **Confounding Factors:**
   - Unmeasured confounders strongly influence speed on any 1 km road segment: rider fitness/FTP, pacing intent (recovery ride vs interval effort), wind speed/direction, drafting/group riding, bicycle aerodynamics and mass, road surface/curves, and traffic stops.
   - Notice `rider_weight` shows near-zero unconditional linear correlation with `average_speed` ($r = +0.018$) because heavier riders tend to produce slightly higher absolute flat-road power while climbing slower per watt on steep positive gradients (a nonlinear / interaction effect not captured by an additive linear term alone).
5. **Correlation Does Not Establish Causation:**
   - Observed associations between `road_gradient`, `rider_weight`, and `average_speed` are observational. Although gravity physically opposes uphill motion, the fitted OLS slope reflects **observed speeds given cyclist pacing choices** (e.g., riders push higher power uphill and coast downhill), not a controlled causal dose-response at fixed power output.
