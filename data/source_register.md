# Source Register

This register documents every real-world data source evaluated and used for the **Cycling Speed vs Road Gradient — Multiple Linear Regression** project.

---

## 1. Selected Primary Real-World Source (Used for All 800 Real Observations)

### 1.1 GoldenCheetah OpenData Project (GCOD)
- **Title:** GoldenCheetah OpenData Project
- **Creator / Maintainer:** Mark Liversedge & GoldenCheetah Contributors
- **Collection Period:** Ride years 2005–2020 (uploaded 2018–2020)
- **Repository URL:** <https://osf.io/6hfpz/>
- **DOI:** `10.17605/OSF.IO/6HFPZ`
- **GitHub Tooling & Documentation:** <https://github.com/GoldenCheetah/OpenData>
- **Parquet Mirror (Raw Activities & Athlete Weight Metadata):** <https://huggingface.co/datasets/GoldenCheetah/opendata-test>
- **License:** **CC0 1.0 Universal (Public Domain Dedication)** — <https://creativecommons.org/publicdomain/zero/1.0/>
- **Reuse & Redistribution Permitted:** Yes (unrestricted public domain reuse, adaptation, and redistribution).
- **Collection Method:** Voluntary, anonymized contributions exported from the GoldenCheetah desktop endurance training application, recording second-by-second cycling computer / power-meter / GPS / barometric altimeter telemetry (`secs, km, power, hr, cad, alt`) together with per-ride JSON metadata (`athlete_weight`, `sport`, `data_flags`, summary metrics).
- **Relevant Citation:**
  > Liversedge, M. (2018). *GoldenCheetah OpenData Project*. Open Science Framework. `https://doi.org/10.17605/OSF.IO/6HFPZ`

### 1.2 GCclean v0.7 (Curated 1 Hz Cycling Cohort of GCOD)
- **Title:** GCclean v0.7
- **Authors:** Michael J. Puchowicz, Jeffrey A. Rothschild
- **Repository URL:** <https://huggingface.co/datasets/GoldenCheetah/gcclean>
- **License:** **CC0 1.0 Universal (Public Domain Dedication)** (matching GCOD)
- **Reuse & Redistribution Permitted:** Yes (CC0 1.0).
- **Scale:** 1,866 athletes, 4,029 athlete-years, 780,070 cycling rides, ~5.43 billion 1 Hz samples. After filtering to outdoor GPS+Altitude+Distance+Speed non-running/non-virtual rides with non-default ride-level `athlete_weight` metadata (`!= 75.0 kg`, within `[45, 125] kg`), the eligible candidate pool comprises **560,567 rides across 1,766 distinct athletes** (1,728 male, 38 female; median rider weight mean 72.15 kg, SD 9.49 kg).
- **How Used:**
  - Provides cleaned 1 Hz cycling time-series (`time_s`, `distance_m`, `altitude_m`, `is_gap`, `is_live`) trimmed to active riding windows, non-cycling sport label screening, and athlete-year body-mass screening.
  - Cross-referenced directly against `GoldenCheetah/opendata-test` (`data/activities/*.parquet`) to extract ride-level `athlete_weight` (kg) metadata from the original GoldenCheetah JSON records and exclude missing values, out-of-range values, and all `75.0 kg` entries (GoldenCheetah's unset-weight default, `GC_WEIGHT = "75.0"` in `RideItem.cpp`). Note that excluding all `75.0 kg` entries also excludes genuine `75 kg` riders, and remaining weights are self-reported or smart-scale-synced metadata rather than independently verified or laboratory-measured values.
  - Linked back to original OSF athlete archives via `gcod_zip_sha256` (`manifest.parquet`).
- **Relevant Citation:**
  > Puchowicz, M. J., & Rothschild, J. A. (2026). *GCclean v0.7*. Hugging Face. `https://huggingface.co/datasets/GoldenCheetah/gcclean`

---

## 2. Variable Provenance & Calculation Notes for Selected Source

| Variable | Original Field(s) | Method | Limitations |
|---|---|---|---|
| `rider_weight` (kg) | `athlete_weight` (`GoldenCheetah/opendata-test`) & `median_body_mass_kg` (`GCclean`) | Non-default ride-level `athlete_weight` metadata (self-reported or smart-scale-synced); rides/years with missing, out-of-range (`<45` or `>125` kg), or `75.0 kg` entries were excluded | Not independently verified or laboratory-measured; all `75.0 kg` values are excluded because GoldenCheetah uses `75.0 kg` as an unset-weight default, which also excludes genuine `75 kg` riders; bike + gear mass (~7–11 kg) is not included in `rider_weight`. |
| `road_gradient` (%) | `altitude_m`, `distance_m` (`GCclean` 1 Hz `timeseries`) | Ordinary least squares (OLS) linear slope of `altitude_m` vs `distance_m` ($\times 100$) over contiguous ~1 km active segments (`is_gap == 0`, `is_live == 1`), filtered for grade steadiness (altitude residual SD $\le 2.5\text{ m}$ and $|\text{OLS} - \text{net}| \le 1.0\%$) | Computed from device GPS/barometric elevation and wheel/GPS distance rather than road survey maps; subject to barometric drift, GPS elevation quantization, and wind/traffic confounders. |
| `average_speed` (km/h) | `distance_m`, `time_s` (`GCclean` 1 Hz `timeseries`) | $(\Delta \text{distance\_m} / \Delta \text{time\_s}) \times 3.6$ over the exact extracted ~1 km segment | Reflects observed outdoor riding speed (affected by effort, drafting, traffic, weather, and bike aerodynamics), not controlled maximal time-trial velocity. |

---

## 3. Alternative Sources Investigated (Not Selected)

| Source | URL / DOI | License | Variables Present | Reason Not Used |
|---|---|---|---|---|
| **Cycling Analytics Data Sets** (*Geospatial Road Cycling Race Results*, Janssens et al., 2023/2024) | `https://doi.org/10.6084/m9.figshare.24566542` | CC BY 4.0 (arXiv descriptor `2410.09055`) | Pro race results (2017–2023), GPX courses, elevation/gradient | Lacks individual rider body weight (`rider_weight`). |
| **Inria Scikit-Learn MOOC `bike_rides.csv`** | `https://github.com/INRIA/scikit-learn-mooc` | Open educational (BSD/CC) | `timestamp`, `power`, `heart-rate`, `cadence`, `speed`, `acceleration`, `slope` | Single rider time-series; lacks rider weight variation across riders. |
| **Road gradient and cycling power** (Valenzuela et al., *JSAMS* 2022) | `https://doi.org/10.1016/j.jsams.2022.10.001` | Proprietary / restricted | Professional cyclist power, speed, gradient, body mass | Raw team files restricted by confidentiality agreements; not publicly downloadable/redistributable. |
| **Virtual Cycling Data** (Prochazka et al., Zenodo) | `https://doi.org/10.5281/zenodo.17163012` | Open access (Zenodo) | Smart-trainer accelerometry at fixed slopes (`-8°`, `-4°`, `0°`, etc.) | Controlled indoor ergometer lab sessions for a small experimental sample, not 800 independent outdoor riders. |
| **Soft sensor development for cyclist power prediction** (Cano Izquierdo et al., Zenodo) | `https://doi.org/10.5281/zenodo.12782156` | CC BY 4.0 | Telemetry for cyclist power prediction | Small cohort dataset focused on power prediction rather than 800 distinct riders with outdoor gradient segments. |
| **Strava API & Personal Kaggle Strava CSVs** | Strava Developer Terms / Kaggle | API restricts redistribution | Ride summary distance, time, elevation gain, speed | Strava API agreement prohibits public dataset redistribution; personal Kaggle CSVs typically cover 1 rider and omit body weight. |
