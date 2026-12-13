# Cycling Speed vs Road Gradient — Multiple Linear Regression

MCA Major Project dataset and reproducible data pipeline studying how **road gradient (%)** and **rider weight (kg)** relate to **average cycling speed (km/h)**.

## Dataset Summary (`n = 1,000` Observations)

- **Real-world observations (`n = 800`):** Extracted from **800 strictly distinct athletes** in the [GoldenCheetah OpenData / GCclean v0.7](https://huggingface.co/datasets/GoldenCheetah/gcclean) corpus (OSF DOI [`10.17605/OSF.IO/6HFPZ`](https://osf.io/6hfpz/), **CC0 1.0 Public Domain**), paired with non-default ride-level `athlete_weight` metadata (`GoldenCheetah/opendata-test`, `ride_athlete_weight_source = "gc_ride_metadata_nondefault"`). All `75.0 kg` values are excluded because GoldenCheetah uses `75.0 kg` as an unset-weight default (which also excludes genuine `75 kg` riders), and remaining weights are self-reported or scale-synced metadata rather than independently verified or laboratory-measured values. Each real row is a contiguous ~1 km steady-grade outdoor cycling segment (`is_gap == 0`, `is_live == 1`).
- **Synthetic observations (`n = 200`):** Generated with a reproducible NumPy (`seed=20261213`) physics-informed Monte Carlo model solving steady-state cycling power balance across a three-regime terrain mixture and right-skewed Lognormal weight distribution (using `Faker` strictly for pseudonymous `SYNTH_*` IDs).
- **Real-only Test Split (`split = "test"`):** `160` real observations (20% of real data, stratified across 5 gradient quantiles) are reserved strictly for evaluation; all `200` synthetic records stay in `split = "train"` (`n = 840`).

## Repository Structure

```text
├── data/
│   ├── raw/
│   │   ├── real_world_data.csv          # 800 real observations (800 unique athletes)
│   │   └── synthetic_data.csv           # 200 synthetic observations
│   ├── processed/
│   │   └── cycling_speed_dataset.csv    # 1,000 combined rows with train/test split
│   ├── data_dictionary.md               # Column schema, units, ranges, metadata
│   ├── source_register.md               # Provenance, licenses, evaluated alternatives
│   └── dataset_generation.md            # Methodology, validation, statistical integrity
├── reports/
│   ├── validation_summary.json          # Automated validation & baseline OLS report
│   └── figures/                         # Diagnostic distribution & scatter plots
├── src/cycling_speed_gradient/
│   ├── config.py                        # Seeds, URLs, thresholds, schema
│   ├── extract_real.py                  # Stream & extract 800 real segments
│   ├── generate_synthetic.py            # Physics-informed synthetic generator
│   ├── build_dataset.py                 # Merge raw splits + real-only test split
│   └── validate.py                      # Integrity checks, KS tests, OLS check, plots
└── tests/
    ├── test_extract_real.py             # Unit tests for 1 Hz segment extraction
    ├── test_build_dataset.py            # Unit tests for real-only test split
    └── test_validation_outputs.py       # End-to-end validation assertions
```

## Reproducing the Pipeline

```bash
# Install environment
uv sync

# Run full pipeline (or pass --skip-real-extract to reuse cached raw real CSV)
uv run cycling-speed-gradient --skip-real-extract

# Run automated tests
uv run pytest -v
```

## Attribution & License

Real-world observations derive from the **GoldenCheetah OpenData Project** (Liversedge, 2018, [`10.17605/OSF.IO/6HFPZ`](https://osf.io/6hfpz/)) and **GCclean v0.7** (Puchowicz & Rothschild, 2026), both released under **CC0 1.0 Universal**.
