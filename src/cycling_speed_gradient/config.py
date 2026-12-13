"""Configuration constants and reproducibility parameters for dataset building."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_FIGURES_DIR = REPORTS_DIR / "figures"

DATA_CACHE_DIR = DATA_DIR / ".cache"

REAL_RAW_CSV = DATA_RAW_DIR / "real_world_data.csv"
SYNTHETIC_RAW_CSV = DATA_RAW_DIR / "synthetic_data.csv"
PROCESSED_DATASET_CSV = DATA_PROCESSED_DIR / "cycling_speed_dataset.csv"
VALIDATION_SUMMARY_JSON = REPORTS_DIR / "validation_summary.json"

# Reproducible random seeds
REAL_SAMPLING_SEED = 20261212
SYNTHETIC_SEED = 20261213
SPLIT_SEED = 20261214

# Dataset size targets
TARGET_REAL_COUNT = 800
TARGET_SYNTHETIC_COUNT = 200
TARGET_TOTAL_COUNT = TARGET_REAL_COUNT + TARGET_SYNTHETIC_COUNT
TEST_REAL_FRACTION = 0.20  # 160 real observations reserved strictly for testing

# Provenance constants
GCCLEAN_BASE_URL = "https://huggingface.co/datasets/GoldenCheetah/gcclean/resolve/main"
OPENDATA_TEST_BASE_URL = (
    "https://huggingface.co/datasets/GoldenCheetah/opendata-test/resolve/main"
)
OSF_DOI = "10.17605/OSF.IO/6HFPZ"
OSF_URL = "https://osf.io/6hfpz/"
REAL_DATA_SOURCE_NAME = "GoldenCheetah OpenData / GCclean v0.7"
SYNTHETIC_DATA_SOURCE_NAME = "NumPy Physics-Informed Empirical Monte Carlo"
REAL_WEIGHT_PROVENANCE_LABEL = "gc_ride_metadata_nondefault"
SYNTHETIC_WEIGHT_PROVENANCE_LABEL = "synthetic_distribution_model"
SOURCE_LICENSE = "CC0-1.0"

# Segment extraction and physical plausibility thresholds
MIN_RIDE_MEASURED_S = 600
MIN_RIDE_ALT_PTP_M = 5.0
MIN_SEGMENT_DIST_M = 1000.0
MAX_SEGMENT_DIST_M = 1200.0
MIN_SEGMENT_DURATION_S = 45.0
MAX_SEGMENT_DURATION_S = 900.0
MAX_ALT_RESIDUAL_STD_M = 2.5
MAX_OLS_NET_GRAD_DIFF_PCT = 1.0
MAX_STEP_SPEED_MS = 30.0
MIN_STEP_DIST_M = 0.5
MAX_STEP_ALT_M = 5.0

MIN_RIDER_WEIGHT_KG = 45.0
MAX_RIDER_WEIGHT_KG = 125.0
EXCLUDED_DEFAULT_WEIGHT_KG = 75.0
MIN_ROAD_GRADIENT_PCT = -15.0
MAX_ROAD_GRADIENT_PCT = 20.0
MIN_AVERAGE_SPEED_KMH = 5.0
MAX_AVERAGE_SPEED_KMH = 80.0

INDOOR_VIRTUAL_SPORT_REGEX = (
    r"virtual|zwift|watopia|trainer|indoor|\bind\b|rouvy|bkool|tacx|"
    r"sufferfest|peloton|wattbike|erg|spinning|rollers|rolle|turbo|"
    r"\bneo\b|kickr|ebike|e-bike|pedelec|hometrainer|heimtrainer|\bht\b|"
    r"tour of london|innsbruckring|richmond rambler|off the maap|london @|"
    r"// stage|stage \d+ \([a-e]\)|men & women|\(short distance\)|\(long distance\)|"
    r"^\s*(?:london|innsbruck|yorkshire|nyc|richmond)\s*$|group ride \([a-e]\)|"
    r"community league|tt challenge"
)

DATASET_COLUMNS = [
    "observation_id",
    "road_gradient",
    "rider_weight",
    "average_speed",
    "data_source",
    "data_type",
    "source_reference",
    "athlete_id",
    "activity_id",
    "sport",
    "segment_distance_m",
    "segment_duration_s",
    "elevation_change_m",
    "gradient_residual_std_m",
    "ride_athlete_weight_source",
    "license",
    "osf_sha256",
    "split",
]
