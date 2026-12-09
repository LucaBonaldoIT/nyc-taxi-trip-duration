"""Project-wide constants: paths, data sources, years, cross-validation folds and seed."""

from pathlib import Path

# Folders
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
TABLES_DIR = ROOT / "artifacts" / "tables"
FIGURES_DIR = ROOT / "artifacts" / "figures"
MODELS_DIR = ROOT / "artifacts" / "models"

# Data sources (NYC Taxi & Limousine Commission): one file per month
TRIPS_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{year}-{month:02d}.parquet"
ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
ZONES_FILE = DATA_DIR / "taxi_zone_lookup.csv"
ZONE_SHAPES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
ZONE_SHAPES_FILE = DATA_DIR / "taxi_zones.zip"  # polygons of the taxi zones, for maps


def trips_file(year: int, month: int) -> Path:
    return DATA_DIR / f"yellow_tripdata_{year}-{month:02d}.parquet"


# Years: the model is trained and cross-validated on 2024 and tested on 2025.
TRAIN_YEAR = 2024
TEST_YEAR = 2025
MONTHS = range(1, 13)

# Each month is sampled uniformly after the inclusion rules (about 4 M trips per year).
SAMPLE_FRACTION = 0.10

# Time-series cross-validation on the training year: expanding window,
# (training months, validation month).
CV_FOLDS = [
    ((1, 2, 3), 4),
    ((1, 2, 3, 4, 5), 6),
    ((1, 2, 3, 4, 5, 6, 7), 8),
    ((1, 2, 3, 4, 5, 6, 7, 8, 9), 10),
]

# The final model picks its number of trees by early stopping on a random holdout of the
# training year, which covers every month (cross-validation folds never see their validation month).
HOLDOUT_FRACTION = 0.05

# Privacy is measured on complete, unsampled published data: one month of the test year,
# and one week of it for the linkage attacks (uniqueness depends on the number of trips).
RELEASE_YEAR, RELEASE_MONTH = 2025, 10
RELEASE_WEEK = ("2025-10-06", "2025-10-12 23:59:59")

# Target population: trips with a plausible duration and distance
MIN_DURATION_MIN = 1
MAX_DURATION_MIN = 120
MAX_DISTANCE_MI = 100

# Newark, JFK and LaGuardia zone IDs
AIRPORT_ZONES = {1, 132, 138}

SEED = 42
