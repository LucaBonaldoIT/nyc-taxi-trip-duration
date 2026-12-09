"""Download, clean, sample and split the NYC TLC Yellow Taxi trip records."""

import urllib.request

import numpy as np
import pandas as pd

from . import config

# Columns shared by every monthly file (2025 adds a congestion-toll column we do not use).
COLUMNS = [
    "VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count", "trip_distance",
    "RatecodeID", "store_and_fwd_flag", "PULocationID", "DOLocationID", "payment_type", "fare_amount",
    "extra", "mta_tax", "tip_amount", "tolls_amount", "improvement_surcharge", "total_amount",
    "congestion_surcharge", "Airport_fee",
]


def download(overwrite: bool = False) -> None:
    """Fetch every monthly file of the training and test years, the zone lookup and the zone polygons."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    sources = [(config.ZONES_URL, config.ZONES_FILE), (config.ZONE_SHAPES_URL, config.ZONE_SHAPES_FILE)]
    for year in (config.TRAIN_YEAR, config.TEST_YEAR):
        for month in config.MONTHS:
            url = config.TRIPS_URL.format(year=year, month=month)
            sources.append((url, config.trips_file(year, month)))

    for url, path in sources:
        if path.exists() and not overwrite:
            continue
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)


def load_zones() -> pd.DataFrame:
    """Official TLC zone lookup, indexed by LocationID (columns: Borough, Zone)."""
    zones = pd.read_csv(config.ZONES_FILE)
    return zones.set_index("LocationID")


def load_zone_shapes():
    """Official TLC taxi-zone polygons, indexed by LocationID, in Web Mercator for map tiles."""
    import geopandas as gpd  # only needed for maps

    shapes = gpd.read_file(f"zip://{config.ZONE_SHAPES_FILE}!taxi_zones/taxi_zones.shp")

    # A few zones are split into several rows (islands): merge them into one polygon per zone.
    shapes = shapes.dissolve(by="LocationID")
    return shapes.to_crs(epsg=3857)


# --------------------------------------------------------------------------- #
# One month: the published file and its inclusion rules
# --------------------------------------------------------------------------- #
def load_source(year: int, month: int) -> pd.DataFrame:
    """One published monthly file as it is, plus the trip duration in minutes."""
    trips = pd.read_parquet(config.trips_file(year, month), columns=COLUMNS)

    # Target: minutes between pickup and dropoff.
    elapsed = trips.tpep_dropoff_datetime - trips.tpep_pickup_datetime
    trips["duration"] = elapsed.dt.total_seconds() / 60
    return trips


def reversal_records(src: pd.DataFrame) -> pd.Series:
    """Negative-fare records that reverse a trip recorded elsewhere in the file.

    A reversal has the same pickup and dropoff times and zones as a charged trip, and
    exactly the opposite fare: it is the same trip recorded a second time (a refund or
    cancellation), so it duplicates a real trip.
    """
    trip_key = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID"]

    # Charged trips, and negative records with their fare turned positive for matching.
    charged = src.loc[src.fare_amount > 0, trip_key + ["fare_amount"]]
    negative = src.loc[src.fare_amount < 0, trip_key + ["fare_amount"]].copy()
    negative["fare_amount"] = -negative.fare_amount

    # A negative record is a reversal if a charged trip matches it exactly.
    matches = negative.reset_index().merge(charged.drop_duplicates(), on=trip_key + ["fare_amount"])
    is_reversal = pd.Series(False, index=src.index)
    is_reversal.loc[matches["index"].unique()] = True
    return is_reversal


def scope_filters(src: pd.DataFrame, year: int, month: int) -> dict[str, pd.Series]:
    """Inclusion rules that define the target population, in the order they are applied."""
    pickup = src.tpep_pickup_datetime
    month_start = pd.Timestamp(year=year, month=month, day=1)
    next_month = month_start + pd.offsets.MonthBegin(1)

    in_month = (pickup >= month_start) & (pickup < next_month)
    plausible_duration = src.duration.between(config.MIN_DURATION_MIN, config.MAX_DURATION_MIN)
    positive_distance = src.trip_distance > 0
    plausible_distance = src.trip_distance <= config.MAX_DISTANCE_MI
    not_a_reversal = ~reversal_records(src)

    return {
        "pickup within the file's month": in_month,
        f"duration {config.MIN_DURATION_MIN}-{config.MAX_DURATION_MIN} min": plausible_duration,
        "distance > 0 mi": positive_distance,
        f"distance <= {config.MAX_DISTANCE_MI} mi": plausible_distance,
        "not a reversal of a charged trip": not_a_reversal,
    }


def add_context(trips: pd.DataFrame) -> pd.DataFrame:
    """Calendar columns and the borough of each zone, used throughout the analysis."""
    pickup = trips.tpep_pickup_datetime
    trips["year"] = pickup.dt.year
    trips["month"] = pickup.dt.month

    borough_of_zone = load_zones().Borough
    trips["PU_borough"] = trips.PULocationID.map(borough_of_zone).fillna("Unknown")
    trips["DO_borough"] = trips.DOLocationID.map(borough_of_zone).fillna("Unknown")
    return trips


def scoped_month(year: int, month: int) -> pd.DataFrame:
    """All trips of one month that satisfy every inclusion rule (no sampling)."""
    src = load_source(year, month)
    rules = pd.concat(scope_filters(src, year, month), axis=1)
    keep = rules.all(axis=1)
    return src.loc[keep].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Whole years: uniform monthly samples, cached on disk
# --------------------------------------------------------------------------- #
def load_year(year: int) -> pd.DataFrame:
    """A uniform SAMPLE_FRACTION sample of every month of `year`, after the inclusion rules."""
    cache = config.DATA_DIR / f"sample_{year}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    samples = []
    for month in config.MONTHS:
        trips = scoped_month(year, month)
        # Uniform sampling keeps the distribution of hours, routes and seasons.
        sample = trips.sample(frac=config.SAMPLE_FRACTION, random_state=config.SEED + month)
        samples.append(sample)
        print(f"{year}-{month:02d}: {len(trips):,} trips in scope, {len(sample):,} sampled", flush=True)

    trips = pd.concat(samples, ignore_index=True)
    trips = add_context(trips)
    trips.to_parquet(cache)
    return trips


def load_trips() -> pd.DataFrame:
    """Training-year sample followed by test-year sample, with year and month columns."""
    train = load_year(config.TRAIN_YEAR)
    test = load_year(config.TEST_YEAR)
    return pd.concat([train, test], ignore_index=True)


def load_release() -> pd.DataFrame:
    """One complete published month of the test year, as an attacker would see it."""
    trips = scoped_month(config.RELEASE_YEAR, config.RELEASE_MONTH)
    return add_context(trips)


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def holdout_draw(trips: pd.DataFrame) -> np.ndarray:
    """A random 5% of all trips (fixed seed), set aside to choose the number of trees."""
    rng = np.random.default_rng(config.SEED)
    return rng.random(len(trips)) < config.HOLDOUT_FRACTION


def fold_masks(trips: pd.DataFrame, train_months: tuple, valid_month: int) -> dict:
    """Masks of one time-series cross-validation fold inside the training year.

    fit      the fold's training months, minus the holdout
    holdout  a random 5% of the fold's training months, used only for early stopping
    valid    the validation month, used only to report the error
    """
    in_train_year = (trips.year == config.TRAIN_YEAR).to_numpy()
    month = trips.month.to_numpy()
    in_train_months = in_train_year & np.isin(month, train_months)
    drawn = holdout_draw(trips)
    return {
        "fit": in_train_months & ~drawn,
        "holdout": in_train_months & drawn,
        "valid": in_train_year & (month == valid_month),
    }


def final_masks(trips: pd.DataFrame) -> dict:
    """The final split of the training year and the test year.

    fit      training-year trips the model and the target statistics are learned from
    holdout  a random 5% of the training year, covering every month, used only to choose
             the number of trees by early stopping
    test     the whole test year
    """
    in_train_year = (trips.year == config.TRAIN_YEAR).to_numpy()
    in_test_year = (trips.year == config.TEST_YEAR).to_numpy()

    # Random draw with a fixed seed, so every script gets the same holdout.
    drawn = holdout_draw(trips)
    return {
        "fit": in_train_year & ~drawn,
        "holdout": in_train_year & drawn,
        "test": in_test_year,
    }
