"""Three feature sets, all restricted to information available at pickup.

- raw:          identifiers and the pickup timestamp, optionally parsed into hour/weekday/month.
- standard:     a conventional engineered set (cyclical time, zones, routes, season).
- explainable:  13 features, each with a one-sentence meaning a non-expert can check.

Features learned from the target are fitted on the rows in `fit` only (the training months
of a cross-validation fold, or the whole training year for the final model).
"""

import json

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from . import config
from .data import load_zones


def as_category(values: pd.Series) -> pd.Series:
    """Nominal attribute as a pandas category, with missing values as an explicit 'Missing' level."""
    text = values.astype("object").where(values.notna(), "Missing")
    return text.astype(str).astype("category")


def is_holiday(pickup: pd.Series) -> pd.Series:
    """US federal holidays (New Year, MLK Day, ..., Thanksgiving, Christmas)."""
    first_year, last_year = pickup.dt.year.min(), pickup.dt.year.max()
    holidays = USFederalHolidayCalendar().holidays(start=f"{first_year}-01-01", end=f"{last_year}-12-31")
    return pickup.dt.normalize().isin(holidays)


# --------------------------------------------------------------------------- #
# Raw features
# --------------------------------------------------------------------------- #
def raw_features(trips: pd.DataFrame, parse_calendar: bool) -> pd.DataFrame:
    features = pd.DataFrame(index=trips.index)

    # Identifiers are nominal: treat them as categories, not as numbers.
    for column in ["PULocationID", "DOLocationID", "VendorID", "RatecodeID", "store_and_fwd_flag"]:
        features[column] = as_category(trips[column])
    features["passenger_count"] = trips.passenger_count

    pickup = trips.tpep_pickup_datetime
    if parse_calendar:
        # Only parsing the timestamp, no domain knowledge.
        features["pickup_hour"] = pickup.dt.hour
        features["pickup_dayofweek"] = pickup.dt.dayofweek
        features["pickup_month"] = pickup.dt.month
    else:
        # The timestamp as one number: every test value lies beyond the training range,
        # so the model cannot learn time of day or season from it.
        since_training_start = pickup - pd.Timestamp(year=config.TRAIN_YEAR, month=1, day=1)
        features["pickup_minute"] = since_training_start.dt.total_seconds() / 60
    return features


# --------------------------------------------------------------------------- #
# Standard engineered features
# --------------------------------------------------------------------------- #
def standard_features(trips: pd.DataFrame) -> pd.DataFrame:
    zones = load_zones()
    pickup = trips.tpep_pickup_datetime
    hour = pickup.dt.hour
    weekday = pickup.dt.dayofweek
    features = pd.DataFrame(index=trips.index)

    # Raw fields kept as they are.
    features["passenger_count"] = trips.passenger_count
    for column in ["VendorID", "RatecodeID", "store_and_fwd_flag", "PULocationID", "DOLocationID"]:
        features[column] = as_category(trips[column])

    # Calendar features and flags.
    features["pickup_hour"] = hour
    features["pickup_dayofweek"] = weekday
    features["pickup_day"] = pickup.dt.day
    features["pickup_month"] = pickup.dt.month
    is_working_day = weekday < 5
    morning_peak = hour.between(7, 9)
    evening_peak = hour.between(16, 18)
    features["is_weekend"] = (~is_working_day).astype("int8")
    features["is_rush_hour"] = (is_working_day & (morning_peak | evening_peak)).astype("int8")
    features["is_night"] = ((hour >= 22) | (hour < 6)).astype("int8")
    features["is_holiday"] = is_holiday(pickup).astype("int8")

    # Cyclical encoding: 23:00 and 00:00 end up close to each other.
    hour_angle = 2 * np.pi * hour / 24
    weekday_angle = 2 * np.pi * weekday / 7
    features["hour_sin"] = np.sin(hour_angle)
    features["hour_cos"] = np.cos(hour_angle)
    features["dow_sin"] = np.sin(weekday_angle)
    features["dow_cos"] = np.cos(weekday_angle)
    part_of_day = pd.cut(hour, bins=[-1, 5, 11, 16, 21, 23],
                         labels=["Night", "Morning", "Midday", "Evening", "Late evening"])
    features["part_of_day"] = as_category(part_of_day)

    # Spatial features from the official zone lookup.
    features["PU_borough"] = as_category(trips.PULocationID.map(zones.Borough))
    features["DO_borough"] = as_category(trips.DOLocationID.map(zones.Borough))
    features["PU_zone"] = as_category(trips.PULocationID.map(zones.Zone))
    features["DO_zone"] = as_category(trips.DOLocationID.map(zones.Zone))
    same_borough = features.PU_borough.astype(str) == features.DO_borough.astype(str)
    features["same_borough"] = same_borough.astype("int8")
    features["same_zone"] = (trips.PULocationID == trips.DOLocationID).astype("int8")
    features["PU_is_airport"] = trips.PULocationID.isin(config.AIRPORT_ZONES).astype("int8")
    features["DO_is_airport"] = trips.DOLocationID.isin(config.AIRPORT_ZONES).astype("int8")
    route = trips.PULocationID.astype(str) + "_" + trips.DOLocationID.astype(str)
    features["route"] = as_category(route)
    return features


# --------------------------------------------------------------------------- #
# Explainable engineered features
# --------------------------------------------------------------------------- #
def route_encodings(trips, route, borough_pair, hour_of_week, fit, apply):
    """Learn route and hour-of-week statistics on the `fit` rows; apply them to the `apply` rows.

    Returns three arrays for the `apply` rows:
      typical      the route's usual duration in minutes
      familiarity  log(1 + number of past trips on that route)
      slowdown     how much slower than usual trips are at that hour of the week
    """
    fit_trips = trips[fit]
    fit_route = route[fit]

    # Median duration and trip count of every route seen in the fitting rows.
    route_stats = fit_trips.groupby(fit_route).duration.agg(["median", "size"])
    pair_median = fit_trips.groupby(borough_pair[fit]).duration.median()
    overall_median = fit_trips.duration.median()

    # Look the statistics up for the rows to encode.
    apply_route = route[apply]
    n_trips = apply_route.map(route_stats["size"]).fillna(0).to_numpy()
    route_median = apply_route.map(route_stats["median"]).to_numpy()
    pair_fallback = borough_pair[apply].map(pair_median).fillna(overall_median).to_numpy()

    # Rarely seen routes are pulled toward their borough-pair median (10 pseudo-trips).
    weight = n_trips / (n_trips + 10)
    blended = weight * route_median + (1 - weight) * pair_fallback
    typical = np.where(n_trips > 0, blended, pair_fallback)

    # Slowdown: median ratio between a trip's duration and its route's median, per hour of the week.
    fit_route_median = fit_route.map(route_stats["median"])
    ratio = fit_trips.duration / fit_route_median
    slowdown_by_hour = ratio.groupby(hour_of_week[fit]).median()
    slowdown = hour_of_week[apply].map(slowdown_by_hour).fillna(1.0).to_numpy()

    familiarity = np.log1p(n_trips)
    return typical, familiarity, slowdown


MONTH_SLOWDOWN_FOLDS = 5


def slowdown_by_month(trips, route, fit) -> pd.Series:
    """Median ratio between a trip's duration and its route's median, per calendar month."""
    fit_trips = trips[fit]
    fit_route = route[fit]
    route_median = fit_route.map(fit_trips.groupby(fit_route).duration.median())
    ratio = fit_trips.duration / route_median
    return ratio.groupby(fit_trips.month).median()


def month_slowdown(trips, route, fit) -> np.ndarray:
    """How much slower than usual trips are in each calendar month, learned on the `fit` rows.

    Out-of-fold like the route statistics: the fitting rows are split at random into five
    folds and each fold is encoded with the other four, so no trip sees its own duration.
    Every other row is encoded with all fitting rows. A month absent from the fitting rows
    gets 1.0: the model can only use seasons it has seen.
    """
    # Random folds (not months): a month's factor must come from trips of that same month.
    rng = np.random.default_rng(config.SEED)
    fold = rng.integers(0, MONTH_SLOWDOWN_FOLDS, size=len(trips))
    blocks = []
    for k in range(MONTH_SLOWDOWN_FOLDS):
        blocks.append((fit & (fold != k), fit & (fold == k)))
    blocks.append((fit, ~fit))

    slowdown = np.empty(len(trips))
    for fit_rows, apply_rows in blocks:
        by_month = slowdown_by_month(trips, route, fit_rows)
        slowdown[apply_rows] = trips.month[apply_rows].map(by_month).fillna(1.0).to_numpy()
    return slowdown


# The standard features each explainable feature is derived from: it is built only if at
# least one of them survives feature selection.
HOUR_SOURCES = ["pickup_hour", "hour_sin", "hour_cos", "part_of_day"]
WEEKDAY_SOURCES = ["pickup_dayofweek", "dow_sin", "dow_cos"]
EXPLAINABLE_SOURCES = {
    "route_typical_min": ["route", "PULocationID", "DOLocationID", "PU_zone", "DO_zone"],
    "route_familiarity_log": ["route", "PULocationID", "DOLocationID", "PU_zone", "DO_zone"],
    "hour_slowdown": HOUR_SOURCES,  # per hour of the week if weekday information survives, see below
    "month_slowdown": ["pickup_month"],
    "borough_pair": ["PU_borough", "DO_borough", "same_borough"],
    "airport_trip": ["PU_is_airport", "DO_is_airport"],
    "same_zone": ["same_zone"],
    "rate_code": ["RatecodeID"],
    "passenger_count": ["passenger_count"],
    "rush_hour": ["is_rush_hour"],
    "night": ["is_night"],
    "weekend": ["is_weekend"],
    "holiday": ["is_holiday"],
}


def explainable_columns(kept_standard: list[str]) -> list[str]:
    """Explainable features whose information survived feature selection on the standard set.

    The slowdown is per hour of the week only if both hour and weekday information survive;
    with the hour alone it is per hour of the day.
    """
    kept = set(kept_standard)
    columns = [name for name, sources in EXPLAINABLE_SOURCES.items() if kept & set(sources)]
    if "hour_slowdown" in columns and kept & set(WEEKDAY_SOURCES):
        columns[columns.index("hour_slowdown")] = "hour_week_slowdown"
    return columns


def selected_columns() -> dict:
    """Kept standard features and the explainable features built from them.

    Written by scripts/run_feature_selection.py, which must run first.
    """
    path = config.TABLES_DIR / "feature_selection.json"
    return json.loads(path.read_text())


def explainable_features(trips: pd.DataFrame, fit: np.ndarray, columns: list[str] | None = None) -> pd.DataFrame:
    """Features a dispatcher can read, e.g. 'this route usually takes 14 minutes'.

    Route statistics are computed out-of-fold for the `fit` rows (each fitting month is
    encoded with the other fitting months) and from all `fit` rows for every other row,
    so no trip ever sees its own duration.
    """
    pickup = trips.tpep_pickup_datetime
    hour = pickup.dt.hour
    weekday = pickup.dt.dayofweek
    hour_of_week = weekday * 24 + hour
    route = trips.PULocationID.astype(str) + ">" + trips.DOLocationID.astype(str)

    # The slowdown is per hour of the week, or per hour of the day when only that is requested.
    by_hour_of_day = columns is not None and "hour_slowdown" in columns
    time_slot = hour if by_hour_of_day else hour_of_week
    borough_pair = trips.PU_borough + ">" + trips.DO_borough

    # Out-of-fold: each fitting month is encoded with statistics from the other fitting months.
    month = trips.month.to_numpy()
    blocks = []
    for m in np.unique(month[fit]):
        held_out = fit & (month == m)
        blocks.append((fit & ~held_out, held_out))
    # Every other row is encoded with all fitting rows.
    blocks.append((fit, ~fit))

    typical = np.empty(len(trips))
    familiarity = np.empty(len(trips))
    slowdown = np.empty(len(trips))
    for fit_rows, apply_rows in blocks:
        encoded = route_encodings(trips, route, borough_pair, time_slot, fit_rows, apply_rows)
        typical[apply_rows], familiarity[apply_rows], slowdown[apply_rows] = encoded

    # Assemble the 13 features, each with its plain-language meaning.
    is_working_day = weekday < 5
    touches_airport = trips.PULocationID.isin(config.AIRPORT_ZONES) | trips.DOLocationID.isin(config.AIRPORT_ZONES)
    rate_code = trips.RatecodeID.fillna(-1).astype(int)

    features = pd.DataFrame(index=trips.index)
    features["route_typical_min"] = typical          # this route usually takes X minutes
    features["route_familiarity_log"] = familiarity  # how many past trips that estimate rests on
    if by_hour_of_day:
        features["hour_slowdown"] = slowdown         # at this hour of the day, trips take X times the usual
    else:
        features["hour_week_slowdown"] = slowdown    # at this hour of the week, trips take X times the usual
    if columns is None or "month_slowdown" in columns:
        features["month_slowdown"] = month_slowdown(trips, route, fit)  # in this month, trips take X times the usual
    features["borough_pair"] = borough_pair.astype("category")      # e.g. Queens>Manhattan
    features["airport_trip"] = touches_airport.astype("int8")
    features["same_zone"] = (trips.PULocationID == trips.DOLocationID).astype("int8")
    features["rate_code"] = as_category(rate_code)  # e.g. JFK flat fare
    features["passenger_count"] = trips.passenger_count.fillna(-1)
    features["rush_hour"] = (is_working_day & hour.isin([7, 8, 9, 16, 17, 18])).astype("int8")
    features["night"] = ((hour >= 22) | (hour < 6)).astype("int8")
    features["weekend"] = (~is_working_day).astype("int8")
    features["holiday"] = is_holiday(pickup).astype("int8")

    # Only the selected columns, when feature selection has run.
    if columns is not None:
        features = features[columns]
    return features
