"""Three feature sets, all restricted to information available at pickup.

- raw:          identifiers and the pickup timestamp, optionally parsed into hour/weekday/month.
- standard:     a conventional engineered set (cyclical time, zones, routes, season).
- explainable:  13 features, each with a one-sentence meaning a non-expert can check.

Each set is a scikit-learn transformer, the first step of a model Pipeline. Features learned
from the target are fitted on the training trips only, and stored for new trips.
"""

import json

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer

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
def standard_features(trips: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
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
    return features if columns is None else features[columns]


# --------------------------------------------------------------------------- #
# Explainable engineered features
# --------------------------------------------------------------------------- #
MONTH_SLOWDOWN_FOLDS = 5
SHRINKAGE_TRIPS = 10  # a route's median is trusted as if backed by this many extra borough-pair trips


def route_key(trips: pd.DataFrame) -> pd.Series:
    return trips.PULocationID.astype(str) + ">" + trips.DOLocationID.astype(str)


def borough_pair_key(trips: pd.DataFrame) -> pd.Series:
    return trips.PU_borough + ">" + trips.DO_borough


def time_slot(trips: pd.DataFrame, by_hour_of_day: bool) -> pd.Series:
    """Hour of the week (168 slots), or hour of the day (24) when weekday information is not used."""
    pickup = trips.tpep_pickup_datetime
    if by_hour_of_day:
        return pickup.dt.hour
    return pickup.dt.dayofweek * 24 + pickup.dt.hour


def learn_statistics(trips: pd.DataFrame, duration: pd.Series, by_hour_of_day: bool) -> dict:
    """Route, borough-pair, time-slot and month statistics of the given training trips."""
    route = route_key(trips)

    # Median duration and number of trips of every route seen.
    route_stats = duration.groupby(route).agg(["median", "size"])

    # Slowdowns: median ratio between a trip's duration and its route's median.
    ratio = duration / route.map(route_stats["median"])
    return {
        "route": route_stats,
        "pair_median": duration.groupby(borough_pair_key(trips)).median(),
        "overall_median": duration.median(),
        "slot_slowdown": ratio.groupby(time_slot(trips, by_hour_of_day)).median(),
        "month_slowdown": ratio.groupby(trips.month).median(),
    }


def apply_statistics(trips: pd.DataFrame, statistics: dict, by_hour_of_day: bool) -> pd.DataFrame:
    """Look the learned statistics up for any trips, seen in training or not."""
    route = route_key(trips)
    n_trips = route.map(statistics["route"]["size"]).fillna(0).to_numpy()
    route_median = route.map(statistics["route"]["median"]).to_numpy()
    pair_fallback = borough_pair_key(trips).map(statistics["pair_median"])
    pair_fallback = pair_fallback.fillna(statistics["overall_median"]).to_numpy()

    # Rarely seen routes are pulled toward their borough-pair median; unseen ones take it.
    weight = n_trips / (n_trips + SHRINKAGE_TRIPS)
    blended = weight * route_median + (1 - weight) * pair_fallback
    typical = np.where(n_trips > 0, blended, pair_fallback)

    # Unseen time slots and months get 1.0: no slowdown can be learned for them.
    slot_slowdown = time_slot(trips, by_hour_of_day).map(statistics["slot_slowdown"]).fillna(1.0)
    month_slowdown = trips.month.map(statistics["month_slowdown"]).fillna(1.0)

    encoded = pd.DataFrame(index=trips.index)
    encoded["typical"] = typical
    encoded["familiarity"] = np.log1p(n_trips)
    encoded["slot_slowdown"] = slot_slowdown.to_numpy()
    encoded["month_slowdown"] = month_slowdown.to_numpy()
    return encoded


def month_folds(index: pd.Index) -> np.ndarray:
    """Random fold of each row for the out-of-fold month slowdown.

    The fold is tied to the row's index label, so a trip keeps its fold whichever subset of
    trips is passed (a longer random draw starts with the same values as a shorter one).
    """
    rng = np.random.default_rng(config.SEED)
    labels = index.to_numpy()
    if pd.api.types.is_integer_dtype(labels) and labels.min() >= 0:
        return rng.integers(0, MONTH_SLOWDOWN_FOLDS, size=labels.max() + 1)[labels]
    return rng.integers(0, MONTH_SLOWDOWN_FOLDS, size=len(labels))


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


# --------------------------------------------------------------------------- #
# Feature sets as scikit-learn transformers: the first step of every model Pipeline
# --------------------------------------------------------------------------- #
# LightGBM stores the categories it was trained on and reapplies them when predicting, so
# the stateless sets need no fitting: a FunctionTransformer around the builder is enough.
def raw_transformer(parse_calendar: bool = True) -> FunctionTransformer:
    return FunctionTransformer(raw_features, kw_args={"parse_calendar": parse_calendar})


def standard_transformer(columns: list[str] | None = None) -> FunctionTransformer:
    return FunctionTransformer(standard_features, kw_args={"columns": columns})


class ExplainableFeatures(TransformerMixin, BaseEstimator):
    """Features a dispatcher can read, e.g. 'this route usually takes 14 minutes'.

    fit            learns the route, borough-pair, time and month statistics of the training trips
    transform      looks them up for any trips, so a fitted pipeline can predict new trips
    fit_transform  encodes the training trips out-of-fold, so no trip sees its own duration:
                   route and time statistics of each month come from the other months, the
                   month slowdown of each random fold from the other folds
    columns        the features to return (all 13 by default; a subset after feature selection,
                   where 'hour_slowdown' replaces 'hour_week_slowdown' when weekday is not kept)
    """

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns

    def by_hour_of_day(self) -> bool:
        return self.columns is not None and "hour_slowdown" in self.columns

    def fit(self, X, y):
        duration = pd.Series(np.asarray(y, dtype=float), index=X.index)
        self.statistics_ = learn_statistics(X, duration, self.by_hour_of_day())
        return self

    def transform(self, X):
        encoded = apply_statistics(X, self.statistics_, self.by_hour_of_day())
        return self.assemble(X, encoded)

    def fit_transform(self, X, y=None):
        duration = pd.Series(np.asarray(y, dtype=float), index=X.index)
        hour_of_day = self.by_hour_of_day()
        encoded = pd.DataFrame(index=X.index, columns=["typical", "familiarity", "slot_slowdown", "month_slowdown"],
                               dtype=float)

        # Route and time statistics: each month encoded with the other months.
        month = X.month.to_numpy()
        for m in np.unique(month):
            held_out = month == m
            statistics = learn_statistics(X[~held_out], duration[~held_out], hour_of_day)
            part = apply_statistics(X[held_out], statistics, hour_of_day)
            encoded.loc[held_out, ["typical", "familiarity", "slot_slowdown"]] = part[["typical", "familiarity", "slot_slowdown"]].to_numpy()

        # Month slowdown: a month's factor must come from that month, so folds are random, not months.
        fold = month_folds(X.index)
        for k in range(MONTH_SLOWDOWN_FOLDS):
            held_out = fold == k
            statistics = learn_statistics(X[~held_out], duration[~held_out], hour_of_day)
            encoded.loc[held_out, "month_slowdown"] = apply_statistics(X[held_out], statistics, hour_of_day)["month_slowdown"].to_numpy()

        # Statistics from all training trips, for every later transform.
        self.fit(X, y)
        return self.assemble(X, encoded)

    def assemble(self, trips: pd.DataFrame, encoded: pd.DataFrame) -> pd.DataFrame:
        """The 13 features, each with its plain-language meaning, or the selected subset."""
        pickup = trips.tpep_pickup_datetime
        hour = pickup.dt.hour
        is_working_day = pickup.dt.dayofweek < 5
        touches_airport = trips.PULocationID.isin(config.AIRPORT_ZONES) | trips.DOLocationID.isin(config.AIRPORT_ZONES)
        rate_code = trips.RatecodeID.fillna(-1).astype(int)
        slot_name = "hour_slowdown" if self.by_hour_of_day() else "hour_week_slowdown"

        features = pd.DataFrame(index=trips.index)
        features["route_typical_min"] = encoded.typical                # this route usually takes X minutes
        features["route_familiarity_log"] = encoded.familiarity        # how many past trips that estimate rests on
        features[slot_name] = encoded.slot_slowdown                    # at this hour, trips take X times the usual
        features["month_slowdown"] = encoded.month_slowdown            # in this month, trips take X times the usual
        features["borough_pair"] = borough_pair_key(trips).astype("category")  # e.g. Queens>Manhattan
        features["airport_trip"] = touches_airport.astype("int8")
        features["same_zone"] = (trips.PULocationID == trips.DOLocationID).astype("int8")
        features["rate_code"] = as_category(rate_code)                 # e.g. JFK flat fare
        features["passenger_count"] = trips.passenger_count.fillna(-1)
        features["rush_hour"] = (is_working_day & hour.isin([7, 8, 9, 16, 17, 18])).astype("int8")
        features["night"] = ((hour >= 22) | (hour < 6)).astype("int8")
        features["weekend"] = (~is_working_day).astype("int8")
        features["holiday"] = is_holiday(pickup).astype("int8")

        if self.columns is not None:
            features = features[self.columns]
        return features


# Every feature set compared in the study, by the name used in all tables.
FEATURE_SETS = ["Raw (timestamp as a number)", "Raw + parsed calendar", "Standard engineered",
                "Standard filtered", "Explainable engineered", "Explainable filtered"]


def feature_set(name: str):
    """A fresh, unfitted transformer for one of the FEATURE_SETS."""
    if name == "Raw (timestamp as a number)":
        return raw_transformer(parse_calendar=False)
    if name == "Raw + parsed calendar":
        return raw_transformer(parse_calendar=True)
    if name == "Standard engineered":
        return standard_transformer()
    if name == "Standard filtered":
        return standard_transformer(selected_columns()["standard_kept"])
    if name == "Explainable engineered":
        return ExplainableFeatures()
    if name == "Explainable filtered":
        return ExplainableFeatures(selected_columns()["explainable"])
    raise ValueError(f"Unknown feature set: {name}")
