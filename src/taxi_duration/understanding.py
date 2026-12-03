"""CRISP-DM data understanding and data preparation diagnostics.

Everything here describes the data; nothing is learned for the models.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from . import config
from .data import reversal_records

# Attribute type (nominal / ordinal / interval / ratio) and role in this project.
# "post-trip" fields are only known once the trip has ended and are never predictors.
ATTRIBUTES = {
    "VendorID": ("nominal", "predictor"),
    "tpep_pickup_datetime": ("interval", "predictor, quasi-identifier"),
    "tpep_dropoff_datetime": ("interval", "post-trip (defines the target)"),
    "passenger_count": ("ratio (discrete)", "predictor"),
    "trip_distance": ("ratio", "post-trip"),
    "RatecodeID": ("nominal", "predictor"),
    "store_and_fwd_flag": ("nominal (binary)", "predictor"),
    "PULocationID": ("nominal", "predictor, quasi-identifier"),
    "DOLocationID": ("nominal", "predictor, quasi-identifier"),
    "payment_type": ("nominal", "post-trip"),
    "fare_amount": ("ratio", "post-trip, join key in linkage attack"),
    "extra": ("ratio", "post-trip"),
    "mta_tax": ("ratio", "post-trip"),
    "tip_amount": ("ratio", "post-trip, sensitive"),
    "tolls_amount": ("ratio", "post-trip"),
    "improvement_surcharge": ("ratio", "post-trip"),
    "total_amount": ("ratio", "post-trip"),
    "congestion_surcharge": ("ratio", "post-trip"),
    "Airport_fee": ("ratio", "post-trip"),
    "duration": ("ratio", "target (derived)"),
}
NUMERIC = ["duration", "trip_distance", "passenger_count", "fare_amount", "tip_amount", "total_amount"]
CATEGORICAL = ["VendorID", "RatecodeID", "store_and_fwd_flag", "PULocationID", "DOLocationID", "payment_type"]


def attribute_catalog(src: pd.DataFrame) -> pd.DataFrame:
    """One row per attribute: type, role, storage type, distinct values, missing values."""
    rows = []
    for column, (kind, role) in ATTRIBUTES.items():
        values = src[column]
        rows.append({
            "attribute": column,
            "type": kind,
            "role": role,
            "dtype": str(values.dtype),
            "distinct": int(values.nunique()),
            "missing": int(values.isna().sum()),
            "missing_pct": 100 * float(values.isna().mean()),
        })
    return pd.DataFrame(rows)


def univariate_numeric(frame: pd.DataFrame, population: str) -> pd.DataFrame:
    """Location, dispersion and shape of each numeric attribute."""
    rows = []
    for column in NUMERIC:
        values = frame[column].dropna()
        q = values.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
        rows.append({
            "population": population, "attribute": column, "count": len(values),
            "mean": values.mean(), "std": values.std(), "min": values.min(),
            "p01": q[0.01], "q1": q[0.25], "median": q[0.5], "q3": q[0.75], "p99": q[0.99],
            "max": values.max(),
            "skewness": values.skew(),         # asymmetry: > 0 means a long right tail
            "excess_kurtosis": values.kurt(),  # tail weight: 0 for a normal distribution
        })
    return pd.DataFrame(rows)


def univariate_categorical(src: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """Cardinality, mode and most frequent values of each nominal attribute."""
    rows = []
    for column in CATEGORICAL:
        share = src[column].value_counts(normalize=True, dropna=False)
        top_values = [f"{value}: {100 * fraction:.1f}%" for value, fraction in share.head(top).items()]
        rows.append({
            "attribute": column,
            "cardinality": int(src[column].nunique()),
            "mode": share.index[0],
            "mode_share_pct": 100 * share.iloc[0],
            f"top{top}": "; ".join(top_values),
            "missing_pct": 100 * float(src[column].isna().mean()),
        })
    return pd.DataFrame(rows)


def quality_checks(src: pd.DataFrame, year: int, month: int) -> pd.DataFrame:
    """Data-quality issues of one monthly file, grouped by quality dimension (counts can be summed)."""
    pickup = src.tpep_pickup_datetime
    outside_month = (pickup.dt.year != year) | (pickup.dt.month != month)
    missing_block = "passenger_count, RatecodeID, store_and_fwd_flag, congestion_surcharge, Airport_fee missing together"

    checks = [
        ("completeness", missing_block, src.passenger_count.isna()),
        ("consistency", "dropoff not after pickup", src.duration <= 0),
        ("uniqueness", "exact duplicate rows", src.duplicated()),
        ("uniqueness", "reversal records duplicating a charged trip", reversal_records(src)),
        ("timeliness", "pickup outside the file's month", outside_month),
        ("semantic validity", "zero trip distance", src.trip_distance == 0),
        ("semantic validity", "negative fare amount", src.fare_amount < 0),
        ("semantic validity", "zero passengers", src.passenger_count == 0),
        ("semantic validity", "rate code 99 (unknown)", src.RatecodeID == 99),
        ("accuracy (plausibility)", "duration over 120 minutes", src.duration > 120),
        ("accuracy (plausibility)", "distance over 100 miles", src.trip_distance > 100),
    ]

    rows = []
    for dimension, check, affected in checks:
        rows.append({"dimension": dimension, "check": check, "rows": int(affected.sum()), "total": len(src)})
    return pd.DataFrame(rows)


def missingness_profile(src: pd.DataFrame) -> pd.DataFrame:
    """Missing rate by vendor and payment type.

    If the rate depends on an observed attribute, values are missing at random (MAR),
    not completely at random (MCAR).
    """
    is_missing = src.passenger_count.isna()
    rows = []
    for column in ["VendorID", "payment_type"]:
        missing_per_value = is_missing.groupby(src[column]).agg(["size", "sum"])
        for value, (trips, missing) in missing_per_value.iterrows():
            rows.append({"by": column, "value": value, "trips": int(trips), "missing": int(missing)})
    return pd.DataFrame(rows)


def preparation_filters(src: pd.DataFrame, filters: dict[str, pd.Series]) -> pd.DataFrame:
    """Rows removed by each inclusion rule, applied in order (counts can be summed over months)."""
    keep = pd.Series(True, index=src.index)
    rows = [{"step": "published file", "removed": 0, "remaining": len(src)}]

    for name, rule in filters.items():
        # Count only the rows this rule removes on top of the previous ones.
        removed = int((keep & ~rule).sum())
        keep = keep & rule
        rows.append({"step": name, "removed": removed, "remaining": int(keep.sum())})
    return pd.DataFrame(rows)


def bivariate_with_target(trips: pd.DataFrame, sample: int = 200_000) -> pd.DataFrame:
    """Association of each attribute with duration, on a random sample of scoped trips.

    pearson             linear association, sensitive to outliers (numeric attributes only)
    spearman            monotone association, rank-based (numeric attributes only)
    mutual_information  any association, also non-linear and categorical (nats)
    """
    s = trips.sample(min(sample, len(trips)), random_state=config.SEED)
    pickup = s.tpep_pickup_datetime

    # name: (values, is_discrete, is_numeric)
    candidates = {
        "trip_distance": (s.trip_distance, False, True),
        "fare_amount": (s.fare_amount, False, True),
        "passenger_count": (s.passenger_count.fillna(-1), True, True),
        "pickup_hour": (pickup.dt.hour, True, False),
        "pickup_dayofweek": (pickup.dt.dayofweek, True, False),
        "PULocationID": (s.PULocationID, True, False),
        "DOLocationID": (s.DOLocationID, True, False),
        "VendorID": (s.VendorID, True, False),
        "RatecodeID": (s.RatecodeID.fillna(-1), True, False),
    }
    columns = [values.to_numpy(dtype=float) for values, _, _ in candidates.values()]
    discrete = [is_discrete for _, is_discrete, _ in candidates.values()]
    x = np.column_stack(columns)
    mutual_information = mutual_info_regression(x, s.duration, discrete_features=discrete,
                                                random_state=config.SEED)

    rows = []
    for (name, (values, _, is_numeric)), information in zip(candidates.items(), mutual_information):
        role = ATTRIBUTES.get(name, ("", "predictor"))[1]
        pearson = values.corr(s.duration) if is_numeric else np.nan
        spearman = values.corr(s.duration, method="spearman") if is_numeric else np.nan
        rows.append({"attribute": name, "role": role, "pearson": pearson, "spearman": spearman,
                     "mutual_information": float(information)})

    table = pd.DataFrame(rows)
    return table.sort_values("mutual_information", ascending=False)


# Official labels from the TLC data dictionary, used in the figures.
RATE_CODE_LABELS = {1: "Standard", 2: "JFK", 3: "Newark", 4: "Nassau/Westchester",
                    5: "Negotiated", 6: "Group ride", 99: "Unknown"}
PAYMENT_LABELS = {0: "Flex Fare", 1: "Credit card", 2: "Cash", 3: "No charge", 4: "Dispute",
                  5: "Unknown", 6: "Voided"}

# Numeric attributes shown in the correlation matrix (post-trip fields included on purpose:
# the goal is to understand the data, not to build model inputs).
CORRELATION_COLUMNS = ["duration", "trip_distance", "fare_amount", "tip_amount", "tolls_amount",
                       "passenger_count", "total_amount"]


def population_stability_index(reference: pd.Series, current: pd.Series) -> float:
    """PSI between two categorical distributions: sum of (c - r) * ln(c / r) over the categories."""
    r = reference.value_counts(normalize=True)
    c = current.value_counts(normalize=True)
    categories = r.index.union(c.index)
    r = r.reindex(categories, fill_value=0).clip(lower=1e-4)  # avoid log(0) for empty categories
    c = c.reindex(categories, fill_value=0).clip(lower=1e-4)
    return float(((c - r) * np.log(c / r)).sum())


def shift_diagnostics(trips: pd.DataFrame, train_year: int, test_year: int, top_routes: int = 200) -> pd.DataFrame:
    """For each month, compare the test year with the same month of the training year.

    covariate shift  did the inputs change? PSI of the route mix and of distance bands, share of
                     trips involving the outer boroughs, median distance
    concept drift    did the input -> duration relation change? median duration of the SAME route
                     in the same month (routes with at least 30 trips in both years)
    """
    route = trips.PULocationID.astype(str) + ">" + trips.DOLocationID.astype(str)
    frequent = route.value_counts().index[:top_routes]
    route_band = route.where(route.isin(frequent), "other")
    distance_band = pd.cut(trips.trip_distance, [0, 1, 2, 3, 5, 10, 20, 100]).astype(str)
    outside_manhattan = (trips.PU_borough != "Manhattan") | (trips.DO_borough != "Manhattan")

    rows = []
    for month in sorted(trips.month.unique()):
        before = ((trips.year == train_year) & (trips.month == month)).to_numpy()
        after = ((trips.year == test_year) & (trips.month == month)).to_numpy()

        # Concept drift: duration of the same route, before and after (weighted by current trips).
        medians_before = trips[before].groupby(route[before]).duration.agg(["median", "size"])
        medians_after = trips[after].groupby(route[after]).duration.agg(["median", "size"])
        both = medians_before.join(medians_after, lsuffix="_before", rsuffix="_after")
        both = both[(both.size_before >= 30) & (both.size_after >= 30)]
        same_route_ratio = np.average(both.median_after / both.median_before, weights=both.size_after)

        rows.append({
            "month": month,
            "median_duration_change_pct": 100 * (trips.duration[after].median() / trips.duration[before].median() - 1),
            "same_route_duration_change_pct": 100 * (same_route_ratio - 1),
            "psi_routes": population_stability_index(route_band[before], route_band[after]),
            "psi_distance": population_stability_index(distance_band[before], distance_band[after]),
            "outside_manhattan_before_pct": 100 * float(outside_manhattan[before].mean()),
            "outside_manhattan_after_pct": 100 * float(outside_manhattan[after].mean()),
            "median_distance_before": float(trips.trip_distance[before].median()),
            "median_distance_after": float(trips.trip_distance[after].median()),
        })
    return pd.DataFrame(rows)


def route_cardinality(trips_per_route: pd.Series, sample: pd.DataFrame) -> pd.DataFrame:
    """How concentrated routes are in the complete year, and which ones the sample misses."""
    counts = trips_per_route.sort_values(ascending=False)
    cumulative_share = counts.cumsum() / counts.sum()
    routes_for_80pct = int((cumulative_share < 0.8).sum() + 1)
    rare = counts[counts <= 10]

    sample_routes = set(sample.PULocationID.astype(str) + ">" + sample.DOLocationID.astype(str))
    missing = counts[~counts.index.isin(sample_routes)]

    return pd.DataFrame([{
        "routes": len(counts),
        "routes_for_80pct_of_trips": routes_for_80pct,
        "routes_with_at_most_10_trips": len(rare),
        "routes_in_sample": len(sample_routes),
        "routes_missing_from_sample": len(missing),
        "trips_on_missing_routes_pct": 100 * missing.sum() / counts.sum(),
        "median_trips_per_missing_route": float(missing.median()),
    }])
