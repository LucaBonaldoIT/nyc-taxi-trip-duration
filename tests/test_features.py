"""Target statistics are out-of-fold: no trip's own duration enters its own features."""

import numpy as np
import pandas as pd

from taxi_duration.features import explainable_features

TARGET_FEATURES = ["route_typical_min", "route_familiarity_log", "hour_week_slowdown", "month_slowdown"]


def toy_trips(n=600, seed=0):
    """Trips on a few routes over three months, with the columns the features need."""
    rng = np.random.default_rng(seed)
    pickup = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 90 * 24 * 60, n), unit="min")
    trips = pd.DataFrame({
        "tpep_pickup_datetime": pickup,
        "PULocationID": rng.choice([161, 162, 132], n),
        "DOLocationID": rng.choice([236, 237], n),
        "RatecodeID": 1.0,
        "passenger_count": 1.0,
        "duration": rng.uniform(5, 40, n),
    })
    trips["month"] = trips.tpep_pickup_datetime.dt.month
    trips["PU_borough"] = np.where(trips.PULocationID == 132, "Queens", "Manhattan")
    trips["DO_borough"] = "Manhattan"
    return trips


def test_no_trip_sees_its_own_duration():
    trips = toy_trips()
    fit = np.ones(len(trips), dtype=bool)
    before = explainable_features(trips, fit)

    # Change one trip's duration at a time (others may legitimately use it); its own
    # target features must not move.
    for row in [0, 100, 250, 400]:
        changed = trips.copy()
        changed.loc[row, "duration"] = 119.0
        after = explainable_features(changed, fit)
        for column in TARGET_FEATURES:
            assert before.at[row, column] == after.at[row, column], (row, column)


def test_rows_outside_fit_use_fit_statistics_only():
    trips = toy_trips()
    fit = (trips.month < 3).to_numpy()
    before = explainable_features(trips, fit)

    # Durations of rows outside `fit` must not affect any feature.
    changed = trips.copy()
    changed.loc[~fit, "duration"] = 119.0
    after = explainable_features(changed, fit)

    for column in TARGET_FEATURES:
        np.testing.assert_allclose(before[column], after[column])
