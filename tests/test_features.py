"""Target statistics are out-of-fold, and a fitted pipeline predicts new trips on its own."""

import joblib
import numpy as np
import pandas as pd

from taxi_duration import modeling
from taxi_duration.features import ExplainableFeatures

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
    before = ExplainableFeatures().fit_transform(trips, trips.duration)

    # Change one trip's duration at a time (others may legitimately use it); its own
    # target features must not move.
    for row in [0, 100, 250, 400]:
        changed = trips.copy()
        changed.loc[row, "duration"] = 119.0
        after = ExplainableFeatures().fit_transform(changed, changed.duration)
        for column in TARGET_FEATURES:
            assert before.at[row, column] == after.at[row, column], (row, column)


def test_new_trips_use_training_statistics_only():
    trips = toy_trips()
    train = trips[trips.month < 3]
    new = trips[trips.month == 3]
    transformer = ExplainableFeatures().fit(train, train.duration)

    # The durations of new trips are unknown at prediction time and must not matter.
    unknown = new.assign(duration=np.nan)
    pd.testing.assert_frame_equal(transformer.transform(new), transformer.transform(unknown))


def test_saved_pipeline_predicts_new_trips(tmp_path):
    trips = toy_trips()
    train = trips[trips.month < 3]
    new = trips[trips.month == 3].drop(columns="duration")

    pipeline = modeling.lgbm_pipeline(ExplainableFeatures(), n_trees=5).fit(train, train.duration)
    joblib.dump(pipeline, tmp_path / "pipeline.joblib")
    reloaded = joblib.load(tmp_path / "pipeline.joblib")

    np.testing.assert_allclose(pipeline.predict(new), reloaded.predict(new))
