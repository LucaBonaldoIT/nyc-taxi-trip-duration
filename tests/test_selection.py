"""Feature selection: shared information and the mapping to explainable features."""

import numpy as np

from taxi_duration.features import explainable_columns
from taxi_duration.selection import shared_information


def test_a_determined_feature_is_fully_redundant():
    # A zone name is a function of the zone ID: all its information is in the ID.
    zone_id = np.array([1, 2, 3, 1, 2, 3, 4, 4])
    zone_name = np.array([0, 1, 1, 0, 1, 1, 2, 2])
    assert shared_information(zone_name, zone_id) == 1.0


def test_independent_features_share_nothing():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 200_000)
    b = rng.integers(0, 4, 200_000)
    assert shared_information(a, b) < 0.01


def test_hour_alone_gives_an_hour_of_day_slowdown():
    assert explainable_columns(["route", "pickup_hour"]) == ["route_typical_min", "route_familiarity_log", "hour_slowdown"]
    with_weekday = explainable_columns(["route", "pickup_hour", "pickup_dayofweek"])
    assert "hour_week_slowdown" in with_weekday and "hour_slowdown" not in with_weekday
