"""Reversal records: a negative-fare record mirroring a charged trip is the same trip twice."""

import pandas as pd

from taxi_duration.data import reversal_records


def trip(pickup, dropoff, pu, do, fare):
    return {"tpep_pickup_datetime": pd.Timestamp(pickup), "tpep_dropoff_datetime": pd.Timestamp(dropoff),
            "PULocationID": pu, "DOLocationID": do, "fare_amount": fare}


def test_mirror_of_a_charged_trip_is_a_reversal():
    src = pd.DataFrame([
        trip("2024-01-01 10:00", "2024-01-01 10:12", 161, 236, 14.2),
        trip("2024-01-01 10:00", "2024-01-01 10:12", 161, 236, -14.2),
    ])
    assert reversal_records(src).tolist() == [False, True]


def test_negative_fare_without_a_matching_trip_is_kept():
    # Different fare, and a different dropoff time: neither mirrors the charged trip.
    src = pd.DataFrame([
        trip("2024-01-01 10:00", "2024-01-01 10:12", 161, 236, 14.2),
        trip("2024-01-01 10:00", "2024-01-01 10:12", 161, 236, -9.3),
        trip("2024-01-01 10:00", "2024-01-01 10:15", 161, 236, -14.2),
    ])
    assert not reversal_records(src).any()
