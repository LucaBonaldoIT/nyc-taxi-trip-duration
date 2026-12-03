"""Disclosure audits, cross-dataset linkage attacks and privacy-preserving releases.

Quasi-identifiers (QIs) are pickup time and pickup/dropoff place. The sensitive
attributes are the destination (when only the pickup is known) and the tip.
"""

import numpy as np
import pandas as pd

from . import config

# Width in minutes of each time generalisation level.
TIME_LEVELS = {"minute": 1, "hour": 60, "3h": 180, "6h": 360, "day": 1440}


def tip_band(trips: pd.DataFrame) -> pd.Series:
    """Tip as a share of the fare, in four bands."""
    tip_share = trips.tip_amount / trips.fare_amount.clip(lower=1)
    bands = pd.cut(tip_share, bins=[-np.inf, 0, 0.15, 0.25, np.inf], labels=["none", "<15%", "15-25%", ">25%"])
    return bands.astype(str)


# Buckets are counted from a fixed midnight, so they align with clock hours and days.
BUCKET_ORIGIN = pd.Timestamp("2000-01-01")


def time_bucket(pickup: pd.Series, level: str) -> pd.Series:
    """Pickup time generalised to a bucket of TIME_LEVELS[level] minutes (an integer id)."""
    since_origin = pickup - BUCKET_ORIGIN
    minutes = since_origin.dt.total_seconds() // 60
    width = TIME_LEVELS[level]
    return (minutes // width).astype("int64")


# --------------------------------------------------------------------------- #
# Formal criteria: k-anonymity, distinct l-diversity, t-closeness
# --------------------------------------------------------------------------- #
def audit(qi: pd.DataFrame, sensitive: pd.Series, k: int = 5, l: int = 2, t: float = 0.3) -> dict:
    """k-anonymity of the release; l-diversity and t-closeness after suppressing groups smaller than k.

    t-closeness uses the Earth Mover's Distance with equal distance between categories,
    which equals the total variation distance to the whole-release distribution.
    """
    # 1. Rows with identical quasi-identifiers form one group; measure each group's size.
    group = qi.groupby(list(qi.columns), sort=False).ngroup().to_numpy()
    group_size = np.bincount(group)[group]

    result = {
        "groups": int(group.max() + 1),
        "k_min": int(group_size.min()),
        "median_group_size": float(np.median(group_size)),
        "singleton_rows_pct": 100 * float(np.mean(group_size == 1)),
        f"rows_below_k{k}_pct": 100 * float(np.mean(group_size < k)),
    }

    # 2. Suppress groups smaller than k, as a k-anonymous release would.
    kept = group_size >= k
    release = pd.DataFrame({"group": group[kept], "value": sensitive.to_numpy()[kept]})

    # 3. Distribution of the sensitive value inside each remaining group.
    counts = release.groupby(["group", "value"]).size()
    group_total = counts.groupby(level="group").transform("sum")
    share_in_group = counts / group_total
    distinct_values = counts.groupby(level="group").size()

    # 4. t-closeness: total variation distance between each group and the whole release.
    #    Values absent from a group contribute their whole overall share to the distance.
    overall_share = release.value.value_counts(normalize=True)
    values_present = counts.index.get_level_values("value")
    overall_present = pd.Series(overall_share.reindex(values_present).to_numpy(), index=counts.index)
    abs_difference = (share_in_group - overall_present).abs()
    present_difference = abs_difference.groupby(level="group").sum()
    overall_covered = overall_present.groupby(level="group").sum()
    distance = 0.5 * (present_difference + (1 - overall_covered))

    # 5. Share of released rows that sit in a group violating each criterion.
    fails_l = release.group.map(distinct_values < l)
    fails_t = release.group.map(distance > t)
    result[f"rows_failing_distinct_l{l}_pct"] = 100 * float(fails_l.mean())
    result[f"rows_failing_t{t}_closeness_pct"] = 100 * float(fails_t.mean())
    return result


# --------------------------------------------------------------------------- #
# Cross-dataset linkage attacks
# --------------------------------------------------------------------------- #
def sighting_attack(release: pd.DataFrame, victims: np.ndarray, time_width_min: int, space: str,
                    knows_dropoff: bool, window_min: float = 2.0, seed: int = 0) -> dict:
    """Link external sightings (e.g. geotagged photos) of known people to released trips.

    The attacker knows each victim's pickup place, optionally the dropoff place, and the
    pickup time up to +/-window_min minutes. The release publishes the pickup time in
    buckets of time_width_min minutes (0 = exact, as TLC publishes it) and zones or boroughs.
    """
    rng = np.random.default_rng(seed)

    # Pickup time in minutes and the place key the attacker can match on.
    first_day = release.tpep_pickup_datetime.min().normalize()
    minutes = (release.tpep_pickup_datetime - first_day).dt.total_seconds().to_numpy() / 60
    if space == "zone":
        pickup_place, dropoff_place = release.PULocationID.astype(str), release.DOLocationID.astype(str)
    else:
        pickup_place, dropoff_place = release.PU_borough, release.DO_borough
    place = pickup_place + "|" + dropoff_place if knows_dropoff else pickup_place
    place = place.to_numpy()

    # Sort by (place, time) so each place's trips form one contiguous, time-ordered block.
    order = np.lexsort((minutes, place))
    sorted_place = place[order]
    sorted_minutes = minutes[order]
    unique_places, block_start, block_size = np.unique(sorted_place, return_index=True, return_counts=True)
    block_of_place = {p: (s, s + n) for p, s, n in zip(unique_places, block_start, block_size)}

    destination = release.DOLocationID.to_numpy()
    tips = tip_band(release).to_numpy()
    clock_error = rng.uniform(-window_min, window_min, len(victims))

    unique_matches = destination_certain = destination_guessed = tip_certain = 0
    candidates_per_victim = []
    for victim, error in zip(victims, clock_error):
        # Time window the attacker searches, around the (imprecise) sighting time.
        seen_at = minutes[victim] + error
        low, high = seen_at - window_min, seen_at + window_min
        if time_width_min:
            # A released bucket matches if it overlaps the window.
            low = np.floor(low / time_width_min) * time_width_min
            high = (np.floor(high / time_width_min) + 1) * time_width_min - 1e-9

        # Candidate trips: same place, released time inside the window.
        start, end = block_of_place[place[victim]]
        first = start + np.searchsorted(sorted_minutes[start:end], low)
        last = start + np.searchsorted(sorted_minutes[start:end], high, side="right")
        candidates = order[first:last]
        candidates_per_victim.append(len(candidates))

        # What the attacker learns from the candidates.
        unique_matches += len(candidates) == 1
        destinations, counts = np.unique(destination[candidates], return_counts=True)
        most_common = destinations[np.argmax(counts)]
        destination_certain += len(destinations) == 1 and most_common == destination[victim]
        destination_guessed += most_common == destination[victim]
        tip_certain += len(set(tips[candidates])) == 1

    n = len(victims)
    return {
        "median_candidates": float(np.median(candidates_per_victim)),
        "unique_match_pct": 100 * unique_matches / n,
        "destination_certain_pct": 100 * destination_certain / n,
        "destination_best_guess_pct": 100 * destination_guessed / n,
        "tip_band_certain_pct": 100 * tip_certain / n,
    }


def uniquely_linkable_pct(release: pd.DataFrame, join_keys: list[str]) -> float:
    """Share of trips that two releases of the same trips can be joined on uniquely.

    Both releases contain identical values for the join keys, so a trip is linked
    uniquely (and therefore correctly) exactly when its join value occurs once.
    """
    occurrences = release.groupby(join_keys)[join_keys[0]].transform("size")
    return 100 * float((occurrences == 1).mean())


# --------------------------------------------------------------------------- #
# Generalised and suppressed releases (k-anonymity on the training data)
# --------------------------------------------------------------------------- #
def generalise(trips: pd.DataFrame, hours: int | None, space: str) -> pd.DataFrame:
    """Coarsen the quasi-identifiers: pickup time to blocks of `hours`, zones to boroughs."""
    release = trips.copy()

    # Generalise time: round the pickup down to blocks of `hours`.
    if hours:
        release["tpep_pickup_datetime"] = release.tpep_pickup_datetime.dt.floor(f"{hours}h")

    # Generalise space: replace zones with boroughs (codes offset so they never equal a zone ID).
    if space == "borough":
        boroughs = sorted(set(release.PU_borough) | set(release.DO_borough))
        code = {borough: 1000 + i for i, borough in enumerate(boroughs)}
        release["PULocationID"] = release.PU_borough.map(code)
        release["DOLocationID"] = release.DO_borough.map(code)
    return release


def quasi_identifiers(release: pd.DataFrame) -> pd.DataFrame:
    """Attacker B's quasi-identifiers in a generalised release: hour bucket, pickup and dropoff place."""
    return pd.DataFrame({
        "time": time_bucket(release.tpep_pickup_datetime, "hour"),
        "pickup": release.PULocationID.to_numpy(),
        "dropoff": release.DOLocationID.to_numpy(),
    }, index=release.index)


def k_anonymous_in_month(sample: pd.DataFrame, full: pd.DataFrame, hours: int | None, space: str,
                         k: int) -> np.ndarray:
    """Which sampled trips of one month survive suppression of groups smaller than k.

    Group sizes are counted on the COMPLETE month (`full`), not on the sample: on a 10%
    sample every group would look ten times smaller. A group never spans two months
    (its time bucket lies within one day), so each month can be handled on its own.
    """
    # Size of every quasi-identifier group in the complete month.
    full_qi = quasi_identifiers(generalise(full, hours, space))
    group_size = full_qi.groupby(list(full_qi.columns)).size().rename("size")

    # Look the sizes up for the sampled trips of the same month.
    sample_qi = quasi_identifiers(generalise(sample, hours, space))
    sizes = sample_qi.join(group_size, on=list(sample_qi.columns))["size"].fillna(0)
    return (sizes >= k).to_numpy()
