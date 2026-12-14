"""Privacy: disclosure risk of the published format and the utility cost of protecting it.

Risk is measured on complete, unsampled published data (one month of the test year, and one
week of it for the linkage attacks). Defences are applied to the training year and evaluated
on the test year.

Outputs (artifacts/tables/):
  privacy_audit.csv              k-anonymity, l-diversity, t-closeness under different generalisations
  privacy_sighting_attack.csv    linkage with an external dataset of sightings
  privacy_release_join.csv       linkage between two releases of the same trips
  privacy_k_anonymity.csv        model utility and explanation concentration when trained on k-anonymous data
  privacy_k_anonymity_shap.csv   share of SHAP attribution per feature for each k-anonymous release
  privacy_unique_by_zone.csv     share of card trips unique for the tip attack, by pickup zone
and artifacts/figures/error_risk_maps.pdf, shap_under_protection.pdf
  privacy_dp.csv                 differentially private log-linear model vs. epsilon
"""

import numpy as np
import pandas as pd
from diffprivlib.models import LinearRegression as DPLinearRegression
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression

from taxi_duration import config, features, modeling, plots, privacy
from taxi_duration import explainability as xai
from taxi_duration.artifacts import save_table
from taxi_duration.data import add_context, final_masks, load_release, load_trips, load_zone_shapes, scoped_month

VICTIMS = 3_000
SHAP_SAMPLE = 5_000  # test trips on which each protected model is explained
EPSILONS = [0.01, 0.1, 1.0, 10.0]
DP_SEEDS = 3

# k-anonymous training data: (name, time generalisation in hours, space, k)
K_ANONYMOUS_RELEASES = [
    ("Hour, zone, k=5", None, "zone", 5),
    ("3 hours, zone, k=5", 3, "zone", 5),
    ("6 hours, zone, k=10", 6, "zone", 10),
    ("3 hours, borough, k=5", 3, "borough", 5),
]


def disclosure_audit(release: pd.DataFrame) -> pd.DataFrame:
    """k/l/t criteria for attackers A and B, under several time and space generalisations."""
    card = (release.payment_type == 1).to_numpy()  # tips are only recorded for card payments
    tips = privacy.tip_band(release)
    destination = release.DOLocationID
    places = {
        "zone": (release.PULocationID, release.DOLocationID),
        "borough": (release.PU_borough, release.DO_borough),
    }

    rows = []
    for level in ["minute", "hour", "3h", "6h"]:
        time = privacy.time_bucket(release.tpep_pickup_datetime, level)
        for space, (pickup_place, dropoff_place) in places.items():
            # Attacker A saw the pickup; the sensitive attribute is where the person went.
            qi = pd.DataFrame({"time": time, "pickup": pickup_place})
            rows.append({"attacker": "A", "sensitive": "destination zone", "time": level, "space": space,
                         **privacy.audit(qi, destination)})

            # Attacker B saw pickup and dropoff; the sensitive attribute is the tip band.
            qi = pd.DataFrame({"time": time, "pickup": pickup_place, "dropoff": dropoff_place})
            rows.append({"attacker": "B", "sensitive": "tip band (card)", "time": level, "space": space,
                         **privacy.audit(qi[card], tips[card])})
    return pd.DataFrame(rows)


def sighting_attacks(week: pd.DataFrame) -> pd.DataFrame:
    """External sightings of 3,000 card-paying passengers, matched against one published week."""
    rng = np.random.default_rng(config.SEED)
    card_trips = np.flatnonzero(week.payment_type == 1)
    victims = rng.choice(card_trips, VICTIMS, replace=False)

    # Release formats: (time bucket in minutes, spatial detail). 0 = exact time as published.
    formats = {
        "Published TLC format (seconds), zone": (0, "zone"),
        "Hour, zone": (60, "zone"),
        "3 hours, zone": (180, "zone"),
        "3 hours, borough": (180, "borough"),
        "Day, borough": (1440, "borough"),
    }

    rows = []
    for attacker, knows_dropoff in [("A", False), ("B", True)]:
        for name, (width, space) in formats.items():
            result = privacy.sighting_attack(week, victims, width, space, knows_dropoff)
            rows.append({"attacker": attacker, "release": name, **result})

    # Base rate for attacker A: best destination guess from the pickup zone, without any release.
    most_common_destination = week.groupby("PULocationID").DOLocationID.agg(lambda d: d.value_counts().index[0])
    guessed = week.PULocationID.iloc[victims].map(most_common_destination).to_numpy()
    actual = week.DOLocationID.iloc[victims].to_numpy()
    rows.append({"attacker": "A", "release": "No release (base rate)",
                 "destination_best_guess_pct": 100 * float(np.mean(guessed == actual))})
    return pd.DataFrame(rows)


def release_join(week: pd.DataFrame) -> pd.DataFrame:
    """Two releases of the same trips joined on attributes nobody declared as quasi-identifiers."""
    exact = week.copy()
    exact["fare_amount"] = exact.fare_amount.round(2)

    # Defence: round fare to $5 and distance to 1 mile in both releases.
    rounded = week.copy()
    rounded["fare_amount"] = (rounded.fare_amount / 5).round() * 5
    rounded["trip_distance"] = rounded.trip_distance.round()

    joins = [
        ("exact fare + distance", exact, ["fare_amount", "trip_distance"]),
        ("exact fare + distance + tip", exact, ["fare_amount", "trip_distance", "tip_amount"]),
        ("fare to $5 + distance to 1 mi", rounded, ["fare_amount", "trip_distance"]),
    ]
    rows = []
    for label, data, keys in joins:
        rows.append({"join_on": label, "linked_pct": privacy.uniquely_linkable_pct(data, keys)})
    return pd.DataFrame(rows)


def k_anonymity_utility(trips: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train the explainable model on k-anonymous training data; score and explain it on the test year.

    Returns the utility of each release and the SHAP share of every feature under each release:
    protection changes not only accuracy but also what the explanation says.
    """
    y = trips.duration.to_numpy()
    masks = final_masks(trips)
    train, test = masks["fit"], masks["test"]
    touches_airport = (trips.PULocationID.isin(config.AIRPORT_ZONES) | trips.DOLocationID.isin(config.AIRPORT_ZONES)).to_numpy()
    summary = pd.read_csv(config.TABLES_DIR / "feature_engineering.csv")
    n_trees = int(summary.loc[summary.features == "Explainable engineered", "trees"].iloc[0])

    # 1. Which sampled training trips survive suppression, counted on the complete months.
    kept = {name: np.zeros(len(trips), dtype=bool) for name, *_ in K_ANONYMOUS_RELEASES}
    train_month = trips.month.where(train)
    for month in config.MONTHS:
        full = add_context(scoped_month(config.TRAIN_YEAR, month))
        in_month = (train_month == month).to_numpy()
        for name, hours, space, k in K_ANONYMOUS_RELEASES:
            kept[name][in_month] = privacy.k_anonymous_in_month(trips[in_month], full, hours, space, k)
        print(f"k-anonymity group sizes counted for {config.TRAIN_YEAR}-{month:02d}", flush=True)

    # 2. Train on the generalised, suppressed data; features are recomputed from the release.
    releases = [("Raw", None, "zone", 1, train)]
    for name, hours, space, k in K_ANONYMOUS_RELEASES:
        releases.append((name, hours, space, k, train & kept[name]))

    # The same random test trips explain every protected model.
    rng = np.random.default_rng(config.SEED)
    shap_rows = rng.choice(np.flatnonzero(test), SHAP_SAMPLE, replace=False)

    rows, shap_table = [], []
    for name, hours, space, k, retained in releases:
        # The explainable pipeline, refitted on the generalised and suppressed training trips.
        release = privacy.generalise(trips, hours, space)
        pipeline = modeling.lgbm_pipeline(features.feature_set("Explainable engineered"), n_trees=n_trees)
        pipeline.fit(release[retained], y[retained])
        prediction = pipeline.predict(release[test])

        # Explanation of the protected model: share of attribution per feature.
        x_shap = pipeline.named_steps["features"].transform(release.iloc[shap_rows])
        shap = xai.mean_abs_shap(pipeline.named_steps["model"], x_shap)
        share = (shap / shap.sum()).sort_values(ascending=False)
        features_for_80pct = int((share.cumsum() < 0.8).sum() + 1)
        for feature, value in share.items():
            shap_table.append({"release": name, "feature": feature, "shap_share": value})

        rows.append({
            "release": name,
            "k": k,
            "train_retained_pct": 100 * retained.sum() / train.sum(),
            "airport_train_retained_pct": 100 * retained[train & touches_airport].mean(),
            **modeling.regression_metrics(y[test], prediction),
            "features_for_80pct_of_SHAP": features_for_80pct,
            "top_feature": share.index[0],
            "top_feature_share": share.iloc[0],
        })
        print(rows[-1], flush=True)
    return pd.DataFrame(rows), pd.DataFrame(shap_table)


def differential_privacy(trips: pd.DataFrame) -> pd.DataFrame:
    """Glass-box log-linear models trained with diffprivlib at several privacy budgets.

    Two glass boxes: on all explainable features, and on the filtered ones (fewer coefficients
    need less noise). Each private regression fits log(duration) like the ordinary glass box;
    the feature step is fitted once per glass box and shared by all its models. Caveat: the
    route, hour and month statistics feeding the models are not computed under DP.
    """
    y = trips.duration.to_numpy()
    masks = final_masks(trips)
    train, test = masks["fit"], masks["test"]
    log_duration_bounds = (0.0, np.log(config.MAX_DURATION_MIN))

    rows = []
    for inputs, name in [("all explainable", "Explainable engineered"), ("filtered", "Explainable filtered")]:
        feature_step = features.feature_set(name)
        design_train = modeling.log_linear_design(feature_step.fit_transform(trips[train], y[train]))
        design_test = modeling.log_linear_design(feature_step.transform(trips[test]))
        coefficients = design_train.shape[1]

        # DP needs public bounds on every input and on the target (log minutes).
        lower, upper = modeling.log_linear_bounds(design_train)

        # Non-private reference, then private ones, all on log(duration) with minutes out.
        models = [("Ordinary least squares", np.nan, np.nan, LinearRegression(), np.exp)]
        for epsilon in EPSILONS:
            for seed in range(DP_SEEDS):
                private = DPLinearRegression(epsilon=epsilon, bounds_X=(lower, upper), bounds_y=log_duration_bounds,
                                             random_state=seed)
                models.append(("DP linear regression", epsilon, seed, private, modeling.exp_clipped))

        for label, epsilon, seed, regressor, to_minutes in models:
            model = TransformedTargetRegressor(regressor=regressor, func=np.log, inverse_func=to_minutes,
                                               check_inverse=False)
            model.fit(design_train, y[train])
            rows.append({"inputs": inputs, "coefficients": coefficients, "model": label, "epsilon": epsilon,
                         "seed": seed, **modeling.regression_metrics(y[test], model.predict(design_test))})
    return pd.DataFrame(rows)


def uniqueness_by_zone(release: pd.DataFrame) -> pd.DataFrame:
    """Share of card trips that are unique for the tip attack at hourly detail, by pickup zone."""
    card = release[release.payment_type == 1]
    hour = card.tpep_pickup_datetime.dt.floor("h")

    # Size of each group of trips sharing hour, pickup zone and dropoff zone.
    group_size = card.groupby([hour, card.PULocationID, card.DOLocationID]).PULocationID.transform("size")
    is_unique = (group_size == 1).rename("unique")

    table = is_unique.groupby(card.PULocationID).agg(trips="size", unique_pct="mean")
    table["unique_pct"] = 100 * table.unique_pct
    return table.reset_index()


def main() -> None:
    # Risk: complete published data of the test year.
    release = load_release()
    week_start, week_end = config.RELEASE_WEEK
    in_week = release.tpep_pickup_datetime.between(week_start, week_end)
    week = release[in_week].reset_index(drop=True)
    print(f"Release month: {len(release):,} trips; attack week: {len(week):,} trips", flush=True)

    save_table("privacy_audit", disclosure_audit(release))
    save_table("privacy_sighting_attack", sighting_attacks(week))
    save_table("privacy_release_join", release_join(week))

    # Where passengers are exposed, mapped next to where the model is weak (run_explainability.py).
    unique_by_zone = uniqueness_by_zone(release)
    save_table("privacy_unique_by_zone", unique_by_zone)
    errors_by_zone = pd.read_csv(config.TABLES_DIR / "explainability_errors_by_zone.csv")
    plots.error_risk_maps(errors_by_zone, unique_by_zone, load_zone_shapes())

    # Cost of protection: training year -> test year.
    trips = load_trips()
    utility, explanations = k_anonymity_utility(trips)
    save_table("privacy_k_anonymity", utility)
    save_table("privacy_k_anonymity_shap", explanations)
    plots.shap_under_protection(explanations)
    save_table("privacy_dp", differential_privacy(trips))


if __name__ == "__main__":
    main()
