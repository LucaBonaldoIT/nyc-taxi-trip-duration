"""Explainability: do explainable features give more concentrated, faithful and stable explanations?

Explanations are computed for the final models (trained on the training year) on trips of
the test year.

Outputs (artifacts/tables/):
  explainability_global.csv     mean |SHAP|, its spread across seeds and permutation importance per feature
  explainability_summary.json   concentration / agreement / stability, local cases, glass-box coefficients
  explainability_errors.csv     test MAE by route familiarity
  explainability_errors_by_zone.csv  test MAE by pickup zone, for the error map
  explainability_groups.csv     SHAP and permutation importance per feature group (where, time, season, ...)
and artifacts/figures/shap_shares.pdf

Reuses the models cached by run_feature_engineering.py when available.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from taxi_duration import config, features, modeling, plots
from taxi_duration import explainability as xai
from taxi_duration.artifacts import save_json, save_table
from taxi_duration.data import final_masks, load_trips

SHAP_SAMPLE = 5_000
PERMUTATION_SAMPLE = 40_000
STABILITY_SEEDS = [config.SEED + i for i in range(5)]  # the first one is the model explained


def typical_trip(group: pd.DataFrame):
    """A trip whose duration is closest to the group's median (not a cherry-picked extreme).

    Many trips tie at the median; one is drawn at random (fixed seed), otherwise the first
    in file order, always from January, would be chosen.
    """
    distance_to_median = (group.duration - group.duration.median()).abs()
    closest = group[distance_to_median == distance_to_median.min()]
    return closest.sample(1, random_state=config.SEED).index[0]


def main() -> None:
    trips = load_trips()
    masks = final_masks(trips)
    fit, holdout, test = masks["fit"], masks["holdout"], masks["test"]
    y = trips.duration.to_numpy()

    # Random test trips used for SHAP and for permutation importance.
    rng = np.random.default_rng(config.SEED)
    test_rows = np.flatnonzero(test)
    shap_rows = rng.choice(test_rows, SHAP_SAMPLE, replace=False)
    permutation_rows = rng.choice(test_rows, PERMUTATION_SAMPLE, replace=False)

    explained_sets = ["Standard engineered", "Explainable engineered", "Explainable filtered"]

    # ---- Global explanations and their quality ------------------------------------------
    global_rows, group_rows = [], []
    quality = {}
    pipelines = {}
    for name in explained_sets:
        # The same pipeline trained with several seeds; the first is cached by run_feature_engineering.py.
        seed_pipelines = [modeling.cached_pipeline(name, features.feature_set(name), trips, y, fit, holdout, seed=seed)
                          for seed in STABILITY_SEEDS]
        pipeline = pipelines[name] = seed_pipelines[0]
        model = pipeline.named_steps["model"]

        # SHAP and permutation work on the model's inputs: the test trips through the feature step.
        x_shap = pipeline.named_steps["features"].transform(trips.iloc[shap_rows])
        x_permutation = pipeline.named_steps["features"].transform(trips.iloc[permutation_rows])
        y_permutation = y[permutation_rows]

        shap_by_seed = [xai.mean_abs_shap(p.named_steps["model"], x_shap) for p in seed_pipelines]
        shap = shap_by_seed[0]
        shap_spread = pd.concat(shap_by_seed, axis=1).std(axis=1)
        permutation = xai.permutation_mae_increase(model, x_permutation, y_permutation)
        quality[name] = xai.explanation_quality(shap_by_seed, permutation)

        # The same comparison on feature groups: equal length across sets, redundancy removed.
        group_shap = xai.grouped_shap(model, x_shap)
        group_permutation = xai.grouped_permutation(model, x_permutation, y_permutation)
        quality[name]["spearman_SHAP_vs_permutation_grouped"] = float(spearmanr(group_shap, group_permutation).statistic)
        quality[name]["top_group_agrees"] = bool(group_shap.idxmax() == group_permutation.idxmax())
        for group in group_shap.index:
            group_rows.append({"feature_set": name, "group": group,
                               "shap_share": group_shap[group] / group_shap.sum(),
                               "permutation_mae_increase_min": group_permutation[group]})
        print(name, quality[name], flush=True)

        for feature in x_shap.columns:
            global_rows.append({
                "feature_set": name,
                "feature": feature,
                "mean_abs_shap_min": shap[feature],
                "shap_share": shap[feature] / shap.sum(),
                "mean_abs_shap_std_across_seeds_min": shap_spread[feature],
                "permutation_mae_increase_min": permutation[feature],
            })

    # ---- Local explanations for predefined case types (explainable model) ---------------
    pipeline = pipelines["Explainable engineered"]
    model = pipeline.named_steps["model"]
    test_trips = trips[test].copy()
    test_trips["prediction"] = pipeline.predict(test_trips)
    test_trips["abs_error"] = (test_trips.prediction - test_trips.duration).abs()

    x_test = pipeline.named_steps["features"].transform(test_trips)
    weekday = test_trips.tpep_pickup_datetime.dt.dayofweek < 5
    jfk_to_manhattan = (test_trips.PULocationID == 132) & (test_trips.DO_borough == "Manhattan") & weekday
    # Case types are defined on the trips, not on features (selection may have removed the flags).
    pickup = test_trips.tpep_pickup_datetime
    hour = pickup.dt.hour
    in_manhattan = (test_trips.PU_borough == "Manhattan") & (test_trips.DO_borough == "Manhattan")
    rush_hour = weekday & hour.isin([7, 8, 9, 16, 17, 18])
    night = (hour >= 22) | (hour < 6)
    same_zone = test_trips.PULocationID == test_trips.DOLocationID
    holiday = features.is_holiday(pickup)
    manhattan_rush = in_manhattan & rush_hour
    night_same_zone = night & same_zone
    holiday_in_manhattan = holiday & in_manhattan
    cases = {
        "JFK to Manhattan, weekday": typical_trip(test_trips[jfk_to_manhattan]),
        "Manhattan, rush hour": typical_trip(test_trips[manhattan_rush]),
        "Late-night same-zone trip": typical_trip(test_trips[night_same_zone]),
        "Manhattan, public holiday": typical_trip(test_trips[holiday_in_manhattan]),
        "Largest test error": test_trips.abs_error.idxmax(),
    }

    local = {}
    for label, row in cases.items():
        route = f"{trips.at[row, 'PULocationID']}>{trips.at[row, 'DOLocationID']}"
        local[label] = {
            "pickup": str(trips.at[row, "tpep_pickup_datetime"]),
            "route": route,
            "actual_min": float(trips.at[row, "duration"]),
            **xai.local_explanation(model, x_test, row),
        }

    # ---- Where is the model weak? Error by how familiar the route is --------------------
    familiarity_bins = [-1, np.log1p(10), np.log1p(100), np.inf]
    familiarity_labels = ["<=10 past trips", "11-100", ">100"]
    test_trips["route_familiarity"] = pd.cut(x_test.route_familiarity_log, familiarity_bins, labels=familiarity_labels)
    errors = test_trips.groupby("route_familiarity", observed=True).abs_error.agg(trips="size", MAE="mean")
    errors = errors.reset_index()

    # Error by pickup zone, mapped next to the re-identification risk by run_privacy.py.
    errors_by_zone = test_trips.groupby("PULocationID").abs_error.agg(trips="size", MAE="mean").reset_index()

    # ---- Glass-box model: its coefficients are the explanation --------------------------
    glass_box = modeling.glass_box(features.feature_set("Explainable engineered")).fit(trips[fit], y[fit])
    linear = glass_box.named_steps["model"].regressor_
    coefficients = dict(zip(modeling.log_linear_columns(x_test), linear.coef_.round(4)))

    global_table = pd.DataFrame(global_rows)
    save_table("explainability_global", global_table)
    plots.shap_shares(global_table)
    plots.shap_shares_column(global_table)
    save_table("explainability_errors", errors)
    save_table("explainability_errors_by_zone", errors_by_zone)
    plots.error_by_familiarity(errors)
    save_table("explainability_groups", pd.DataFrame(group_rows))
    save_json("explainability_summary", {
        "quality": quality,
        "local_cases": local,
        "log_linear_coefficients": coefficients,
    })
    print(errors.to_string(index=False))


if __name__ == "__main__":
    main()
