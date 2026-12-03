"""Feature engineering: raw vs. standard vs. explainable feature sets.

Each set is cross-validated on the training year (expanding-window folds), to report how the
error varies across seasons. The final model is trained on the training year, with the number
of trees chosen by early stopping on a random holdout of it that covers every month, and
tested on the test year.

Outputs (artifacts/tables/):
  feature_engineering.csv            cross-validation and test performance per feature set
  feature_engineering_cv.csv         every fold of every feature set
  feature_engineering_by_month.csv   test MAE per month of the test year
  feature_engineering_bootstrap.csv  test MAE difference against the raw baseline, 95% interval
Also caches the final models in artifacts/models/ for run_explainability.py.
"""

import numpy as np
import pandas as pd

from taxi_duration import config, features, modeling, plots
from taxi_duration.artifacts import save_table
from taxi_duration.data import final_masks, fold_masks, load_trips


# Feature builders: (trips, rows the target statistics may be learned from) -> features.
def raw_timestamp(trips, fit):
    return features.raw_features(trips, parse_calendar=False)


def raw_calendar(trips, fit):
    return features.raw_features(trips, parse_calendar=True)


def standard(trips, fit):
    return features.standard_features(trips)


def standard_filtered(trips, fit):
    """The standard features kept by the filter of run_feature_selection.py."""
    kept = features.selected_columns()["standard_kept"]
    return features.standard_features(trips)[kept]


def explainable(trips, fit):
    """The 13 explainable features (the main set)."""
    return features.explainable_features(trips, fit)


def explainable_filtered(trips, fit):
    """The explainable features built only from the information the filter kept."""
    return features.explainable_features(trips, fit, features.selected_columns()["explainable"])


FEATURE_SETS = {
    "Raw (timestamp as a number)": raw_timestamp,
    "Raw + parsed calendar": raw_calendar,
    "Standard engineered": standard,
    "Standard filtered": standard_filtered,
    "Explainable engineered": explainable,
    "Explainable filtered": explainable_filtered,
}


def cross_validate(name, build, trips, y) -> list[dict]:
    """Expanding-window folds on the training year; features are rebuilt inside each fold.

    The number of trees is chosen on a holdout of the fold's training months, so the
    validation month only reports the error and never tunes the model.
    """
    rows = []
    for train_months, valid_month in config.CV_FOLDS:
        masks = fold_masks(trips, train_months, valid_month)
        x = build(trips, masks["fit"])  # target statistics from the fold's training rows only
        model = modeling.fit_lgbm(x, y, masks["fit"], masks["holdout"])
        prediction = model.predict(x[masks["valid"]])
        rows.append({"features": name, "valid_month": valid_month, "trees": model.best_iteration_,
                     **modeling.regression_metrics(y[masks["valid"]], prediction)})
        print(rows[-1], flush=True)
    return rows


def main() -> None:
    trips = load_trips()
    y = trips.duration.to_numpy()
    final = final_masks(trips)
    fit, holdout, test = final["fit"], final["holdout"], final["test"]
    test_month = trips.month.to_numpy()[test]
    test_day = trips.tpep_pickup_datetime.dt.date.to_numpy()[test]

    summary, folds, by_month = [], [], []
    test_errors = {}

    def record(name, n_features, prediction, cv=None, trees=0):
        """Store the overall and monthly test performance of one predictor."""
        test_errors[name] = prediction - y[test]
        summary.append({"features": name, "n_features": n_features,
                        "cv_MAE_mean": cv.MAE.mean() if cv is not None else np.nan,
                        "cv_MAE_std": cv.MAE.std() if cv is not None else np.nan,
                        "trees": trees,
                        **modeling.regression_metrics(y[test], prediction)})
        errors = pd.Series(np.abs(prediction - y[test])).groupby(test_month).mean()
        for month, mae in errors.items():
            by_month.append({"features": name, "month": month, "MAE": mae})
        print(summary[-1], flush=True)

    # Baseline without features: always predict the training-year median.
    record("Training median (no features)", 0, np.full(test.sum(), np.median(y[fit])))

    # Same model and protocol for every feature set; only the inputs change.
    for name, build in FEATURE_SETS.items():
        cv = pd.DataFrame(cross_validate(name, build, trips, y))
        folds.append(cv)

        # Final features: statistics from the fit rows; the holdout only chooses the trees.
        x = build(trips, fit)
        model = modeling.cached_lgbm(name, x, y, fit, holdout)
        record(name, x.shape[1], model.predict(x[test]), cv, trees=model.best_iteration_)

    # Glass-box references built only from explainable features: all 13, and the filtered ones.
    for suffix, build in [("", explainable), (", filtered", explainable_filtered)]:
        x = build(trips, fit)
        slowdowns = [column for column in x.columns if column.endswith("slowdown")]
        formula = x.route_typical_min * x[slowdowns].prod(axis=1)
        record(f"Formula: typical x slowdowns (no model){suffix}", 1 + len(slowdowns), formula.to_numpy()[test])
        linear = modeling.fit_log_linear(x, y, fit)
        design = modeling.log_linear_design(x)
        n_coefficients = design.shape[1]
        record(f"Log-linear model ({n_coefficients} coefficients){suffix}", n_coefficients,
               np.exp(linear.predict(design[test])))

    # Is each difference from the raw baseline larger than chance? Paired bootstrap over test days.
    reference = "Raw + parsed calendar"
    bootstrap = []
    for name, errors in test_errors.items():
        if name == reference:
            continue
        interval = modeling.paired_bootstrap_mae(errors, test_errors[reference], test_day)
        bootstrap.append({"features": name, "reference": reference, **interval})

    summary = pd.DataFrame(summary)
    by_month = pd.DataFrame(by_month)
    save_table("feature_engineering", summary)
    save_table("feature_engineering_bootstrap", pd.DataFrame(bootstrap))
    save_table("feature_engineering_cv", pd.concat(folds))
    save_table("feature_engineering_by_month", by_month)
    plots.mae_by_month(by_month)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
