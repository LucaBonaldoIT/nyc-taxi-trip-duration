"""Models as scikit-learn Pipelines (feature set -> estimator), and their evaluation."""

import re

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from . import config

LGBM_PARAMS = dict(
    objective="regression_l1",  # optimise MAE directly, robust to long trips
    n_estimators=4000,          # upper bound; early stopping decides the real number
    num_leaves=63,
    min_child_samples=100,
    subsample=0.9,
    subsample_freq=1,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    n_jobs=-1,                  # all available cores
    verbosity=-1,
)

# Learning rate: 0.15 trains about four times faster than 0.06 (a quarter of the trees) for
# a 0.4% higher MAE, measured on the standard set. An adaptive schedule (halving on plateaus)
# was also tested and gave no benefit: trees added early with large steps cannot be undone.
LEARNING_RATE = 0.15
EARLY_STOPPING_ROUNDS = 100  # stop after this many rounds without validation improvement

# Inputs of the glass-box log-linear model: log(duration) ~ these columns, when present
# (feature selection may have removed some).
LOG_LINEAR_COLUMNS = ["route_typical_min", "hour_week_slowdown", "hour_slowdown", "month_slowdown",
                      "airport_trip", "same_zone", "rush_hour", "night", "weekend", "holiday"]
LOG_COLUMNS = {"route_typical_min": (1, 120), "hour_week_slowdown": (0.5, 2), "hour_slowdown": (0.5, 2),
               "month_slowdown": (0.5, 2)}


def new_model(seed: int, n_trees: int = LGBM_PARAMS["n_estimators"]) -> lgb.LGBMRegressor:
    params = {**LGBM_PARAMS, "n_estimators": n_trees}
    return lgb.LGBMRegressor(**params, learning_rate=LEARNING_RATE, random_state=seed)


def lgbm_pipeline(features, seed: int = config.SEED, n_trees: int = LGBM_PARAMS["n_estimators"]) -> Pipeline:
    """A feature set followed by LightGBM: the model that is trained, saved and deployed."""
    return Pipeline([("features", features), ("model", new_model(seed, n_trees))])


def fit_early_stopped(pipeline: Pipeline, trips: pd.DataFrame, y: np.ndarray, train: np.ndarray,
                      valid: np.ndarray) -> Pipeline:
    """Fit a feature -> LightGBM pipeline on the `train` rows, with early stopping on the `valid` rows.

    LightGBM needs the validation rows already transformed, which Pipeline.fit cannot pass on,
    so the two steps are fitted in turn; the result is an ordinary fitted Pipeline.
    """
    features, model = pipeline.named_steps["features"], pipeline.named_steps["model"]
    x_train = features.fit_transform(trips[train], y[train])  # out-of-fold for target statistics
    x_valid = features.transform(trips[valid])

    early_stopping = lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)
    model.fit(x_train, y[train], eval_X=(x_valid,), eval_y=(y[valid],), eval_metric="l1",
              callbacks=[early_stopping])
    return pipeline


def cached_pipeline(name: str, features, trips: pd.DataFrame, y: np.ndarray, train: np.ndarray,
                    valid: np.ndarray, seed: int = config.SEED) -> Pipeline:
    """Like fit_early_stopped, but reuses a pipeline saved in artifacts/models/ by an earlier run.

    Run `make clean-models` after changing data, features or parameters.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    path = config.MODELS_DIR / f"{slug}_seed{seed}.joblib"
    if path.exists():
        return joblib.load(path)

    pipeline = fit_early_stopped(lgbm_pipeline(features, seed), trips, y, train, valid)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return pipeline


def regression_metrics(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2)}


def paired_bootstrap_mae(errors: np.ndarray, reference_errors: np.ndarray, day: np.ndarray,
                         resamples: int = 2000, seed: int = config.SEED) -> dict:
    """95% interval of MAE minus the reference's MAE, on the same test trips.

    Trips of the same day share traffic and weather, so whole days are resampled (a cluster
    bootstrap), not single trips: each day contributes its summed difference and its trip count.
    """
    difference = pd.Series(np.abs(errors) - np.abs(reference_errors)).groupby(day)
    day_sum = difference.sum().to_numpy()
    day_count = difference.size().to_numpy()

    def mae_difference(sums, counts, axis=-1):
        return sums.sum(axis=axis) / counts.sum(axis=axis)

    result = bootstrap((day_sum, day_count), mae_difference, paired=True, vectorized=True,
                       n_resamples=resamples, method="percentile", random_state=np.random.default_rng(seed))
    observed = mae_difference(day_sum, day_count)
    interval = result.confidence_interval
    return {"MAE_difference": float(observed), "ci_low": float(interval.low), "ci_high": float(interval.high)}


def log_linear_design(features: pd.DataFrame) -> pd.DataFrame:
    """Design matrix of the glass-box model: the ratios enter on log scale, flags as 0/1."""
    columns = log_linear_columns(features)
    design = features[columns].astype(float)

    # Clip before the log so extreme encodings cannot dominate the fit.
    for column, (low, high) in LOG_COLUMNS.items():
        if column in design:
            clipped = design[column].clip(low, high)
            design[column] = np.log(clipped)
    return design


def log_linear_columns(features: pd.DataFrame) -> list[str]:
    """The glass-box inputs available among the given features."""
    return [column for column in LOG_LINEAR_COLUMNS if column in features]


def log_linear_bounds(features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Public bounds of every glass-box input, as differential privacy requires (log scale for ratios)."""
    lower, upper = [], []
    for column in log_linear_columns(features):
        low, high = LOG_COLUMNS.get(column, (0, 1))
        is_ratio = column in LOG_COLUMNS
        lower.append(np.log(low) if is_ratio else low)
        upper.append(np.log(high) if is_ratio else high)
    return np.array(lower, dtype=float), np.array(upper, dtype=float)


def exp_clipped(log_minutes: np.ndarray) -> np.ndarray:
    """Back to minutes, within the duration bounds (a private model's raw output can be extreme)."""
    return np.exp(np.clip(log_minutes, 0.0, np.log(config.MAX_DURATION_MIN)))


def glass_box(features, regressor=None, clip_predictions: bool = False) -> Pipeline:
    """duration = typical^a * slowdowns^b * exp(flags): explainable features -> log-linear design ->
    least squares on log(duration), predictions turned back into minutes."""
    target = TransformedTargetRegressor(regressor=regressor or LinearRegression(), func=np.log,
                                        inverse_func=exp_clipped if clip_predictions else np.exp,
                                        check_inverse=False)
    return Pipeline([("features", features), ("design", FunctionTransformer(log_linear_design)),
                     ("model", target)])
