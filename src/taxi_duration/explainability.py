"""Global and local explanations, and checks of their faithfulness and stability."""

import numpy as np
import pandas as pd
from itertools import combinations

from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from . import config

PERMUTATION_REPEATS = 10

# The fact each feature encodes, across all feature sets. Features of one group are shuffled
# together and their SHAP values summed, so sets of different size are compared on the same
# five groups, and redundant encodings of one fact no longer split its importance.
FEATURE_GROUPS = {
    "where": ["route", "PULocationID", "DOLocationID", "PU_zone", "DO_zone", "PU_borough", "DO_borough",
              "same_borough", "same_zone", "PU_is_airport", "DO_is_airport", "route_typical_min",
              "route_familiarity_log", "borough_pair", "airport_trip"],
    "time of day and week": ["pickup_hour", "pickup_dayofweek", "is_weekend", "is_rush_hour", "is_night",
                             "hour_sin", "hour_cos", "dow_sin", "dow_cos", "part_of_day",
                             "hour_week_slowdown", "hour_slowdown", "rush_hour", "night", "weekend"],
    "season": ["pickup_month", "pickup_day", "is_holiday", "month_slowdown", "holiday"],
    "tariff": ["RatecodeID", "rate_code"],
    "other": ["passenger_count", "VendorID", "store_and_fwd_flag"],
}


def groups_of(columns) -> dict[str, list[str]]:
    """The feature groups present among the given columns."""
    present = {}
    for group, members in FEATURE_GROUPS.items():
        found = [c for c in members if c in columns]
        if found:
            present[group] = found
    return present


def mean_abs_shap(model, x: pd.DataFrame) -> pd.Series:
    """Global importance: mean |TreeSHAP contribution| per feature, in minutes."""
    contributions = model.predict(x, pred_contrib=True)
    per_feature = contributions[:, :-1]  # the last column is the base value
    mean_abs = np.abs(per_feature).mean(axis=0)
    return pd.Series(mean_abs, index=x.columns)


def permutation_mae_increase(model, x: pd.DataFrame, y: np.ndarray) -> pd.Series:
    """Model-agnostic importance: how much test MAE grows when a feature is shuffled."""
    result = permutation_importance(model, x, y, scoring="neg_mean_absolute_error",
                                    n_repeats=PERMUTATION_REPEATS, random_state=config.SEED)
    return pd.Series(result.importances_mean, index=x.columns)


def grouped_shap(model, x: pd.DataFrame) -> pd.Series:
    """Mean |sum of SHAP contributions| of each feature group, in minutes."""
    contributions = model.predict(x, pred_contrib=True)[:, :-1]  # the last column is the base value
    per_feature = pd.DataFrame(contributions, columns=x.columns)

    # By additivity, a group's contribution to one prediction is the sum of its members'.
    importance = {}
    for group, members in groups_of(x.columns).items():
        importance[group] = per_feature[members].sum(axis=1).abs().mean()
    return pd.Series(importance)


def grouped_permutation(model, x: pd.DataFrame, y: np.ndarray) -> pd.Series:
    """MAE increase when all features of a group are shuffled together (same row order)."""
    baseline = np.abs(model.predict(x) - y).mean()
    rng = np.random.default_rng(config.SEED)

    importance = {}
    for group, members in groups_of(x.columns).items():
        increases = []
        for _ in range(PERMUTATION_REPEATS):
            # One permutation for the whole group keeps its members consistent with each other.
            order = rng.permutation(len(x))
            shuffled = x.copy()
            for column in members:
                shuffled[column] = pd.Series(x[column].iloc[order].to_numpy(), index=x.index).astype(x[column].dtype)
            increases.append(np.abs(model.predict(shuffled) - y).mean() - baseline)
        importance[group] = float(np.mean(increases))
    return pd.Series(importance)


def top_k_overlap(a: pd.Series, b: pd.Series, k: int = 3) -> float:
    """Share of the k most important features that two rankings have in common."""
    top_a = set(a.nlargest(k).index)
    top_b = set(b.nlargest(k).index)
    return len(top_a & top_b) / k


def explanation_quality(shap_by_seed: list[pd.Series], permutation: pd.Series) -> dict:
    """Three checks of a global explanation; shap_by_seed[0] is the model being explained.

    concentration  how few features carry 80% of the attribution
    agreement      Spearman correlation and top-3 overlap between SHAP and permutation importance
    stability      Spearman correlation and top-3 overlap between the SHAP of models trained with
                   different seeds, averaged over every pair of seeds
    """
    shap = shap_by_seed[0]
    share = shap / shap.sum()
    share = share.sort_values(ascending=False)
    cumulative = share.cumsum()
    features_for_80pct = int((cumulative < 0.8).sum() + 1)

    agreement_rho = spearmanr(shap, permutation).statistic
    agreement_top3 = top_k_overlap(shap, permutation)

    # Every pair of seeds is compared, then the comparisons are averaged.
    pairs = list(combinations(shap_by_seed, 2))
    stability_rho = np.mean([spearmanr(a, b).statistic for a, b in pairs])
    stability_top3 = np.mean([top_k_overlap(a, b) for a, b in pairs])

    return {
        "features_for_80pct_of_SHAP": features_for_80pct,
        "top3_SHAP_share": float(share.head(3).sum()),
        "spearman_SHAP_vs_permutation": float(agreement_rho),
        "top3_overlap_SHAP_vs_permutation": float(agreement_top3),
        "spearman_across_seeds": float(stability_rho),
        "top3_overlap_across_seeds": float(stability_top3),
        "seeds": len(shap_by_seed),
        "top5_SHAP": list(share.head(5).index),
        "top5_permutation": list(permutation.nlargest(5).index),
    }


def local_explanation(model, x: pd.DataFrame, row) -> dict:
    """TreeSHAP decomposition of one prediction: base value + contributions = prediction."""
    contributions = model.predict(x.loc[[row]], pred_contrib=True)[0]
    base_value = contributions[-1]
    per_feature = pd.Series(contributions[:-1], index=x.columns)

    # Largest contributions first, whatever their sign.
    ranked = per_feature.sort_values(key=np.abs, ascending=False)
    top5 = ranked.head(5).round(3).to_dict()

    # Feature values as plain numbers or strings, for the report.
    values = {}
    for name, value in x.loc[row].items():
        values[name] = value if isinstance(value, str) else float(value)

    return {
        "base_value_min": float(base_value),
        "prediction_min": float(contributions.sum()),
        "top_contributions_min": top5,
        "feature_values": values,
    }
