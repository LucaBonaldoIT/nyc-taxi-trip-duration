"""Model-agnostic feature selection: a filter on relevance to the target and redundancy.

The filter looks only at the data, never at a model's accuracy:
  relevance   mutual information of a feature with duration (and Spearman correlation for
              numeric features, reported for reading)
  redundancy  the share of a feature's information already carried by a kept feature

Features are visited from the most to the least relevant. A feature is dropped if its
relevance is below MIN_RELEVANCE_NATS, or if a more relevant kept feature already carries
at least MAX_REDUNDANCY of its information; otherwise it is kept.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from . import config

RELEVANCE_SAMPLE = 200_000  # trips used to estimate mutual information
MIN_RELEVANCE_NATS = 0.01   # below this, a feature says almost nothing about duration
MAX_REDUNDANCY = 0.9        # above this, a feature mostly repeats a kept one
NUMERIC_BINS = 20           # quantile bins for numeric features in the redundancy check


def as_codes(values: pd.Series) -> np.ndarray:
    """Integer codes of a feature: categories as they are, numeric values in quantile bins."""
    if isinstance(values.dtype, pd.CategoricalDtype) or values.nunique() <= NUMERIC_BINS:
        codes, _ = pd.factorize(values, use_na_sentinel=False)
        return codes
    binned = pd.qcut(values, NUMERIC_BINS, labels=False, duplicates="drop")
    return binned.fillna(-1).astype(int).to_numpy()


def entropy(codes: np.ndarray) -> float:
    """Shannon entropy of a discrete variable, in nats."""
    counts = np.unique(codes, return_counts=True)[1]
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def shared_information(a: np.ndarray, b: np.ndarray) -> float:
    """Share of a's information that b also carries: I(a; b) / H(a), between 0 and 1.

    It is 1 when b determines a (e.g. a zone name given the zone ID), 0 when they are independent.
    """
    h_a = entropy(a)
    if h_a == 0:
        return 1.0
    # Joint entropy from the pair of codes, combined into one code.
    joint = a.astype(np.int64) * (int(b.max()) + 2) + (b.astype(np.int64) + 1)
    mutual = h_a + entropy(b) - entropy(joint)
    return float(np.clip(mutual / h_a, 0.0, 1.0))


def relevance(x: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Mutual information with the target for every feature, and Spearman for numeric ones."""
    is_category = [isinstance(x[c].dtype, pd.CategoricalDtype) for c in x.columns]

    # Mutual information needs numbers: categories become their codes, marked as discrete.
    encoded = pd.DataFrame(index=x.index)
    for column, discrete in zip(x.columns, is_category):
        encoded[column] = x[column].cat.codes if discrete else x[column].fillna(-1)
    information = mutual_info_regression(encoded, y, discrete_features=is_category,
                                         random_state=config.SEED)

    rows = []
    for column, discrete, mi in zip(x.columns, is_category, information):
        spearman = np.nan if discrete else pd.Series(x[column]).corr(pd.Series(y, index=x.index), method="spearman")
        rows.append({"feature": column, "mutual_information": float(mi), "spearman": float(spearman)})
    return pd.DataFrame(rows).sort_values("mutual_information", ascending=False, ignore_index=True)


def filter_selection(x: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Visit features from the most relevant; keep those relevant and not redundant."""
    table = relevance(x, y)
    codes = {column: as_codes(x[column]) for column in x.columns}

    kept = []
    decisions, closest, overlap = [], [], []
    for row in table.itertuples():
        # How much of this feature's information is already in each kept feature.
        shares = {k: shared_information(codes[row.feature], codes[k]) for k in kept}
        most_similar = max(shares, key=shares.get) if shares else ""
        share = shares.get(most_similar, 0.0)

        if row.mutual_information < MIN_RELEVANCE_NATS:
            decision = "dropped: irrelevant"
        elif share >= MAX_REDUNDANCY:
            decision = "dropped: redundant"
        else:
            decision = "kept"
            kept.append(row.feature)
        decisions.append(decision)
        closest.append(most_similar)
        overlap.append(share)

    table["most_similar_kept"] = closest
    table["shared_information"] = overlap
    table["decision"] = decisions
    return table
