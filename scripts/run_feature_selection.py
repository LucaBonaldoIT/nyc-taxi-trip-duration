"""Feature selection: a model-agnostic filter on the standard feature set.

Relevance (mutual information with duration) and redundancy (information shared with a more
relevant kept feature) are measured on training trips only. The explainable set is then built
from the information that survives: each explainable feature is kept if at least one of the
standard features it is derived from is kept.

Outputs (artifacts/tables/):
  feature_selection.csv    relevance, redundancy and decision for every standard feature
  feature_selection.json   kept standard features and the explainable features built from them
"""

from taxi_duration import config, features, selection
from taxi_duration.artifacts import save_json, save_table
from taxi_duration.data import final_masks, load_trips


def main() -> None:
    trips = load_trips()
    fit = final_masks(trips)["fit"]

    # Only training trips, sampled: the filter never sees the test year or a model.
    sample = trips[fit].sample(selection.RELEVANCE_SAMPLE, random_state=config.SEED)
    x = features.standard_features(sample)
    table = selection.filter_selection(x, sample.duration.to_numpy())

    kept = table.loc[table.decision == "kept", "feature"].tolist()
    explainable = features.explainable_columns(kept)

    save_table("feature_selection", table)
    save_json("feature_selection", {"standard_kept": kept, "explainable": explainable})
    print(table.round(4).to_string(index=False))
    print(f"\nKept {len(kept)} of {x.shape[1]} standard features: {kept}")
    print(f"Explainable features built from them ({len(explainable)}): {explainable}")


if __name__ == "__main__":
    main()
