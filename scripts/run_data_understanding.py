"""CRISP-DM data understanding and data preparation.

Counts (data quality, missing values, inclusion rules) are computed on the complete monthly
files of the training year and summed. Distributions and figures use the uniform 10% sample,
which preserves them.

Outputs (artifacts/tables/):
  understanding_attributes.csv     attribute types, roles, cardinality, missing values
  understanding_numeric.csv        univariate statistics (published files and scoped trips)
  understanding_categorical.csv    cardinality, mode, most frequent values
  understanding_quality.csv        data-quality issues by dimension
  understanding_missingness.csv    missing rate by vendor and payment type (MCAR vs. MAR)
  understanding_bivariate.csv      Pearson, Spearman, mutual information with duration
  preparation_filters.csv          rows removed by each inclusion rule
  understanding_monthly.csv        trips per month in scope, both years
  understanding_shift.csv          covariate shift vs. concept drift between the two years, per month
  understanding_routes.csv         route cardinality in the complete year and coverage of the sample
and the figures in artifacts/figures/.
"""

import pandas as pd

from taxi_duration import config, plots, understanding
from taxi_duration.artifacts import save_table
from taxi_duration.data import load_source, load_trips, load_zone_shapes, scope_filters


def complete_year_counts(year: int):
    """Sum the additive counts of every monthly file of `year`; keep a raw sample of each file."""
    quality, missingness, filters, raw_samples, route_counts = [], [], [], [], []
    for month in config.MONTHS:
        src = load_source(year, month)
        rules = scope_filters(src, year, month)
        quality.append(understanding.quality_checks(src, year, month))
        missingness.append(understanding.missingness_profile(src))
        filters.append(understanding.preparation_filters(src, rules))
        raw_samples.append(src.sample(frac=config.SAMPLE_FRACTION, random_state=config.SEED + month))

        # Trips per route in the complete month, after the inclusion rules.
        in_scope = src[pd.concat(rules, axis=1).all(axis=1)]
        route = in_scope.PULocationID.astype(str) + ">" + in_scope.DOLocationID.astype(str)
        route_counts.append(route.value_counts())
        print(f"{year}-{month:02d} counted", flush=True)

    # Quality: sum the affected rows over the months.
    quality = pd.concat(quality).groupby(["dimension", "check"], sort=False)[["rows", "total"]].sum().reset_index()
    quality["rows_pct"] = 100 * quality.rows / quality.total

    # Missing values: sum trips and missing trips per value, then the rate.
    missingness = pd.concat(missingness).groupby(["by", "value"])[["trips", "missing"]].sum().reset_index()
    missingness["missing_pct"] = 100 * missingness.missing / missingness.trips

    # Inclusion rules: rows removed by each rule, summed over the months.
    filters = pd.concat(filters).groupby("step", sort=False)[["removed", "remaining"]].sum().reset_index()
    filters["remaining_pct"] = 100 * filters.remaining / filters.remaining.iloc[0]

    trips_per_route = pd.concat(route_counts).groupby(level=0).sum()
    return quality, missingness, filters, pd.concat(raw_samples, ignore_index=True), trips_per_route


def main() -> None:
    # ---- Counts on the complete training year ------------------------------------------
    quality, missingness, filters, raw_sample, trips_per_route = complete_year_counts(config.TRAIN_YEAR)
    save_table("understanding_quality", quality)
    save_table("understanding_missingness", missingness)
    save_table("preparation_filters", filters)

    # ---- Distributions on the samples ---------------------------------------------------
    trips = load_trips()
    train_trips = trips[trips.year == config.TRAIN_YEAR]
    save_table("understanding_routes", understanding.route_cardinality(trips_per_route, train_trips))

    save_table("understanding_attributes", understanding.attribute_catalog(raw_sample))
    numeric_published = understanding.univariate_numeric(raw_sample, "published files (10% sample)")
    numeric_scoped = understanding.univariate_numeric(train_trips, "scoped trips (10% sample)")
    save_table("understanding_numeric", pd.concat([numeric_published, numeric_scoped]))
    save_table("understanding_categorical", understanding.univariate_categorical(raw_sample))
    save_table("understanding_bivariate", understanding.bivariate_with_target(train_trips))

    # ---- Seasonality: complete monthly volumes of both years ----------------------------
    sampled_per_month = trips.groupby(["year", "month"]).size()
    in_scope = (sampled_per_month / config.SAMPLE_FRACTION).round().rename("trips").reset_index()
    save_table("understanding_monthly", in_scope)

    # ---- Dataset shift between the two years: covariate shift or concept drift? ---------
    save_table("understanding_shift", understanding.shift_diagnostics(trips, config.TRAIN_YEAR, config.TEST_YEAR))

    # ---- Figures --------------------------------------------------------------------------
    plots.duration_distribution(train_trips.duration)
    plots.distance_vs_duration(train_trips.trip_distance, train_trips.duration)
    plots.duration_by_hour(train_trips.tpep_pickup_datetime, train_trips.duration)
    plots.monthly_profile(trips, in_scope)
    plots.monthly_duration(trips)

    # Univariate.
    plots.numeric_distributions(train_trips)
    plots.categorical_frequencies(raw_sample, understanding.RATE_CODE_LABELS, understanding.PAYMENT_LABELS)
    plots.route_long_tail(train_trips)

    # Bivariate.
    plots.duration_by_category(train_trips, understanding.RATE_CODE_LABELS)
    plots.duration_density_airport(train_trips, config.AIRPORT_ZONES)
    plots.borough_flows(train_trips)
    plots.correlation_matrix(train_trips, understanding.CORRELATION_COLUMNS)

    # Multivariate.
    plots.hour_weekday_heatmap(train_trips.tpep_pickup_datetime, train_trips.duration)

    # Where trips start and end, on an OpenStreetMap basemap.
    shapes = load_zone_shapes()
    plots.zone_maps(train_trips, shapes)
    plots.shift_map(trips, shapes, config.TRAIN_YEAR, config.TEST_YEAR)


if __name__ == "__main__":
    main()
