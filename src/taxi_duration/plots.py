"""Static figures for the paper (IEEE column width) and the slides, saved as PDF.

Colours follow a validated categorical order: slot 1 for a single series,
slots 1-2 for two series; magnitudes use a single-hue sequential map.
"""

import matplotlib

matplotlib.use("Agg")  # render to files only, no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from . import config  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1 and 2
TEXT, TEXT_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#e8f1fb", BLUE, "#0d2c54"])
COLUMN_WIDTH_IN = 3.5  # one IEEE column

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
    "xtick.color": TEXT_MUTED, "ytick.color": TEXT_MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,  # embed fonts as TrueType so text stays selectable
})


def save(fig, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(config.FIGURES_DIR / f"{name}.png", bbox_inches="tight", dpi=200)  # for the notebooks
    plt.close(fig)


def duration_distribution(duration: pd.Series) -> None:
    """Histogram of trip duration with median and mean marked."""
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 1.9))
    one_minute_bins = np.arange(1, 121, 1)
    ax.hist(duration, bins=one_minute_bins, color=BLUE, edgecolor="white", linewidth=0.3)

    # Median (solid) and mean (dashed), labelled in the empty space to the right.
    markers = [("median", duration.median(), "-", 0.92), ("mean", duration.mean(), "--", 0.78)]
    for label, value, style, height in markers:
        ax.axvline(value, color=TEXT, linewidth=0.8, linestyle=style)
        connector = dict(arrowstyle="-", color=TEXT_MUTED, linewidth=0.5, linestyle=style)
        ax.annotate(f"{label} {value:.1f} min", xy=(value, height), xycoords=("data", "axes fraction"),
                    xytext=(40, 0), textcoords="offset points", va="center", color=TEXT, arrowprops=connector)

    ax.set(xlabel="Trip duration (minutes)", ylabel="Trips", xlim=(0, 120))
    ax.yaxis.set_major_formatter(lambda value, _: f"{value / 1000:.0f}k")
    ax.grid(axis="x", visible=False)
    save(fig, "duration_distribution")


def distance_vs_duration(distance: pd.Series, duration: pd.Series) -> None:
    """Density of (distance, duration) pairs; log colour scale because density spans 5 orders."""
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.3))
    cells = ax.hexbin(distance, duration, gridsize=60, extent=(0, 25, 0, 120), cmap=SEQUENTIAL,
                      norm=LogNorm(), mincnt=1, linewidths=0)
    ax.set(xlabel="Trip distance (miles, post-trip)", ylabel="Duration (minutes)", xlim=(0, 25), ylim=(0, 120))
    ax.grid(False)
    fig.colorbar(cells, ax=ax, label="Trips (log scale)", pad=0.02)
    save(fig, "distance_vs_duration")


def duration_by_hour(pickup: pd.Series, duration: pd.Series) -> None:
    """Median duration per pickup hour, weekdays vs. weekends."""
    is_weekend = (pickup.dt.dayofweek >= 5).rename("weekend")
    hour = pickup.dt.hour.rename("hour")
    profile = duration.groupby([is_weekend, hour]).median()

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 1.9))
    for weekend, label, color in [(False, "Weekday", BLUE), (True, "Weekend", ORANGE)]:
        series = profile.loc[weekend]
        ax.plot(series.index, series.to_numpy(), color=color, linewidth=2, marker="o", markersize=3, label=label)
        # Direct label at the end of each line, in addition to the legend.
        last_hour, last_value = series.index[-1], series.iloc[-1]
        ax.annotate(label, xy=(last_hour, last_value), xytext=(4, 0), textcoords="offset points",
                    va="center", color=TEXT)

    ax.set(xlabel="Pickup hour", ylabel="Median duration (min)", xticks=range(0, 24, 3), xlim=(0, 25.5))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, "duration_by_hour")


def shap_shares(global_table: pd.DataFrame, top: int = 8) -> None:
    """Share of the total SHAP attribution per feature, standard vs. explainable feature set."""
    feature_sets = ["Standard engineered", "Explainable engineered"]
    fig, axes = plt.subplots(1, 2, figsize=(2 * COLUMN_WIDTH_IN, 2.4), sharex=True)

    for ax, name in zip(axes, feature_sets):
        rows = global_table[global_table.feature_set == name]
        largest = rows.nlargest(top, "shap_share").iloc[::-1]  # largest bar on top
        shares = 100 * largest.shap_share.to_numpy()

        ax.barh(largest.feature, shares, color=BLUE, height=0.7)
        # Value label at the end of each bar.
        for y, share in enumerate(shares):
            ax.annotate(f"{share:.0f}%", xy=(share, y), xytext=(3, 0), textcoords="offset points",
                        va="center", color=TEXT)
        ax.set_title(name, loc="left", color=TEXT)
        ax.set_xlabel("Share of SHAP attribution (%)")
        ax.grid(axis="y", visible=False)

    axes[0].set_xlim(0, 75)
    fig.tight_layout()
    save(fig, "shap_shares")


def shap_shares_column(global_table: pd.DataFrame, top: int = 5) -> None:
    """Paper version of shap_shares: one column wide, the two feature sets stacked."""
    feature_sets = ["Standard engineered", "Explainable engineered"]
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN_WIDTH_IN, 2.2), sharex=True)

    for ax, name in zip(axes, feature_sets):
        rows = global_table[global_table.feature_set == name]
        largest = rows.nlargest(top, "shap_share").iloc[::-1]  # largest bar on top
        shares = 100 * largest.shap_share.to_numpy()

        ax.barh(largest.feature, shares, color=BLUE, height=0.7)
        for y, share in enumerate(shares):
            ax.annotate(f"{share:.0f}%", xy=(share, y), xytext=(3, 0), textcoords="offset points",
                        va="center", color=TEXT)
        ax.set_title(name, loc="left", color=TEXT)
        ax.grid(axis="y", visible=False)

    axes[1].set_xlabel("Share of SHAP attribution (%)")
    axes[1].set_xlim(0, 75)
    fig.tight_layout()
    save(fig, "shap_shares_column")


# OpenStreetMap's tile policy asks every application to identify itself.
OSM_HEADERS = {"User-Agent": "nyc-taxi-trip-duration/0.1 (university project; "
                             "https://github.com/LucaBonaldoIT/nyc-taxi-trip-duration)"}


def zone_basemap(ax, shapes) -> None:
    """Common map background: NYC extent, OpenStreetMap tiles and the three airports labelled."""
    import contextily as ctx  # only needed for maps; downloads the basemap tiles

    xmin, ymin, xmax, ymax = shapes.total_bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, headers=OSM_HEADERS, attribution_size=5)

    # Direct labels for the three airports, the main sources and sinks outside Manhattan.
    for zone_id, label in [(132, "JFK"), (138, "LGA"), (1, "EWR")]:
        point = shapes.loc[zone_id].geometry.representative_point()
        ax.annotate(label, (point.x, point.y), xytext=(4, 4), textcoords="offset points",
                    fontsize=7, color=TEXT, fontweight="bold")
    ax.set_axis_off()


def zone_maps(trips: pd.DataFrame, shapes) -> None:
    """Where trips start and end: taxi zones coloured by pickups and dropoffs, on an OpenStreetMap basemap.

    trips   sampled trips (PULocationID, DOLocationID)
    shapes  zone polygons in Web Mercator, indexed by LocationID (data.load_zone_shapes)
    """
    pickups = trips.PULocationID.value_counts()
    dropoffs = trips.DOLocationID.value_counts()

    # One colour scale for both maps; trips span four orders of magnitude, hence a log scale.
    vmax = max(pickups.max(), dropoffs.max())
    norm = LogNorm(vmin=10, vmax=vmax, clip=True)

    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 3.3))
    for ax, counts, title in zip(axes, [pickups, dropoffs], ["Pickups (where trips start)", "Dropoffs (where trips end)"]):
        # Zones never used in this role stay uncoloured, so the basemap shows through.
        zones = shapes.join(counts.rename("trips"), how="inner")
        zones.plot(ax=ax, column="trips", cmap=SEQUENTIAL, norm=norm, alpha=0.85,
                   edgecolor="white", linewidth=0.15)
        zone_basemap(ax, shapes)
        ax.set_title(title, loc="left", color=TEXT)

    # Shared colour bar under both maps.
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=SEQUENTIAL)
    bar = fig.colorbar(mappable, ax=axes, orientation="horizontal", fraction=0.04, pad=0.02, aspect=50)
    bar.set_label("Trips per zone, 2024 (10% sample, log scale)")
    bar.outline.set_visible(False)
    save(fig, "zone_maps")


def shift_map(trips: pd.DataFrame, shapes, train_year: int, test_year: int, min_trips: int = 100) -> None:
    """Covariate shift on the map: how each zone's share of pickups and dropoffs changed between years.

    The change is the ratio of shares (test year / training year) on a log scale: blue zones
    lost share, red zones gained it. Zones with fewer than `min_trips` in either year are left out.
    """
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 3.3))
    norm = plt.Normalize(vmin=-1, vmax=1)  # log2 of the ratio: -1 = half the share, +1 = double

    for ax, column, title in zip(axes, ["PULocationID", "DOLocationID"], ["Pickups", "Dropoffs"]):
        before = trips.loc[trips.year == train_year, column].value_counts()
        after = trips.loc[trips.year == test_year, column].value_counts()
        enough = (before >= min_trips) & (after.reindex(before.index) >= min_trips)

        # Share of all trips in each zone, then the change of that share.
        share_before = before / before.sum()
        share_after = after.reindex(before.index) / after.sum()
        change = np.log2(share_after / share_before)[enough]

        zones = shapes.join(change.rename("change"), how="inner")
        zones.plot(ax=ax, column="change", cmap=DIVERGING.reversed(), norm=norm, alpha=0.85,
                   edgecolor="white", linewidth=0.15)
        zone_basemap(ax, shapes)
        ax.set_title(f"{title}: share of trips, {test_year} vs {train_year}", loc="left", color=TEXT)

    mappable = plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING.reversed())
    bar = fig.colorbar(mappable, ax=axes, orientation="horizontal", fraction=0.04, pad=0.02, aspect=50,
                       ticks=[-1, -0.5, 0, 0.5, 1])
    bar.ax.set_xticklabels(["half", "0.7x", "same", "1.4x", "double"])
    bar.set_label(f"Change of the zone's share of trips (zones with at least {min_trips} trips in both samples)")
    bar.outline.set_visible(False)
    save(fig, "shift_map")


def error_risk_maps(errors_by_zone: pd.DataFrame, unique_by_zone: pd.DataFrame, shapes, min_trips: int = 100) -> None:
    """Where the model is weak and where passengers are exposed, by pickup zone.

    errors_by_zone  PULocationID, trips, MAE (test year, explainable model)
    unique_by_zone  PULocationID, trips, unique_pct (card trips unique for the tip attack at hourly detail)
    """
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 3.5))
    panels = [
        (errors_by_zone, "MAE", "Model error by pickup zone", "MAE (minutes), 2025", plt.Normalize(2, 12)),
        (unique_by_zone, "unique_pct", "Re-identification risk by pickup zone",
         "Card trips unique on hour and both zones (%)", plt.Normalize(0, 100)),
    ]
    for ax, (table, column, title, label, norm) in zip(axes, panels):
        enough = table[table.trips >= min_trips].set_index("PULocationID")[column]
        zones = shapes.join(enough.rename("value"), how="inner")
        zones.plot(ax=ax, column="value", cmap=SEQUENTIAL, norm=norm, alpha=0.85,
                   edgecolor="white", linewidth=0.15)
        zone_basemap(ax, shapes)
        ax.set_title(title, loc="left", color=TEXT)

        # Each map measures something different, so each gets its own colour bar.
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=SEQUENTIAL)
        bar = fig.colorbar(mappable, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03, aspect=30)
        bar.set_label(label)
        bar.outline.set_visible(False)
    save(fig, "error_risk_maps")


def shap_under_protection(shap_table: pd.DataFrame) -> None:
    """How k-anonymity changes the explanation: SHAP shares of the explainable model per release."""
    groups = {
        "route typical duration": ["route_typical_min"],
        "hour and month slowdowns": ["hour_week_slowdown", "month_slowdown"],
        "borough pair": ["borough_pair"],
        "rate code": ["rate_code"],
        "route familiarity": ["route_familiarity_log"],
    }
    colors = CATEGORICAL[:len(groups)] + [GRID]  # fixed categorical order, grey for the rest
    releases = ["Raw", "Hour, zone, k=5", "3 hours, zone, k=5", "6 hours, zone, k=10", "3 hours, borough, k=5"]
    labels = ["No protection", "Hour, zone, k=5", "3 hours, zone, k=5", "6 hours, zone, k=10", "3 hours, borough, k=5"]

    # Share of each group per release; everything else is "other".
    shares = shap_table.pivot(index="release", columns="feature", values="shap_share").reindex(releases)
    stacked = pd.DataFrame(index=releases)
    for name, members in groups.items():
        stacked[name] = shares[members].sum(axis=1)
    stacked["other"] = 1 - stacked.sum(axis=1)

    fig, ax = plt.subplots(figsize=(PAGE_WIDTH_IN, 2.4))
    left = np.zeros(len(releases))
    y = np.arange(len(releases))[::-1]  # first release on top
    for color, name in zip(colors, stacked.columns):
        values = 100 * stacked[name].to_numpy()
        ax.barh(y, values, left=left, color=color, height=0.6, edgecolor="white", linewidth=1, label=name)
        # Direct labels only on segments wide enough to hold them.
        for yi, value, start in zip(y, values, left):
            if value >= 8:
                ax.text(start + value / 2, yi, f"{value:.0f}%", ha="center", va="center", fontsize=7,
                        color="white" if color != GRID else TEXT)
        left += values

    ax.set_yticks(y, labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of SHAP attribution (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.2, columnspacing=1.0)
    save(fig, "shap_under_protection")


def error_by_familiarity(errors: pd.DataFrame) -> None:
    """MAE of the explainable model by how many past trips the route's typical duration rests on."""
    labels = ["at most 10", "11 to 100", "more than 100"]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 1.8))
    bars = ax.barh(labels[::-1], errors.MAE.to_numpy()[::-1], color=BLUE, height=0.6)

    # Value and number of test trips at the end of each bar.
    for bar, mae, trips in zip(bars, errors.MAE.to_numpy()[::-1], errors.trips.to_numpy()[::-1]):
        ax.annotate(f"{mae:.1f} min ({trips:,} trips)", xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center", fontsize=7, color=TEXT)

    ax.set_xlim(0, 13)
    ax.set_xlabel("Test MAE, 2025 (minutes)")
    ax.set_ylabel("Past trips on the route")
    ax.grid(axis="y", visible=False)
    save(fig, "error_by_familiarity")


# --------------------------------------------------------------------------- #
# Data understanding figures for the guide: univariate / bivariate / multivariate
# --------------------------------------------------------------------------- #
PAGE_WIDTH_IN = 6.3  # text width of the A4 guide
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # validated slots 1-5
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#104281", "#86b6ef", "#f0efec", "#f19a99", "#a8201f"])
MAIN_BOROUGHS = ["Manhattan", "Queens", "Brooklyn", "Bronx"]


def label_bars(ax, bars, values, fmt="{:.1f}%") -> None:
    """Value label at the end of each horizontal bar."""
    for bar, value in zip(bars, values):
        ax.annotate(fmt.format(value), xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center", color=TEXT, fontsize=7)


def numeric_distributions(trips: pd.DataFrame) -> None:
    """Univariate, numeric: histogram of distance, bars of passengers, box plot of duration."""
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH_IN, 2.0))

    # (a) Distance: histogram, quarter-mile bins.
    distance_bins = np.arange(0, 25.25, 0.25)
    axes[0].hist(trips.trip_distance, bins=distance_bins, color=BLUE)
    axes[0].set(xlabel="Distance (miles)", ylabel="Trips", title="Distance")
    axes[0].yaxis.set_major_formatter(lambda value, _: f"{value / 1000:.0f}k")

    # (b) Passengers: a discrete attribute, so a bar chart (missing values shown explicitly).
    passengers = trips.passenger_count.fillna(-1).astype(int)
    shares = passengers.value_counts(normalize=True).sort_index() * 100
    labels = ["NA" if value == -1 else str(value) for value in shares.index]
    axes[1].bar(labels, shares.to_numpy(), color=BLUE)
    axes[1].set(xlabel="Passengers", ylabel="Trips (%)", title="Passengers")

    # (c) Duration: box plot; whiskers at 1.5 x IQR, points beyond them are outliers.
    axes[2].boxplot(trips.duration, vert=False, widths=0.5, whis=1.5,
                    flierprops=dict(marker="o", markersize=1, markerfacecolor=TEXT_MUTED, markeredgewidth=0, alpha=0.3),
                    medianprops=dict(color=ORANGE, linewidth=1.5), boxprops=dict(color=BLUE),
                    whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
    axes[2].set(xlabel="Duration (minutes)", yticks=[], title="Duration")

    for ax in axes:
        ax.grid(axis="x", visible=False)
    axes[2].grid(axis="x", visible=True)
    fig.tight_layout()
    save(fig, "univariate_numeric")


def categorical_frequencies(src: pd.DataFrame, rate_labels: dict, payment_labels: dict) -> None:
    """Univariate, nominal: relative frequency of vendor, rate code and payment type."""
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH_IN, 2.0))
    attributes = [
        ("Vendor", src.VendorID.astype(str)),
        ("Rate code", src.RatecodeID.map(rate_labels).fillna("Missing")),
        ("Payment type", src.payment_type.map(payment_labels).fillna("Other")),
    ]
    for ax, (title, values) in zip(axes, attributes):
        shares = values.value_counts(normalize=True).iloc[::-1] * 100  # largest bar on top
        bars = ax.barh(shares.index, shares.to_numpy(), color=BLUE, height=0.7)
        label_bars(ax, bars, shares.to_numpy())
        ax.set(title=title, xlabel="Trips (%)", xlim=(0, 115))
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "univariate_categorical")


def route_long_tail(trips: pd.DataFrame) -> None:
    """Univariate, high cardinality: how many routes are needed to cover a share of trips."""
    route = trips.PULocationID.astype(str) + ">" + trips.DOLocationID.astype(str)
    trips_per_route = route.value_counts().to_numpy()  # most frequent route first
    cumulative_share = 100 * np.cumsum(trips_per_route) / trips_per_route.sum()
    rank = np.arange(1, len(trips_per_route) + 1)

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.0))
    ax.plot(rank, cumulative_share, color=BLUE, linewidth=2)

    # Mark the number of routes that covers 80% of all trips.
    routes_for_80 = int(np.searchsorted(cumulative_share, 80) + 1)
    ax.axhline(80, color=TEXT_MUTED, linewidth=0.6, linestyle="--")
    ax.annotate(f"{routes_for_80:,} routes = 80% of trips", xy=(routes_for_80, 80), xytext=(8, -14),
                textcoords="offset points", color=TEXT, fontsize=7)
    ax.set(xscale="log", xlabel="Routes, most frequent first (log scale)", ylabel="Cumulative trips (%)",
           ylim=(0, 102))
    save(fig, "route_long_tail")


def duration_by_category(trips: pd.DataFrame, rate_labels: dict) -> None:
    """Bivariate, categorical vs. continuous: one box plot of duration per category."""
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 2.3))
    box_style = dict(vert=False, widths=0.6, whis=1.5, showfliers=False,
                     medianprops=dict(color=ORANGE, linewidth=1.5), boxprops=dict(color=BLUE),
                     whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))

    # Pickup borough, ordered by median duration.
    borough = trips.PU_borough.where(trips.PU_borough.isin(MAIN_BOROUGHS), "Other")
    order = trips.duration.groupby(borough).median().sort_values().index
    axes[0].boxplot([trips.duration[borough == b] for b in order], tick_labels=list(order), **box_style)
    axes[0].set(title="By pickup borough", xlabel="Duration (minutes)")

    # Rate code, ordered by median duration (rare codes kept: they are the informative ones).
    rate = trips.RatecodeID.map(rate_labels).fillna("Missing")
    order = trips.duration.groupby(rate).median().sort_values().index
    axes[1].boxplot([trips.duration[rate == r] for r in order], tick_labels=list(order), **box_style)
    axes[1].set(title="By rate code", xlabel="Duration (minutes)")

    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "duration_by_category")


def duration_density_airport(trips: pd.DataFrame, airport_zones: set) -> None:
    """Bivariate, categorical vs. continuous: density of duration for airport and other trips."""
    is_airport = trips.PULocationID.isin(airport_zones) | trips.DOLocationID.isin(airport_zones)
    bins = np.arange(1, 121, 1)

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 1.9))
    groups = [("Other trips", ~is_airport, BLUE), ("Airport trips", is_airport, ORANGE)]
    for label, mask, color in groups:
        # Density: each curve integrates to 1, so groups of very different size are comparable.
        density, edges = np.histogram(trips.duration[mask], bins=bins, density=True)
        ax.plot(edges[:-1], density, color=color, linewidth=2, label=label)
    ax.set(xlabel="Duration (minutes)", ylabel="Density", xlim=(0, 120))
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    save(fig, "duration_density_airport")


def borough_flows(trips: pd.DataFrame) -> None:
    """Bivariate, categorical vs. categorical: 100% stacked bars of dropoff borough per pickup borough."""
    pickup = trips.PU_borough.where(trips.PU_borough.isin(MAIN_BOROUGHS), "Other")
    dropoff = trips.DO_borough.where(trips.DO_borough.isin(MAIN_BOROUGHS), "Other")
    order = MAIN_BOROUGHS + ["Other"]
    shares = pd.crosstab(pickup, dropoff, normalize="index").reindex(index=order, columns=order, fill_value=0) * 100

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.2))
    left = np.zeros(len(order))
    for color, destination in zip(CATEGORICAL, order):
        widths = shares[destination].to_numpy()
        ax.barh(order, widths, left=left, color=color, edgecolor="white", linewidth=1, height=0.7, label=destination)
        left = left + widths
    ax.invert_yaxis()
    ax.set(xlabel="Share of trips (%)", ylabel="Pickup borough", xlim=(0, 100))
    ax.legend(title="Dropoff borough", loc="lower left", bbox_to_anchor=(0, 1.02), ncol=5,
              handlelength=1, columnspacing=0.8, title_fontsize=7)
    ax.grid(False)
    save(fig, "borough_flows")


def correlation_matrix(trips: pd.DataFrame, columns: list[str]) -> None:
    """Bivariate overview of all numeric pairs: Spearman correlation, annotated heatmap."""
    sample = trips[columns].dropna().sample(200_000, random_state=config.SEED)
    correlation = sample.corr(method="spearman")

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 3.0))
    image = ax.imshow(correlation, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
    ax.set_yticks(range(len(columns)), columns)
    for i in range(len(columns)):
        for j in range(len(columns)):
            value = correlation.iloc[i, j]
            ink = "white" if abs(value) > 0.6 else TEXT  # keep labels readable on dark cells
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=ink, fontsize=6)
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Spearman correlation", pad=0.02, shrink=0.85)
    save(fig, "correlation_matrix")


def hour_weekday_heatmap(pickup: pd.Series, duration: pd.Series) -> None:
    """Multivariate: median duration for every (weekday, hour) pair."""
    grid = duration.groupby([pickup.dt.dayofweek.rename("weekday"), pickup.dt.hour.rename("hour")]).median()
    table = grid.unstack("hour")

    fig, ax = plt.subplots(figsize=(PAGE_WIDTH_IN, 2.0))
    image = ax.imshow(table, cmap=SEQUENTIAL, aspect="auto")
    ax.set_xticks(range(0, 24, 2), range(0, 24, 2))
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set(xlabel="Pickup hour")
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Median duration (min)", pad=0.01)
    save(fig, "hour_weekday_heatmap")


def mae_by_month(by_month: pd.DataFrame) -> None:
    """Test MAE for each month of the test year: seasonality and shift, per feature set."""
    shown = [("Raw + parsed calendar", "Raw"), ("Standard engineered", "Standard"),
             ("Explainable engineered", "Explainable")]
    # The glass box's name carries its number of coefficients, which depends on feature selection.
    log_linear = [name for name in by_month.features.unique()
                  if name.startswith("Log-linear model") and not name.endswith("filtered")]
    shown += [(name, "Log-linear") for name in log_linear]
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.1))
    for color, (name, label) in zip(CATEGORICAL, shown):
        series = by_month[by_month.features == name].sort_values("month")
        ax.plot(series.month, series.MAE, color=color, linewidth=2, marker="o", markersize=3, label=label)
    ax.set_xticks(range(1, 13), month_names, rotation=45)
    ax.set(ylabel="Test MAE (min)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, handlelength=1.2, columnspacing=0.8)
    ax.grid(axis="x", visible=False)
    save(fig, "mae_by_month")


def monthly_profile(trips: pd.DataFrame, trips_in_scope: pd.DataFrame) -> None:
    """Seasonality and year-on-year shift: trips per month and median duration per month."""
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    years = sorted(trips.year.unique())
    median_duration = trips.groupby(["year", "month"]).duration.median()

    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 2.1))
    for color, year in zip(CATEGORICAL, years):
        # (a) Volume: complete monthly counts after the inclusion rules, in millions.
        counts = trips_in_scope[trips_in_scope.year == year].sort_values("month")
        axes[0].plot(counts.month, counts.trips / 1e6, color=color, linewidth=2, marker="o", markersize=3,
                     label=str(year))
        # (b) Median duration of the sampled trips.
        medians = median_duration.loc[year]
        axes[1].plot(medians.index, medians.to_numpy(), color=color, linewidth=2, marker="o", markersize=3,
                     label=str(year))

    axes[0].set(ylabel="Trips (millions)", title="Trips per month")
    axes[1].set(ylabel="Median duration (min)", title="Median duration")
    for ax in axes:
        ax.set_xticks(range(1, 13), month_names, rotation=45)
        ax.grid(axis="x", visible=False)
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "monthly_profile")


def monthly_duration(trips: pd.DataFrame) -> None:
    """Median duration per month in each year: the seasonal cycle and the year-on-year shift."""
    month_names = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    median_duration = trips.groupby(["year", "month"]).duration.median()

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 1.8))
    for color, year in zip(CATEGORICAL, sorted(trips.year.unique())):
        medians = median_duration.loc[year]
        ax.plot(medians.index, medians.to_numpy(), color=color, linewidth=2, marker="o", markersize=3,
                label=str(year))
        # Direct label at the end of each line, in addition to the legend.
        ax.annotate(str(year), xy=(12, medians.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", color=TEXT)
    ax.set_xticks(range(1, 13), month_names)
    ax.set(xlabel="Month", ylabel="Median duration (min)", xlim=(0.5, 13.2))
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "monthly_duration")
