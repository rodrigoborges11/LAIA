"""Historical features: delay statistics of the 30 days before each flight.

No leakage: the features of a flight on day t only use flights with FL_DATE in
[t - 30d, t - 1d]. Day t itself is left out, because a flight of day t can land
after another flight of the same day departs.

In training each flight gets its own rolling window (rolling_stats). After
training, the API has no ARR_DELAY, so it uses tables frozen at the end of the
training data (snapshot). HistoryFeatures does both inside the single pipeline.
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SEVERE = 60  # minutes: the severe_delay threshold of data.make_target
# Fewer flights than this in the window gives NaN: a mean of 2 or 3 flights
# is mostly noise (decision of 7 Dec in the plan).
MIN_FLIGHTS = 10

# feature -> (grouping key, statistic)
FEATURES = {
    "avg_delay_carrier_last_30d": ("carrier", "avg_delay"),
    "pct_severe_carrier_last_30d": ("carrier", "pct_severe"),
    "avg_delay_origin_last_30d": ("origin", "avg_delay"),
    "pct_severe_origin_hour_last_30d": ("origin_hour", "pct_severe"),
    "avg_delay_route_last_30d": ("route", "avg_delay"),
}


def keys(df: pd.DataFrame) -> pd.DataFrame:
    """Grouping keys as strings, built the same way in training and at the API."""
    origin = df["ORIGIN"].astype(str)
    hour = (pd.to_numeric(df["CRS_DEP_TIME"]) // 100).astype("Int64").astype(str)
    return pd.DataFrame(
        {
            "carrier": df["OP_UNIQUE_CARRIER"].astype(str),
            "origin": origin,
            "origin_hour": origin + "|" + hour,
            "route": origin + "|" + df["DEST"].astype(str),
        },
        index=df.index,
    )


def _sums(k: pd.Series, delay: pd.Series) -> pd.DataFrame:
    """Columns to add up: delay minutes, severe flights and flights."""
    return pd.DataFrame(
        {"key": k, "delay": delay, "severe": delay >= SEVERE, "n": delay.notna()}
    )


def _stats(sums: pd.DataFrame) -> pd.DataFrame:
    """Sums -> mean delay and share of severe flights.

    NaN when the window has fewer than MIN_FLIGHTS flights (including none).
    """
    stats = pd.DataFrame(
        {
            "avg_delay": sums["delay"] / sums["n"],
            "pct_severe": sums["severe"] / sums["n"],
        },
        index=sums.index,
    )
    return stats.where(sums["n"] >= MIN_FLIGHTS)


def rolling_stats(df: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    """The FEATURES of each flight, over the `days` days before its date.

    Needs ARR_DELAY, so it only runs on training data. Per key, flights are
    summed per day, and a time window with closed="left" adds up the days
    [t - days, t). A key with fewer than MIN_FLIGHTS flights in that window
    gets NaN, which LightGBM treats as missing.
    """
    date = pd.to_datetime(df["FL_DATE"]).dt.normalize()
    out = {}
    for key, k in keys(df).items():
        daily = (
            _sums(k, df["ARR_DELAY"])
            .assign(FL_DATE=date)
            .groupby(["key", "FL_DATE"], as_index=False)
            .sum()
            .sort_values("FL_DATE")
        )
        past = (
            daily.groupby("key")
            .rolling(f"{days}D", on="FL_DATE", closed="left")[["delay", "severe", "n"]]
            .sum()
        )
        # The index of `past` is (key, FL_DATE): exactly what the merge needs.
        stats = _stats(past).reset_index()
        # A left merge keeps the order of the flights.
        flights = pd.DataFrame({"key": k, "FL_DATE": date})
        merged = flights.merge(stats, on=["key", "FL_DATE"], how="left")
        for feature, (fkey, stat) in FEATURES.items():
            if fkey == key:
                out[feature] = merged[stat].to_numpy()
    return pd.DataFrame(out, index=df.index)[list(FEATURES)]


def snapshot(df: pd.DataFrame, end, days: int = 30) -> dict[str, dict[str, float]]:
    """Per feature, key -> value over the `days` days before `end`.

    The same window a flight on day `end` would get from rolling_stats. Keys
    with fewer than MIN_FLIGHTS flights are left out, so at predict time they
    come out as NaN, like in training. Plain dicts of str -> float, which skops
    saves without extra trusted types.
    """
    date = pd.to_datetime(df["FL_DATE"]).dt.normalize()
    end = pd.Timestamp(end)
    recent = df[(date >= end - pd.Timedelta(days=days)) & (date < end)]
    tables = {}
    for key, k in keys(recent).items():
        stats = _stats(_sums(k, recent["ARR_DELAY"]).groupby("key").sum())
        for feature, (fkey, stat) in FEATURES.items():
            if fkey == key:
                tables[feature] = stats[stat].dropna().to_dict()
    return tables


class HistoryFeatures(TransformerMixin, BaseEstimator):
    """Adds the FEATURES columns; first step of the pipeline (--hist-features).

    fit computes the tables of the last `days` days of the training data.
    fit_transform gives each training flight its own rolling window, which
    needs ARR_DELAY; using the final tables there would show a January flight
    the delays of December. transform (validation, CV, API) only looks keys up
    in the tables, so it does not need ARR_DELAY.
    """

    def __init__(self, days: int = 30):
        self.days = days

    def fit(self, X: pd.DataFrame, y=None):
        last_day = pd.to_datetime(X["FL_DATE"]).max().normalize()
        self.tables_ = snapshot(X, last_day + pd.Timedelta(days=1), self.days)
        return self

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        self.fit(X)
        return X.assign(**rolling_stats(X, self.days))

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        k = keys(X)
        return X.assign(
            **{
                feature: k[key].map(self.tables_[feature]).astype(float)
                for feature, (key, _) in FEATURES.items()
            }
        )
