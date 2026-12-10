import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from pipeline.history import FEATURES as HISTORY_FEATURES

INPUT_COLUMNS = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
]
CATEGORICAL = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
NUMERIC = [
    "MONTH",
    "DAY_OF_WEEK",
    "DAY_OF_MONTH",
    "DEP_HOUR",
    "ARR_HOUR",
    "DISTANCE",
    "CRS_ELAPSED_TIME",
]


# Wide enough that every date in the data or in a request has a holiday on
# both sides; computed once, not per request
HOLIDAYS = (
    USFederalHolidayCalendar()
    .holidays("2015-01-01", "2035-12-31")
    .to_numpy()
    .astype("datetime64[D]")
)


def holiday_days(date: pd.Series) -> np.ndarray:
    """Signed days from the nearest US federal holiday: -2 two days before,
    0 on the day, 1 the day after. NaN without a date."""
    days = date.to_numpy().astype("datetime64[D]")
    i = np.clip(np.searchsorted(HOLIDAYS, days), 1, len(HOLIDAYS) - 1)
    since = (days - HOLIDAYS[i - 1]) / np.timedelta64(1, "D")  # >= 0
    until = (days - HOLIDAYS[i]) / np.timedelta64(1, "D")  # <= 0
    return np.where(since < -until, since, until)


def fit_columns(hist_features: bool = False) -> list[str]:
    """Columns the pipeline is fitted on: ARR_DELAY only feeds the past-window
    stats of HistoryFeatures, and add_features never passes it to the model."""
    return INPUT_COLUMNS + ["ARR_DELAY"] if hist_features else INPUT_COLUMNS


def add_features(
    df: pd.DataFrame, drop: list[str] | None = None, holidays: bool = False
) -> pd.DataFrame:
    """Raw BTS columns (training data or API request) -> model features.

    `drop` removes features for ablation runs, e.g. ["DISTANCE"]. DAY_OF_MONTH
    is still computed although new models leave it out (train.py's default
    --drop): the model in production was saved with a reference to this
    function and still expects it. The
    historical features are kept when HistoryFeatures ran before (--hist-features).
    `holidays` adds HOLIDAY_DAYS (--holidays); off by default for the same reason
    as DAY_OF_MONTH: models saved without it must get the same columns.
    """
    date = pd.to_datetime(df["FL_DATE"])
    return pd.DataFrame(
        {
            # LightGBM remaps categories to the training ones at predict time,
            # so unseen carriers/airports become missing instead of failing.
            **{c: df[c].astype("category") for c in CATEGORICAL},
            "MONTH": date.dt.month,
            "DAY_OF_WEEK": date.dt.day_of_week,
            "DAY_OF_MONTH": date.dt.day,
            "DEP_HOUR": pd.to_numeric(df["CRS_DEP_TIME"]) // 100,
            "ARR_HOUR": pd.to_numeric(df["CRS_ARR_TIME"]) // 100,
            "DISTANCE": pd.to_numeric(df["DISTANCE"]),
            "CRS_ELAPSED_TIME": pd.to_numeric(df["CRS_ELAPSED_TIME"]),
            **{f: df[f] for f in HISTORY_FEATURES if f in df.columns},
            **({"HOLIDAY_DAYS": holiday_days(date)} if holidays else {}),
        },
        index=df.index,
    ).drop(columns=drop or [])
