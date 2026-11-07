import pandas as pd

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


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw BTS columns (training data or API request) -> model features."""
    date = pd.to_datetime(df["FL_DATE"])
    return pd.DataFrame(
        {
            **{c: df[c].astype("object") for c in CATEGORICAL},
            "MONTH": date.dt.month,
            "DAY_OF_WEEK": date.dt.day_of_week,
            "DAY_OF_MONTH": date.dt.day,
            "DEP_HOUR": pd.to_numeric(df["CRS_DEP_TIME"]) // 100,
            "ARR_HOUR": pd.to_numeric(df["CRS_ARR_TIME"]) // 100,
            "DISTANCE": pd.to_numeric(df["DISTANCE"]),
            "CRS_ELAPSED_TIME": pd.to_numeric(df["CRS_ELAPSED_TIME"]),
        },
        index=df.index,
    )
