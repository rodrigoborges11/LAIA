from pathlib import Path

import numpy as np
import pandas as pd

# Monthly PREZIP files use different names from the BTS field-selection page,
# which is what the evaluation (and the API) sends.
COLUMNS = {
    "FlightDate": "FL_DATE",
    "Reporting_Airline": "OP_UNIQUE_CARRIER",
    "Tail_Number": "TAIL_NUM",
    "Flight_Number_Reporting_Airline": "OP_CARRIER_FL_NUM",
    "Origin": "ORIGIN",
    "OriginState": "ORIGIN_STATE_ABR",
    "Dest": "DEST",
    "DestState": "DEST_STATE_ABR",
    "CRSDepTime": "CRS_DEP_TIME",
    "CRSArrTime": "CRS_ARR_TIME",
    "CRSElapsedTime": "CRS_ELAPSED_TIME",
    "Distance": "DISTANCE",
    "ArrDelay": "ARR_DELAY",
    "Cancelled": "CANCELLED",
    "Diverted": "DIVERTED",
}
CATEGORICAL = [
    "OP_UNIQUE_CARRIER",
    "TAIL_NUM",
    "ORIGIN",
    "ORIGIN_STATE_ABR",
    "DEST",
    "DEST_STATE_ABR",
]
DTYPES = {
    **{c: "category" for c in CATEGORICAL},
    "OP_CARRIER_FL_NUM": "int16",
    "CRS_DEP_TIME": "int16",
    "CRS_ARR_TIME": "int16",
    "CRS_ELAPSED_TIME": "float32",
    "DISTANCE": "float32",
    "ARR_DELAY": "float32",
    "CANCELLED": "float32",
    "DIVERTED": "float32",
}
CLASSES = ["on_time", "moderate_delay", "severe_delay"]


def make_target(arr_delay: pd.Series) -> pd.Series:
    return pd.cut(arr_delay, [-np.inf, 15, 60, np.inf], right=False, labels=CLASSES)


def load_month(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=list(COLUMNS), engine="pyarrow").rename(
        columns=COLUMNS
    )
    df = df.astype(DTYPES)
    df["FL_DATE"] = pd.to_datetime(df["FL_DATE"])
    keep = (df["CANCELLED"] == 0) & (df["DIVERTED"] == 0) & df["ARR_DELAY"].notna()
    df = df[keep].drop(columns=["CANCELLED", "DIVERTED"])
    df["target"] = make_target(df["ARR_DELAY"])
    return df


def load_raw(paths: list[Path]) -> pd.DataFrame:
    parts = [load_month(p) for p in paths]
    # Categories differ per month; align them or concat falls back to object.
    for c in CATEGORICAL:
        cats = pd.api.types.union_categoricals([p[c] for p in parts]).categories
        for p in parts:
            p[c] = p[c].cat.set_categories(cats)
    return pd.concat(parts, ignore_index=True)


def temporal_split(
    df: pd.DataFrame, val_start: str = "2023-01-01", test_start: str = "2023-07-01"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = df["FL_DATE"]
    return (
        df[d < val_start],
        df[(d >= val_start) & (d < test_start)],
        df[d >= test_start],
    )


def _months(df: pd.DataFrame) -> pd.Series:
    return df["FL_DATE"].dt.to_period("M")


def ci_sample(
    df: pd.DataFrame, per_month: int = 50, min_per_class: int = 5, seed: int = 42
) -> pd.DataFrame:
    parts = []
    for _, month in df.groupby(_months(df)):
        share = month["target"].value_counts(normalize=True).reindex(CLASSES)
        free = per_month - min_per_class * len(CLASSES)
        n = (share * free).round().astype(int) + min_per_class
        n[n.idxmax()] += per_month - n.sum()
        for cls, k in n.items():
            parts.append(month[month["target"] == cls].sample(k, random_state=seed))
    return pd.concat(parts, ignore_index=True)


def dev_sample(df: pd.DataFrame, frac: float = 0.01, seed: int = 42) -> pd.DataFrame:
    groups = df.groupby([_months(df), "target"], observed=True)
    return groups.sample(frac=frac, random_state=seed).reset_index(drop=True)
