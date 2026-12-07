import pandas as pd
import pytest

from pipeline.data import CLASSES, ci_sample, make_target, temporal_split, time_folds
from pipeline.features import CATEGORICAL, NUMERIC, add_features


def test_target_boundaries():
    delays = pd.Series([-30, 14.9, 15, 59.9, 60, 300])
    assert make_target(delays).tolist() == [
        "on_time",
        "on_time",
        "moderate_delay",
        "moderate_delay",
        "severe_delay",
        "severe_delay",
    ]


def _fake():
    dates = pd.date_range("2022-01-01", "2023-12-31", freq="D")
    df = pd.DataFrame({"FL_DATE": dates.repeat(4)})
    df["target"] = pd.Categorical(
        [CLASSES[i % 3] for i in range(len(df))], categories=CLASSES
    )
    return df


def test_temporal_split_is_disjoint_and_ordered():
    train, val, test = temporal_split(_fake())
    assert train["FL_DATE"].max() < val["FL_DATE"].min()
    assert val["FL_DATE"].max() < test["FL_DATE"].min()
    assert train["FL_DATE"].dt.year.eq(2022).all()
    assert val["FL_DATE"].min() == pd.Timestamp("2023-01-01")
    assert val["FL_DATE"].max() == pd.Timestamp("2023-06-30")
    assert test["FL_DATE"].min() == pd.Timestamp("2023-07-01")


def test_time_folds_train_on_the_past_and_stop_before_test():
    folds = list(time_folds(_fake()))
    assert [f[0] for f in folds] == list(
        pd.date_range("2023-02-01", periods=5, freq="30D")
    )
    for start, train, val in folds:
        # training only sees flights before the window it is validated on
        assert train["FL_DATE"].max() < start == val["FL_DATE"].min()
        assert val["FL_DATE"].nunique() == 30
    # consecutive windows, no overlap, and nothing from the test split
    for (_, _, a), (_, _, b) in zip(folds, folds[1:]):
        assert a["FL_DATE"].max() < b["FL_DATE"].min()
    assert folds[-1][2]["FL_DATE"].max() == pd.Timestamp("2023-06-30")


def test_ci_sample_50_per_month_all_classes():
    s = ci_sample(_fake())
    per_month = s.groupby(s["FL_DATE"].dt.to_period("M"))
    assert per_month.size().eq(50).all()
    assert per_month["target"].nunique().eq(3).all()


def test_ci_sample_fails_loudly_when_a_class_is_too_rare():
    df = _fake()
    df = df[~((df["FL_DATE"].dt.month == 3) & (df["target"] == "severe_delay"))]
    with pytest.raises(ValueError, match="2022-03"):
        ci_sample(df)


def test_features_handle_missing_optional_fields():
    raw = pd.DataFrame(
        {
            "FL_DATE": ["2025-05-15"],
            "OP_UNIQUE_CARRIER": ["ZZ"],
            "ORIGIN": ["XXX"],
            "DEST": ["YYY"],
            "CRS_DEP_TIME": [None],
            "CRS_ARR_TIME": [1352],
            "DISTANCE": [None],
            "CRS_ELAPSED_TIME": [88.0],
        }
    )
    out = add_features(raw)
    assert list(out.columns) == CATEGORICAL + NUMERIC
    assert out.loc[0, "ARR_HOUR"] == 13
    assert out["DEP_HOUR"].isna().all()
