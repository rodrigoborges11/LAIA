from pathlib import Path

import pandas as pd
import skops.io

from pipeline.data import CLASSES
from pipeline.features import INPUT_COLUMNS, fit_columns
from pipeline.history import FEATURES, HistoryFeatures, rolling_stats
from pipeline.model import SKOPS_TRUSTED_TYPES, build_pipeline

CI_SAMPLE = Path(__file__).parents[1] / "data" / "ci_sample.csv"


def _flights(*days):
    """(date, delay, number of flights) per day; one carrier and one route,
    so every feature sees the same flights."""
    rows = [(date, delay) for date, delay, n in days for _ in range(n)]
    return pd.DataFrame(rows, columns=["FL_DATE", "ARR_DELAY"]).assign(
        OP_UNIQUE_CARRIER="AA", ORIGIN="JFK", DEST="LAX", CRS_DEP_TIME=830
    )


def test_rolling_stats_use_only_the_30_days_before():
    df = _flights(
        ("2023-01-01", 10, 10),
        ("2023-01-02", 70, 10),
        ("2023-01-03", 0, 10),
        ("2023-02-02", 0, 1),
    )
    # Flights of the same day get the same features: keep one row per day.
    h = rolling_stats(df).groupby(df["FL_DATE"]).first()
    assert h.loc["2023-01-01"].isna().all()  # nothing before the first day
    # Jan 3 sees Jan 1 and 2 (20 flights), but not its own flights.
    assert h.loc["2023-01-03", "avg_delay_carrier_last_30d"] == 40
    assert h.loc["2023-01-03", "pct_severe_carrier_last_30d"] == 0.5
    # Feb 2 sees Jan 3 .. Feb 1: Jan 2 (the 70s) is 31 days before, so it is out.
    assert h.loc["2023-02-02", "avg_delay_route_last_30d"] == 0


def test_fewer_than_10_flights_in_the_window_give_nan():
    nine = rolling_stats(_flights(("2023-01-01", 5, 9), ("2023-01-02", 0, 1)))
    ten = rolling_stats(_flights(("2023-01-01", 5, 10), ("2023-01-02", 0, 1)))
    assert nine.iloc[-1].isna().all()
    assert (ten.iloc[-1] == [5, 0, 5, 0, 5]).all()


def test_delays_from_day_t_onwards_do_not_change_features_up_to_t():
    df = pd.read_csv(CI_SAMPLE, parse_dates=["FL_DATE"])
    t = pd.Timestamp("2023-03-15")
    changed = df.assign(ARR_DELAY=df["ARR_DELAY"].where(df["FL_DATE"] < t, 999))
    before, after = rolling_stats(df), rolling_stats(changed)
    upto = df["FL_DATE"] <= t
    pd.testing.assert_frame_equal(before[upto], after[upto])
    # Sanity check that the change is visible at all: later flights do see it.
    assert not before[~upto].equals(after[~upto])


def test_frozen_tables_give_the_next_day_what_the_rolling_window_would():
    train = _flights(("2023-01-01", 10, 10), ("2023-01-02", 70, 10))
    next_day = _flights(("2023-01-03", 0, 1))
    frozen = HistoryFeatures().fit(train).transform(next_day)
    rolling = rolling_stats(pd.concat([train, next_day], ignore_index=True))
    assert list(frozen[list(FEATURES)].iloc[0]) == list(rolling.iloc[-1])
    assert frozen.loc[0, "avg_delay_carrier_last_30d"] == 40


def test_training_flights_get_their_own_window_not_the_final_tables():
    train = _flights(("2023-01-01", 10, 10), ("2023-01-02", 70, 10))
    seen_in_fit = HistoryFeatures().fit_transform(train)
    # Jan 1 has no past; the final tables (Jan 1-2) would leak Jan 2 into it.
    assert seen_in_fit.loc[0, list(FEATURES)].isna().all()


def test_pipeline_with_hist_features_predicts_without_arr_delay(tmp_path):
    df = pd.read_csv(CI_SAMPLE)
    pipe = build_pipeline(n_estimators=20, hist_features=True)
    pipe.fit(df[fit_columns(True)], df["target"])
    assert set(FEATURES) <= set(pipe[-1].feature_name_)
    assert "ARR_DELAY" not in pipe[-1].feature_name_

    x = df[INPUT_COLUMNS].head(50).copy()  # what the API receives: no ARR_DELAY
    x.loc[0, ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]] = ["ZZ", "XXX", "YYY"]
    pred = pipe.predict(x)
    assert set(pred) <= set(CLASSES)

    path = tmp_path / "model.skops"
    skops.io.dump(pipe, path)
    restored = skops.io.load(path, trusted=SKOPS_TRUSTED_TYPES)
    assert list(restored.predict(x)) == list(pred)
