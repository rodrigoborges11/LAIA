from pathlib import Path

import pandas as pd

from pipeline.history import rolling_stats

CI_SAMPLE = Path(__file__).parents[1] / "data" / "ci_sample.csv"


def _flights(rows):
    """One carrier and one route, so every feature sees the same flights."""
    return pd.DataFrame(rows, columns=["FL_DATE", "ARR_DELAY"]).assign(
        OP_UNIQUE_CARRIER="AA", ORIGIN="JFK", DEST="LAX", CRS_DEP_TIME=830
    )


def test_rolling_stats_use_only_the_30_days_before():
    df = _flights(
        [
            ("2023-01-01", 10),
            ("2023-01-02", 70),
            ("2023-01-03", 0),
            ("2023-02-02", 0),
        ]
    )
    h = rolling_stats(df)
    assert h.loc[0].isna().all()  # nothing before the first day
    # Jan 3 sees Jan 1 and 2, but not its own flight.
    assert h.loc[2, "avg_delay_carrier_last_30d"] == 40
    assert h.loc[2, "pct_severe_carrier_last_30d"] == 0.5
    # Feb 2 sees Jan 3 .. Feb 1: Jan 2 (the 70) is 31 days before, so it is out.
    assert h.loc[3, "avg_delay_route_last_30d"] == 0


def test_delays_from_day_t_onwards_do_not_change_features_up_to_t():
    df = pd.read_csv(CI_SAMPLE, parse_dates=["FL_DATE"])
    t = pd.Timestamp("2023-03-15")
    changed = df.assign(ARR_DELAY=df["ARR_DELAY"].where(df["FL_DATE"] < t, 999))
    before, after = rolling_stats(df), rolling_stats(changed)
    upto = df["FL_DATE"] <= t
    pd.testing.assert_frame_equal(before[upto], after[upto])
    # Sanity check that the change is visible at all: later flights do see it.
    assert not before[~upto].equals(after[~upto])
