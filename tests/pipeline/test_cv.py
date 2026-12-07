from pathlib import Path

import pandas as pd
import pytest

from pipeline.cv import cross_validate

CI_SAMPLE = Path(__file__).parents[1] / "data" / "ci_sample.csv"


def test_cross_validate_reports_each_fold_and_summary():
    df = pd.read_csv(CI_SAMPLE, parse_dates=["FL_DATE"])
    m = cross_validate(df, n_estimators=10)
    folds = [m[f"cv_fold_{k}_macro_f1"] for k in range(1, 6)]
    assert set(m) == {f"cv_fold_{k}_macro_f1" for k in range(1, 6)} | {
        "cv_macro_f1_mean",
        "cv_macro_f1_std",
    }
    assert all(0 <= s <= 1 for s in folds)
    assert m["cv_macro_f1_mean"] == pytest.approx(sum(folds) / len(folds))
