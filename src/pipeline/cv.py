"""Temporal cross-validation: the same pipeline, refit on each date fold."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.metrics import compute_classification_metrics
from pipeline.data import time_folds
from pipeline.features import INPUT_COLUMNS, fit_columns
from pipeline.model import build_pipeline


def cross_validate(
    df: pd.DataFrame,
    model: str = "lightgbm",
    drop: list[str] | None = None,
    end: str = "2023-07-01",
    hist_features: bool = False,
    holidays: bool = False,
    **params,
) -> dict[str, float]:
    """Macro-F1 per fold plus mean and std, under the names the quality gate reads.

    `end` is the start of the test split: every fold validates before it.
    """
    scores = []
    for _, train, val in time_folds(df, end=end):
        pipe = build_pipeline(
            model, drop=drop, hist_features=hist_features, holidays=holidays, **params
        )
        pipe.fit(train[fit_columns(hist_features)], train["target"].astype(str))
        # Same metric definition as the main validation run.
        metrics, figure = compute_classification_metrics(
            val["target"].astype(str), pipe.predict(val[INPUT_COLUMNS])
        )
        plt.close(figure)  # only the macro-F1 is needed here
        scores.append(metrics["macro_f1"])
    return {
        **{f"cv_fold_{k}_macro_f1": s for k, s in enumerate(scores, start=1)},
        "cv_macro_f1_mean": float(np.mean(scores)),
        "cv_macro_f1_std": float(np.std(scores)),
    }
