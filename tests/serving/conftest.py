from pathlib import Path

import mlflow.sklearn
import pandas as pd
import pytest

from pipeline.features import INPUT_COLUMNS
from pipeline.model import SKOPS_TRUSTED_TYPES, build_pipeline

CI_SAMPLE = Path(__file__).parents[1] / "data" / "ci_sample.csv"


@pytest.fixture(scope="session")
def ci_flights() -> pd.DataFrame:
    """CI sample flights, with only the columns the API receives."""
    return pd.read_csv(CI_SAMPLE)[INPUT_COLUMNS]


@pytest.fixture(scope="session")
def trained_model_path(tmp_path_factory) -> Path:
    """A small pipeline trained on the CI sample and saved as an MLflow model,
    in the same format the training script logs (skops)."""
    df = pd.read_csv(CI_SAMPLE)
    pipeline = build_pipeline("lightgbm", n_estimators=20)
    pipeline.fit(df[INPUT_COLUMNS], df["target"])

    model_path = tmp_path_factory.mktemp("mlflow") / "model"
    mlflow.sklearn.save_model(
        pipeline,
        model_path,
        serialization_format="skops",
        skops_trusted_types=SKOPS_TRUSTED_TYPES,
    )
    return model_path
