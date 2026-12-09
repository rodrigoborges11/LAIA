import logging
import os
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class DummyModel:
    """Fallback when no trained model is available.

    Has the same interface as the real model: receives a DataFrame with the
    raw BTS columns and returns one class per row, in the same order.
    """

    def predict(self, flights: pd.DataFrame) -> list[str]:
        return ["on_time"] * len(flights)


def registered_version(path: str | None = None) -> str | None:
    """Registry version of the model baked into the image, or None.

    build.yml writes it next to the model (registered_version.txt); it is
    stored with each prediction so the F1 can be split by model version.
    """
    path = path or os.getenv("MODEL_PATH")
    version_file = Path(path) / "registered_version.txt" if path else None
    if version_file is None or not version_file.is_file():
        return None
    return version_file.read_text().strip() or None


def load_model(path: str | None = None):
    """Loads the MLflow model in MODEL_PATH, or the dummy model if there is none.

    The model is an MLflow sklearn model (the pipeline from pipeline.model), so
    it receives the raw BTS columns. It is loaded with mlflow.sklearn rather than
    mlflow.pyfunc, which would enforce the logged signature on the input types.
    """
    path = path or os.getenv("MODEL_PATH")
    if not path or not (Path(path) / "MLmodel").exists():
        logger.warning("No MLflow model at %r, using the dummy model", path)
        return DummyModel()

    import mlflow.sklearn

    logger.info("Loading MLflow model from %s", path)
    return mlflow.sklearn.load_model(path)
