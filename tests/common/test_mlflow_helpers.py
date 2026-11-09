import contextlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from common.mlflow_utils import log_training_run

PROMOTE_PATH = (
    Path(__file__).resolve().parents[2] / "model-promotion" / "promote_model.py"
)
spec = importlib.util.spec_from_file_location("promote_model", PROMOTE_PATH)
promote_model_module = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(promote_model_module)
promote_model = promote_model_module.promote_model


class DummyLGBMModel:
    pass


def test_log_training_run_uses_explicit_lightgbm_types(monkeypatch):
    captured = {}

    def fake_set_tracking_uri(uri):
        captured["tracking_uri"] = uri

    def fake_set_experiment(name):
        captured["experiment_name"] = name

    @contextlib.contextmanager
    def fake_start_run():
        yield SimpleNamespace(info=SimpleNamespace(run_id="run-123"))

    def fake_set_tags(tags):
        captured["tags"] = tags

    def fake_log_params(params):
        captured["params"] = params

    def fake_log_metrics(metrics):
        captured["metrics"] = metrics

    def fake_sklearn_log_model(**kwargs):
        captured["trusted_types"] = kwargs["skops_trusted_types"]
        captured["registered_model_name"] = kwargs["registered_model_name"]

    monkeypatch.setattr(mlflow, "set_tracking_uri", fake_set_tracking_uri)
    monkeypatch.setattr(mlflow, "set_experiment", fake_set_experiment)
    monkeypatch.setattr(mlflow, "start_run", fake_start_run)
    monkeypatch.setattr(mlflow, "set_tags", fake_set_tags)
    monkeypatch.setattr(mlflow, "log_params", fake_log_params)
    monkeypatch.setattr(mlflow, "log_metrics", fake_log_metrics)
    monkeypatch.setattr(mlflow.sklearn, "log_model", fake_sklearn_log_model)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.local")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "flight-delay-severity")
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "flight-delay-classifier")

    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array(["on_time", "moderate_delay"])

    log_training_run(
        DummyLGBMModel(),
        {"n_estimators": 10},
        {"macro_f1": 0.42},
        None,
        X,
        y,
        git_sha="abc123",
        dvc_data_version="dvc-001",
        split_info={"train": "2022", "val": "2023"},
        register_model=True,
    )

    assert captured["trusted_types"] == [
        "lightgbm.sklearn.LGBMClassifier",
        "lightgbm.basic.Booster",
        "collections.OrderedDict",
    ]
    assert captured["registered_model_name"] == "flight-delay-classifier"


def test_log_training_run_falls_back_to_lightgbm_logger(monkeypatch):
    captured = {}

    @contextlib.contextmanager
    def fake_start_run():
        yield SimpleNamespace(info=SimpleNamespace(run_id="run-456"))

    def fake_set_tags(tags):
        captured["tags"] = tags

    def fake_sklearn_log_model(**kwargs):
        raise TypeError("skops trusted type mismatch")

    def fake_lightgbm_log_model(**kwargs):
        captured["fallback"] = kwargs["registered_model_name"]

    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(mlflow, "set_experiment", lambda name: None)
    monkeypatch.setattr(mlflow, "start_run", fake_start_run)
    monkeypatch.setattr(mlflow, "set_tags", fake_set_tags)
    monkeypatch.setattr(mlflow, "log_params", lambda params: None)
    monkeypatch.setattr(mlflow, "log_metrics", lambda metrics: None)
    monkeypatch.setattr(mlflow.sklearn, "log_model", fake_sklearn_log_model)
    monkeypatch.setattr(
        mlflow,
        "lightgbm",
        SimpleNamespace(log_model=fake_lightgbm_log_model),
        raising=False,
    )

    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array(["on_time", "moderate_delay"])

    log_training_run(
        DummyLGBMModel(),
        {"n_estimators": 10},
        {"macro_f1": 0.42},
        None,
        X,
        y,
        register_model=True,
    )

    assert captured["fallback"] == "flight-delay-classifier"


def test_list_model_aliases_returns_entries_for_registry(monkeypatch):
    class DummyClient:
        def search_model_versions(self, filter_string):
            return [
                SimpleNamespace(version="1", aliases=["staging"]),
                SimpleNamespace(version="2", aliases=["production"]),
            ]

    monkeypatch.setattr(
        promote_model_module,
        "MlflowClient",
        lambda tracking_uri=None: DummyClient(),
    )

    entries = promote_model_module.list_model_aliases(
        model_name="flight-delay-classifier",
        tracking_uri="http://mlflow.local",
    )

    assert entries == [
        {"version": "1", "aliases": ["staging"]},
        {"version": "2", "aliases": ["production"]},
    ]


def test_promote_model_raises_specific_error_for_missing_alias(monkeypatch):
    class DummyClient:
        def get_model_version_by_alias(self, model_name, alias):
            raise MlflowException("No model found", error_code=RESOURCE_DOES_NOT_EXIST)

    monkeypatch.setattr(
        promote_model_module,
        "MlflowClient",
        lambda tracking_uri=None: DummyClient(),
    )

    with pytest.raises(RuntimeError, match="Alias 'staging' não existe"):
        promote_model(
            from_alias="staging",
            to_alias="production",
            model_name="flight-delay-classifier",
        )
