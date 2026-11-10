import pandas as pd

from serving.model import DummyModel, load_model

CLASSES = {"on_time", "moderate_delay", "severe_delay"}


def test_dummy_model_returns_on_time_for_every_flight():
    flights = pd.DataFrame({"ORIGIN": ["JFK", "SFO", "ORD"]})

    assert DummyModel().predict(flights) == ["on_time", "on_time", "on_time"]


def test_dummy_model_handles_empty_input():
    assert DummyModel().predict(pd.DataFrame()) == []


def test_load_model_without_path_uses_dummy(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)

    assert isinstance(load_model(), DummyModel)


def test_load_model_with_empty_folder_uses_dummy(tmp_path):
    assert isinstance(load_model(str(tmp_path)), DummyModel)


def test_load_model_loads_trained_pipeline(trained_model_path, ci_flights):
    model = load_model(str(trained_model_path))

    predictions = model.predict(ci_flights)
    assert len(predictions) == len(ci_flights)
    assert set(predictions) <= CLASSES
