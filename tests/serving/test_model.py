import pandas as pd

from serving.model import DummyModel


def test_dummy_model_returns_on_time_for_every_flight():
    flights = pd.DataFrame({"ORIGIN": ["JFK", "SFO", "ORD"]})

    assert DummyModel().predict(flights) == ["on_time", "on_time", "on_time"]


def test_dummy_model_handles_empty_input():
    assert DummyModel().predict(pd.DataFrame()) == []
