"""GET /metrics and the counters split by mode.

The counters live in the global Prometheus registry and keep their values
between tests, so each test compares before and after its own requests.
"""

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import serving.app
from serving.app import app
from serving.model import DummyModel

client = TestClient(app)

FLIGHT = {
    "FL_DATE": "2024-01-08",
    "OP_UNIQUE_CARRIER": "9E",
    "ORIGIN": "LGA",
    "DEST": "OMA",
    "CRS_DEP_TIME": 856,
    "CRS_ARR_TIME": 1135,
    "CRS_ELAPSED_TIME": 219.0,
    "DISTANCE": 1148.0,
}


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def classify(mode, flights=3):
    body = {"request_id": "r-1", "instances": [FLIGHT] * flights}
    if mode is not None:
        body["mode"] = mode
    response = client.post("/classify", json=body)
    assert response.status_code == 200
    return response.json()["classifications"]


def test_metrics_endpoint_is_exposed():
    client.get("/health")

    response = client.get("/metrics")

    assert response.status_code == 200
    assert "http_requests_total" in response.text
    assert "laia_flights_classified_total" in response.text


def test_live_and_sandbox_are_counted_apart():
    live_before = value("laia_classify_requests_total", mode="live")
    sandbox_before = value("laia_classify_requests_total", mode="sandbox")

    classify("live")
    classify("sandbox")
    classify("sandbox")

    assert value("laia_classify_requests_total", mode="live") == live_before + 1
    assert value("laia_classify_requests_total", mode="sandbox") == sandbox_before + 2


def test_flights_are_counted_by_predicted_class(monkeypatch):
    # The dummy model always predicts on_time
    monkeypatch.setattr(serving.app, "model", DummyModel())
    before = value("laia_flights_classified_total", mode="live", prediction="on_time")

    predictions = classify("live", flights=5)

    assert predictions == ["on_time"] * 5
    after = value("laia_flights_classified_total", mode="live", prediction="on_time")
    assert after == before + 5


@pytest.mark.parametrize("mode", [None, "test", ""])
def test_missing_or_unknown_mode_is_not_counted_as_live(mode):
    live_before = value("laia_classify_requests_total", mode="live")
    other_before = value("laia_classify_requests_total", mode="other")

    classify(mode)

    assert value("laia_classify_requests_total", mode="live") == live_before
    assert value("laia_classify_requests_total", mode="other") == other_before + 1


def test_labels_are_counted_by_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("LABELS_PATH", str(tmp_path / "labels.jsonl"))
    live_before = value("laia_labels_received_total", mode="live")
    sandbox_before = value("laia_labels_received_total", mode="sandbox")

    client.post("/labels", json={"request_id": "r-1", "mode": "live"})
    client.post("/labels", json={"request_id": "r-2", "mode": "sandbox"})

    assert value("laia_labels_received_total", mode="live") == live_before + 1
    assert value("laia_labels_received_total", mode="sandbox") == sandbox_before + 1


def test_labels_store_failure_is_counted(monkeypatch):
    def broken_save(payload):
        raise OSError("disk full")

    monkeypatch.setattr(serving.app, "save_labels", broken_save)
    before = value("laia_labels_store_errors_total")

    response = client.post("/labels", json={"request_id": "r-1", "mode": "live"})

    assert response.status_code == 200
    assert value("laia_labels_store_errors_total") == before + 1


def test_metrics_scrapes_are_not_counted_as_traffic():
    client.get("/metrics")

    response = client.get("/metrics")

    assert 'handler="/metrics"' not in response.text


def test_latency_buckets_reach_the_5_second_alert():
    # Review of #39: with the default buckets (up to 1 s) the p95 could never
    # pass 1 s, so the LatencyRegression alert (p95 > 5 s) never fired
    client = TestClient(app)
    client.get("/health")
    text = client.get("/metrics").text

    buckets = [
        line
        for line in text.splitlines()
        if line.startswith("http_request_duration_seconds_bucket")
        and 'handler="/health"' in line
    ]
    assert any('le="5.0"' in line for line in buckets)
    assert any('le="10.0"' in line for line in buckets)
