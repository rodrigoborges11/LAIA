import json

from fastapi.testclient import TestClient

import serving.app
from serving.app import app
from serving.model import load_model

client = TestClient(app)

FLIGHT = {
    "FL_DATE": "2025-05-15",
    "OP_UNIQUE_CARRIER": "AA",
    "ORIGIN": "JFK",
    "DEST": "LAX",
    "CRS_DEP_TIME": 830,
}


def test_health_returns_ok_and_dummy_model_by_default():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "DummyModel"}


def test_health_reports_trained_model(monkeypatch, trained_model_path):
    monkeypatch.setattr(serving.app, "model", load_model(str(trained_model_path)))

    response = client.get("/health")

    assert response.json() == {"status": "ok", "model": "Pipeline"}


def test_classify_returns_one_class_per_flight():
    instances = [FLIGHT, {**FLIGHT, "ORIGIN": "SFO"}, {**FLIGHT, "DEST": "ORD"}]

    response = client.post("/classify", json={"instances": instances})

    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"] * 3}


def test_classify_accepts_bts_date_format():
    flight = {**FLIGHT, "FL_DATE": "1/1/2023 12:00:00 AM"}

    response = client.post("/classify", json={"instances": [flight]})

    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"]}


def test_classify_ignores_extra_fields():
    response = client.post(
        "/classify", json={"instances": [{**FLIGHT, "ARR_DELAY": 42.0}]}
    )

    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"]}


def test_classify_rejects_request_without_instances():
    response = client.post("/classify", json={})

    assert response.status_code == 422


def test_classify_rejects_empty_instances():
    response = client.post("/classify", json={"instances": []})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "instances"]


def test_classify_rejects_flight_missing_required_field():
    flight = {k: v for k, v in FLIGHT.items() if k != "ORIGIN"}

    response = client.post("/classify", json={"instances": [FLIGHT, flight]})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "instances", 1, "ORIGIN"]


def test_classify_rejects_body_that_is_not_json():
    response = client.post(
        "/classify",
        content="not json",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422


def test_classify_rejects_instances_that_is_not_a_list():
    response = client.post("/classify", json={"instances": FLIGHT})

    assert response.status_code == 422


def test_classify_rejects_wrong_type_in_required_field():
    flight = {**FLIGHT, "FL_DATE": "not a date"}

    response = client.post("/classify", json={"instances": [FLIGHT, flight]})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "instances", 1, "FL_DATE"]


def test_classify_rejects_wrong_type_in_optional_field():
    # Group decision: a corrupted field makes the whole record untrustworthy
    flight = {**FLIGHT, "DISTANCE": "abc"}

    response = client.post("/classify", json={"instances": [flight]})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "instances", 0, "DISTANCE"]


def test_classify_accepts_missing_optional_fields():
    required = {
        k: FLIGHT[k] for k in ("FL_DATE", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST")
    }

    response = client.post("/classify", json={"instances": [required]})

    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"]}


def test_classify_with_trained_pipeline(monkeypatch, trained_model_path, ci_flights):
    real_model = load_model(str(trained_model_path))
    monkeypatch.setattr(serving.app, "model", real_model)
    instances = json.loads(ci_flights.to_json(orient="records"))

    response = client.post("/classify", json={"instances": instances})

    assert response.status_code == 200
    expected = [str(p) for p in real_model.predict(ci_flights)]
    assert response.json()["classifications"] == expected


class OriginModel:
    """Test model with a different class per origin airport, to check order."""

    CLASS_BY_ORIGIN = {"JFK": "on_time", "SFO": "moderate_delay", "ORD": "severe_delay"}

    def predict(self, flights):
        return [self.CLASS_BY_ORIGIN[origin] for origin in flights["ORIGIN"]]


def test_classify_preserves_flight_order(monkeypatch):
    monkeypatch.setattr(serving.app, "model", OriginModel())
    origins = ["ORD", "JFK", "SFO", "SFO", "JFK", "ORD", "JFK"]
    instances = [{**FLIGHT, "ORIGIN": origin} for origin in origins]

    response = client.post("/classify", json={"instances": instances})

    assert response.status_code == 200
    expected = [OriginModel.CLASS_BY_ORIGIN[origin] for origin in origins]
    assert response.json()["classifications"] == expected


def test_classify_large_batch(monkeypatch):
    monkeypatch.setattr(serving.app, "model", OriginModel())
    origins = ["JFK", "SFO", "ORD"] * 2000
    instances = [{**FLIGHT, "ORIGIN": origin} for origin in origins]

    response = client.post("/classify", json={"instances": instances})

    assert response.status_code == 200
    classifications = response.json()["classifications"]
    assert len(classifications) == 6000
    assert classifications[:3] == ["on_time", "moderate_delay", "severe_delay"]
    assert classifications[-1] == "severe_delay"


NULLABLE_KEY_FIELDS = ("FL_DATE", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST")


def test_classify_accepts_null_in_key_fields():
    # The leaderboard can send null in any field: answer for every flight
    instances = [{**FLIGHT, field: None} for field in NULLABLE_KEY_FIELDS]

    response = client.post("/classify", json={"instances": instances})

    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"] * 4}


def test_classify_with_trained_pipeline_handles_nulls(
    monkeypatch, trained_model_path, ci_flights
):
    monkeypatch.setattr(serving.app, "model", load_model(str(trained_model_path)))
    flight = json.loads(ci_flights.head(1).to_json(orient="records"))[0]
    all_null = {field: None for field in flight}
    instances = [flight, all_null] + [
        {**flight, field: None} for field in NULLABLE_KEY_FIELDS
    ]

    response = client.post("/classify", json={"instances": instances})

    assert response.status_code == 200
    classifications = response.json()["classifications"]
    assert len(classifications) == len(instances)
    assert set(classifications) <= {"on_time", "moderate_delay", "severe_delay"}


def test_classify_accepts_leaderboard_request():
    # Same shape as the example in the leaderboard email
    body = {"request_id": "abc-123", "mode": "live", "instances": [FLIGHT]}

    response = client.post("/classify", json=body)

    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"]}


def test_classify_accepts_sandbox_mode():
    body = {"request_id": "abc-123", "mode": "sandbox", "instances": [FLIGHT]}

    response = client.post("/classify", json=body)

    assert response.status_code == 200


def test_classify_accepts_unknown_mode_and_logs_it(caplog):
    # An unexpected mode must not cost a scored batch: answer and warn
    body = {"request_id": "abc-123", "mode": "test", "instances": [FLIGHT]}

    with caplog.at_level("WARNING", logger="serving.app"):
        response = client.post("/classify", json=body)

    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"]}
    assert "unknown mode 'test'" in caplog.text


def test_classify_does_not_warn_for_known_modes(caplog):
    with caplog.at_level("WARNING", logger="serving.app"):
        for mode in ("sandbox", "live"):
            client.post("/classify", json={"mode": mode, "instances": [FLIGHT]})

    assert "unknown mode" not in caplog.text
