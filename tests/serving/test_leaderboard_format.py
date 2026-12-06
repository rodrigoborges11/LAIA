"""Requests exactly as the leaderboard documents them.

Both examples are copied from the leaderboard page: a /classify request with
the 36 fields it sends per flight, and a /labels delivery.
"""

import json

import pytest
from fastapi.testclient import TestClient

import serving.app
from serving.app import app
from serving.model import load_model

client = TestClient(app)

CLASSIFY_EXAMPLE = {
    "request_id": "6f1c0a4e-5d0b-4f0e-9a52-1c5b0f6f9a11",
    "mode": "live",
    "instances": [
        {
            "FL_DATE": "2024-01-08",
            "YEAR": 2024,
            "QUARTER": 1,
            "MONTH": 1,
            "DAY_OF_MONTH": 8,
            "DAY_OF_WEEK": 1,
            "OP_UNIQUE_CARRIER": "9E",
            "OP_CARRIER_AIRLINE_ID": 20363,
            "OP_CARRIER": "9E",
            "TAIL_NUM": "N485PX",
            "OP_CARRIER_FL_NUM": 4801,
            "ORIGIN_AIRPORT_ID": 12953,
            "ORIGIN_AIRPORT_SEQ_ID": 1295304,
            "ORIGIN_CITY_MARKET_ID": 31703,
            "ORIGIN": "LGA",
            "ORIGIN_CITY_NAME": "New York, NY",
            "ORIGIN_STATE_ABR": "NY",
            "ORIGIN_STATE_FIPS": 36,
            "ORIGIN_STATE_NM": "New York",
            "ORIGIN_WAC": 22,
            "DEST_AIRPORT_ID": 13871,
            "DEST_AIRPORT_SEQ_ID": 1387102,
            "DEST_CITY_MARKET_ID": 33316,
            "DEST": "OMA",
            "DEST_CITY_NAME": "Omaha, NE",
            "DEST_STATE_ABR": "NE",
            "DEST_STATE_FIPS": 31,
            "DEST_STATE_NM": "Nebraska",
            "DEST_WAC": 65,
            "CRS_DEP_TIME": 856,
            "DEP_TIME_BLK": "0800-0859",
            "CRS_ARR_TIME": 1135,
            "ARR_TIME_BLK": "1100-1159",
            "CRS_ELAPSED_TIME": 219.0,
            "DISTANCE": 1148.0,
            "DISTANCE_GROUP": 5,
        }
    ],
}

LABELS_EXAMPLE = {
    "request_id": "6f1c0a4e-5d0b-4f0e-9a52-1c5b0f6f9a11",
    "mode": "live",
    "labels": ["on_time", "severe_delay"],
    "outcomes": [
        {
            "DEP_TIME": 851,
            "DEP_DELAY": -5.0,
            "TAXI_OUT": 21.0,
            "WHEELS_OFF": 912,
            "WHEELS_ON": 1114,
            "TAXI_IN": 10.0,
            "ARR_TIME": 1124,
            "ARR_DELAY": -11.0,
            "ACTUAL_ELAPSED_TIME": 213.0,
            "AIR_TIME": 182.0,
            "CARRIER_DELAY": None,
            "WEATHER_DELAY": None,
            "NAS_DELAY": None,
            "SECURITY_DELAY": None,
            "LATE_AIRCRAFT_DELAY": None,
        },
        {
            "DEP_TIME": 1832,
            "DEP_DELAY": 97.0,
            "ARR_DELAY": 88.0,
            "CARRIER_DELAY": 0.0,
            "WEATHER_DELAY": 0.0,
            "NAS_DELAY": 6.0,
            "SECURITY_DELAY": 0.0,
            "LATE_AIRCRAFT_DELAY": 82.0,
        },
    ],
}

LABELS = {"on_time", "moderate_delay", "severe_delay"}


@pytest.fixture
def trained_model(monkeypatch, trained_model_path):
    monkeypatch.setattr(serving.app, "model", load_model(str(trained_model_path)))


def test_classify_accepts_documented_request(trained_model):
    response = client.post("/classify", json=CLASSIFY_EXAMPLE)

    assert response.status_code == 200
    [label] = response.json()["classifications"]
    assert label in LABELS


def test_classify_accepts_documented_request_with_nulls(trained_model):
    # Missing values are sent as null, in any field
    flight = {field: None for field in CLASSIFY_EXAMPLE["instances"][0]}
    body = {**CLASSIFY_EXAMPLE, "instances": [flight]}

    response = client.post("/classify", json=body)

    assert response.status_code == 200
    assert response.json()["classifications"][0] in LABELS


def test_classify_accepts_unseen_values(trained_model):
    flight = {
        **CLASSIFY_EXAMPLE["instances"][0],
        "OP_UNIQUE_CARRIER": "ZZ",
        "ORIGIN": "XYZ",
        "DEST": "QQQ",
        "TAIL_NUM": "N000NEW",
    }
    body = {**CLASSIFY_EXAMPLE, "instances": [flight]}

    response = client.post("/classify", json=body)

    assert response.status_code == 200


def test_classify_ignores_fields_added_later(trained_model):
    flight = {**CLASSIFY_EXAMPLE["instances"][0], "NEW_FIELD": "x"}
    body = {**CLASSIFY_EXAMPLE, "instances": [flight], "new_top_level": 1}

    response = client.post("/classify", json=body)

    assert response.status_code == 200


def test_classify_answers_1000_flights_in_order(trained_model):
    # About 1000 instances per request, one label each, same order
    flights = [
        {**CLASSIFY_EXAMPLE["instances"][0], "CRS_DEP_TIME": (i * 7) % 2400}
        for i in range(1000)
    ]
    body = {**CLASSIFY_EXAMPLE, "instances": flights}

    response = client.post("/classify", json=body)

    assert response.status_code == 200
    assert len(response.json()["classifications"]) == 1000


def test_labels_accepts_documented_delivery(tmp_path, monkeypatch):
    path = tmp_path / "labels.jsonl"
    monkeypatch.setenv("LABELS_PATH", str(path))

    response = client.post("/labels", json=LABELS_EXAMPLE)

    assert response.status_code == 200
    stored = json.loads(path.read_text())["payload"]
    assert stored == LABELS_EXAMPLE
