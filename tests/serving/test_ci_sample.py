import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from serving.app import app

CI_SAMPLE = Path(__file__).parents[1] / "data" / "ci_sample.csv"
CLASSES = {"on_time", "moderate_delay", "severe_delay"}

client = TestClient(app)


def load_instances() -> list[dict]:
    # ARR_DELAY and target are only known after the flight, so they are never sent
    flights = pd.read_csv(CI_SAMPLE).drop(
        columns=["ARR_DELAY", "target"], errors="ignore"
    )
    # to_json turns NaN into null, as in a real JSON request
    return json.loads(flights.to_json(orient="records"))


def test_classify_accepts_every_ci_sample_flight():
    instances = load_instances()

    response = client.post("/classify", json={"instances": instances})

    assert response.status_code == 200
    classifications = response.json()["classifications"]
    assert len(instances) > 0
    assert len(classifications) == len(instances)
    assert set(classifications) <= CLASSES
