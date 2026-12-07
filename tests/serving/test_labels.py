import json

import pytest
from fastapi.testclient import TestClient

from serving.app import app
from serving.labels import save_labels

client = TestClient(app)

# Fields named in the leaderboard email; the exact content of labels and
# outcomes is stored as it arrives
PAYLOAD = {
    "request_id": "abc-123",
    "mode": "sandbox",
    "labels": ["on_time", "severe_delay"],
    "outcomes": [
        {"ARR_DELAY": 3.0, "TAXI_IN": 5.0},
        {"ARR_DELAY": 75.0, "TAXI_IN": 9.0},
    ],
}


@pytest.fixture
def labels_file(tmp_path, monkeypatch):
    path = tmp_path / "labels.jsonl"
    monkeypatch.setenv("LABELS_PATH", str(path))
    return path


def read_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_labels_returns_200_and_stores_payload(labels_file):
    response = client.post("/labels", json=PAYLOAD)

    assert response.status_code == 200
    [record] = read_records(labels_file)
    assert record["payload"] == PAYLOAD
    assert "received_at" in record


def test_labels_keeps_sandbox_and_live_apart(labels_file):
    client.post("/labels", json=PAYLOAD)
    client.post("/labels", json={**PAYLOAD, "mode": "live"})

    modes = [r["payload"]["mode"] for r in read_records(labels_file)]
    assert modes == ["sandbox", "live"]


def test_labels_returns_200_for_body_that_is_not_json(labels_file):
    response = client.post(
        "/labels", content="not json", headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 200
    assert not labels_file.exists()


def test_labels_returns_200_for_unexpected_format(labels_file):
    response = client.post("/labels", json=["unexpected", "list"])

    assert response.status_code == 200
    assert read_records(labels_file)[0]["payload"] == ["unexpected", "list"]


def test_labels_returns_200_when_storage_fails(tmp_path, monkeypatch):
    # A directory where the file should be makes the write fail
    path = tmp_path / "labels.jsonl"
    path.mkdir()
    monkeypatch.setenv("LABELS_PATH", str(path))

    response = client.post("/labels", json=PAYLOAD)

    assert response.status_code == 200


def test_save_labels_appends_one_line_per_payload(tmp_path):
    path = tmp_path / "sub" / "labels.jsonl"

    save_labels({"request_id": "a"}, path)
    save_labels({"request_id": "b"}, path)

    ids = [r["payload"]["request_id"] for r in read_records(path)]
    assert ids == ["a", "b"]


def test_labels_warns_when_request_id_is_missing(labels_file, caplog):
    with caplog.at_level("WARNING", logger="serving.app"):
        response = client.post("/labels", json=["unexpected", "list"])

    assert response.status_code == 200
    assert "no request_id" in caplog.text


def test_labels_does_not_warn_for_documented_payload(labels_file, caplog):
    with caplog.at_level("WARNING", logger="serving.app"):
        client.post("/labels", json=PAYLOAD)

    assert "no request_id" not in caplog.text
