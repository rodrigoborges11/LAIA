import time

import pytest
from fastapi.testclient import TestClient

import serving.app
from serving import contract_tests as ct
from serving.app import app
from serving.model import load_model

client = TestClient(app)


def app_sender(method: str, path: str, body: bytes | None) -> ct.Response:
    """Sends the request to the app in-process instead of over HTTP."""
    start = time.perf_counter()
    r = client.request(
        method, path, content=body, headers={"Content-Type": "application/json"}
    )
    try:
        parsed = r.json()
    except ValueError:
        parsed = None
    return ct.Response(r.status_code, parsed, time.perf_counter() - start)


@pytest.fixture
def flights():
    return ct.load_flights()


@pytest.fixture
def trained_app(monkeypatch, trained_model_path):
    monkeypatch.setattr(serving.app, "model", load_model(str(trained_model_path)))


def test_load_flights_sends_only_api_columns_as_json_types(flights):
    assert len(flights) == 1200
    assert "ARR_DELAY" not in flights[0] and "target" not in flights[0]
    assert isinstance(flights[0]["DISTANCE"], float)


def test_all_checks_pass_with_a_trained_model(trained_app, flights):
    checks = ct.run_checks(app_sender, flights)

    assert [c.name for c in checks if not c.passed] == []


def test_dummy_model_fails_health_and_classes(flights):
    # The image started without a model: it must not reach production
    checks = {c.name: c for c in ct.run_checks(app_sender, flights)}

    assert not checks["health"].passed
    assert "DummyModel" in checks["health"].details
    assert not checks["three_classes"].passed


def test_malformed_requests_never_get_5xx_from_the_api(flights):
    check = ct.check_robustness(app_sender, flights[0], n=50)

    assert check.passed, check.details


def test_robustness_reports_a_5xx():
    def broken(method, path, body):
        return ct.Response(500, None, 0.01)

    check = ct.check_robustness(broken, {"FL_DATE": "2023-01-01"}, n=10)

    assert not check.passed
    assert "10 5xx in 10" in check.details


def test_slow_api_fails_latency(flights):
    def slow(method, path, body):
        n = body.count(b"FL_DATE")
        return ct.Response(200, {"classifications": ["on_time"] * n}, 0.2 * n)

    assert not ct.check_latency(slow, flights[:200]).passed


def test_wrong_number_of_classifications_fails_full_batch(flights):
    def short(method, path, body):
        return ct.Response(200, {"classifications": ["on_time"]}, 0.1)

    check, _ = ct.check_full_batch(short, flights[:10])

    assert not check.passed
