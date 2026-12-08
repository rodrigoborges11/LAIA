"""Contract tests run against a deployed API before it is promoted.

The staging container on VM1 (port 8001) runs the image that would go to
production. Unit tests cannot catch a model that fails to load, a wrong
MODEL_PATH or a dependency missing from the image; only real HTTP requests to
the running container can. The checks:

- /health answers ok with a trained model (not the DummyModel fallback)
- /classify answers the whole CI sample (1200 flights) in under 30 s, in order
- mean latency under 100 ms per flight, in batches of 100
- no 5xx in 1000 malformed requests
- the predictions use all three classes

There is no quality check here (decision 9, revised 6 Dec): the CI sample is
in-sample for the final model, so any macro-F1 on it would always pass. Model
quality comes from the run metrics in MLflow.

    python -m serving.contract_tests --url http://localhost:8001
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from pipeline.features import INPUT_COLUMNS

CLASSES = {"on_time", "moderate_delay", "severe_delay"}
CI_SAMPLE = Path(__file__).parents[2] / "tests" / "data" / "ci_sample.csv"

FULL_BATCH_MAX_SECONDS = 30.0
MAX_SECONDS_PER_FLIGHT = 0.1
LATENCY_BATCH = 100
MALFORMED_REQUESTS = 1000


class Response(NamedTuple):
    status: int
    body: object  # parsed JSON, or None when the body is not JSON
    seconds: float


# (method, path, raw body or None) -> Response
Send = Callable[[str, str, bytes | None], Response]


class Check(NamedTuple):
    name: str
    passed: bool
    details: str


def http_sender(base_url: str, timeout: float = 60.0) -> Send:
    """Sends real HTTP requests; 4xx and 5xx come back as a Response."""

    def send(method: str, path: str, body: bytes | None) -> Response:
        request = urllib.request.Request(
            base_url.rstrip("/") + path,
            data=body,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as r:
                status, raw = r.status, r.read()
        except urllib.error.HTTPError as e:
            status, raw = e.code, e.read()
        seconds = time.perf_counter() - start
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        return Response(status, parsed, seconds)

    return send


def load_flights(path: Path = CI_SAMPLE) -> list[dict]:
    """CI sample flights as the API receives them: JSON types, null for NaN."""
    df = pd.read_csv(path)[INPUT_COLUMNS]
    return json.loads(df.to_json(orient="records"))


def _classify(send: Send, flights: list[dict]) -> Response:
    return send("POST", "/classify", json.dumps({"instances": flights}).encode())


def check_health(send: Send) -> Check:
    r = send("GET", "/health", None)
    body = r.body if isinstance(r.body, dict) else {}
    model = body.get("model")
    passed = r.status == 200 and body.get("status") == "ok" and model != "DummyModel"
    # DummyModel means the image started without a model in MODEL_PATH
    return Check("health", passed, f"status={r.status} model={model}")


def check_full_batch(send: Send, flights: list[dict]) -> tuple[Check, list[str]]:
    r = _classify(send, flights)
    body = r.body if isinstance(r.body, dict) else {}
    predictions = body.get("classifications") or []
    passed = (
        r.status == 200
        and len(predictions) == len(flights)
        and r.seconds < FULL_BATCH_MAX_SECONDS
    )
    details = (
        f"status={r.status} {len(predictions)}/{len(flights)} classifications "
        f"in {r.seconds:.2f} s (limit {FULL_BATCH_MAX_SECONDS:.0f} s)"
    )
    return Check("full_batch", passed, details), [str(p) for p in predictions]


def check_latency(send: Send, flights: list[dict]) -> Check:
    seconds, count, statuses = 0.0, 0, set()
    for i in range(0, len(flights), LATENCY_BATCH):
        batch = flights[i : i + LATENCY_BATCH]
        r = _classify(send, batch)
        statuses.add(r.status)
        seconds += r.seconds
        count += len(batch)
    per_flight = seconds / count
    passed = statuses == {200} and per_flight < MAX_SECONDS_PER_FLIGHT
    details = (
        f"{per_flight * 1000:.1f} ms per flight in batches of {LATENCY_BATCH} "
        f"(limit {MAX_SECONDS_PER_FLIGHT * 1000:.0f} ms), statuses={sorted(statuses)}"
    )
    return Check("latency", passed, details)


def malformed_bodies(flight: dict) -> list[bytes]:
    """Requests the API must reject or answer, but never with a 5xx."""
    bad = [
        b"",
        b"not json",
        b"[]",
        b"{}",
        b"null",
        {"instances": []},
        {"instances": "not a list"},
        {"instances": [{}]},
        {"instances": [None]},
        {"instances": [{**flight, "FL_DATE": "not a date"}]},
        {"instances": [{**flight, "FL_DATE": "2023-13-45"}]},
        {"instances": [{**flight, "CRS_DEP_TIME": "abc"}]},
        {"instances": [{**flight, "DISTANCE": "far"}]},
        {"instances": [{**flight, "OP_UNIQUE_CARRIER": ["AA"]}]},
        {"instances": [{**flight, "ORIGIN": {"code": "JFK"}}]},
        {"instances": [{**flight, "CRS_ELAPSED_TIME": -1e308}]},
        {"instances": [{**flight, "ORIGIN": "X" * 10_000}]},
        {"mode": 123, "request_id": ["x"], "instances": [flight]},
    ]
    return [b if isinstance(b, bytes) else json.dumps(b).encode() for b in bad]


def check_robustness(send: Send, flight: dict, n: int = MALFORMED_REQUESTS) -> Check:
    bodies = malformed_bodies(flight)
    errors = []
    for i in range(n):
        body = bodies[i % len(bodies)]
        r = send("POST", "/classify", body)
        if r.status >= 500:
            errors.append((body[:60], r.status))
    passed = not errors
    details = f"{len(errors)} 5xx in {n} malformed requests"
    if errors:
        details += f", first: {errors[0]}"
    return Check("robustness", passed, details)


def check_classes(predictions: list[str]) -> Check:
    seen = set(predictions)
    # A model stuck on one class still answers 200 to everything
    passed = seen == CLASSES
    return Check("three_classes", passed, f"classes seen: {sorted(seen)}")


def run_checks(send: Send, flights: list[dict]) -> list[Check]:
    full, predictions = check_full_batch(send, flights)
    return [
        check_health(send),
        full,
        check_latency(send, flights),
        check_robustness(send, flights[0]),
        check_classes(predictions),
    ]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Contract tests against a running API")
    p.add_argument("--url", default="http://localhost:8001")
    p.add_argument("--sample", type=Path, default=CI_SAMPLE)
    args = p.parse_args(argv)

    checks = run_checks(http_sender(args.url), load_flights(args.sample))
    for c in checks:
        print(f"{'PASS' if c.passed else 'FAIL'}  {c.name}: {c.details}")
    failed = [c.name for c in checks if not c.passed]
    print("Contract tests passed" if not failed else f"Failed: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
