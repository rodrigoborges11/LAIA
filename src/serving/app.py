import logging

import pandas as pd
from fastapi import FastAPI, Request
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_fastapi_instrumentator import metrics as instrumentator_metrics
from starlette.concurrency import run_in_threadpool

from serving import metrics, store
from serving.labels import save_labels
from serving.model import load_model, registered_version
from serving.schemas import KNOWN_MODES, ClassifyRequest, ClassifyResponse

# Without this only warnings reach the container logs, and the request_id
# and mode of each request would not be visible
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Up to the leaderboard's 30 s limit, with 5 s (the alert) as a bound
LATENCY_BUCKETS = (0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)

app = FastAPI(title="Flight Delay Severity API")
model = load_model()
model_version = registered_version()
# Postgres monitoring tables (serving/store.py); None without MONITORING_DSN
monitoring_store = store.from_env()

# GET /metrics for Prometheus: latency, requests and status codes per endpoint.
# /metrics itself is left out so the scrapes do not count as traffic.
# The default latency buckets stop at 1 s, so a p95 above that reads as 1 s
# and the 5 s alert (LatencyRegression) could never fire (review of #39)
Instrumentator(excluded_handlers=["/metrics"]).add(
    instrumentator_metrics.default(latency_lowr_buckets=LATENCY_BUCKETS)
).instrument(app).expose(app, include_in_schema=False)


@app.get("/health")
def health() -> dict[str, str]:
    # "DummyModel" means no trained model was found in MODEL_PATH
    return {"status": "ok", "model": type(model).__name__}


@app.post("/classify")
def classify(request: ClassifyRequest) -> ClassifyResponse:
    flights = pd.DataFrame([flight.model_dump() for flight in request.instances])
    predictions = [str(p) for p in model.predict(flights)]
    if request.mode is not None and request.mode not in KNOWN_MODES:
        logger.warning(
            "classify request_id=%s has unknown mode %r",
            request.request_id,
            request.mode,
        )
    logger.info(
        "classify request_id=%s mode=%s flights=%d",
        request.request_id,
        request.mode,
        len(flights),
    )
    metrics.record_classify(request.mode, predictions)
    if monitoring_store is not None:
        # Queued for a worker thread: never delays nor fails the response
        monitoring_store.save_predictions(
            request.request_id,
            request.mode,
            request.instances,
            predictions,
            model_version,
        )
    return ClassifyResponse(classifications=predictions)


@app.post("/labels")
async def labels(request: Request) -> dict[str, str]:
    """Receives the true outcomes from the leaderboard after scoring.

    Always answers 200: the leaderboard treats any other status as the
    endpoint being down. A body that is not JSON or cannot be stored is
    logged and dropped instead of failing the request.
    """
    try:
        payload = await request.json()
    except ValueError:
        logger.warning("labels: body is not valid JSON, ignored")
        return {"status": "ok"}

    summary = payload if isinstance(payload, dict) else {}
    if not summary.get("request_id"):
        # Still stored as it arrived, but without a request_id it cannot be
        # joined with the predictions
        logger.warning("labels: payload has no request_id, stored anyway")
    logger.info(
        "labels request_id=%s mode=%s",
        summary.get("request_id"),
        summary.get("mode"),
    )
    metrics.record_labels(summary.get("mode"))
    try:
        # File I/O blocks; in a thread it does not hold up /classify requests
        await run_in_threadpool(save_labels, payload)
    except Exception:
        metrics.LABELS_STORE_ERRORS.inc()
        logger.exception("labels: could not store payload")
    # The JSONL above stays as a copy of everything that arrived; the tables
    # are what the monitoring reads
    if monitoring_store is not None:
        monitoring_store.save_labels(payload)
    return {"status": "ok"}
