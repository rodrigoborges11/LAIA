import logging

import pandas as pd
from fastapi import FastAPI, Request

from serving.labels import save_labels
from serving.model import load_model
from serving.schemas import KNOWN_MODES, ClassifyRequest, ClassifyResponse

# Without this only warnings reach the container logs, and the request_id
# and mode of each request would not be visible
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Flight Delay Severity API")
model = load_model()


@app.get("/health")
def health() -> dict[str, str]:
    # "DummyModel" means no trained model was found in MODEL_PATH
    return {"status": "ok", "model": type(model).__name__}


@app.post("/classify")
def classify(request: ClassifyRequest) -> ClassifyResponse:
    flights = pd.DataFrame([flight.model_dump() for flight in request.instances])
    predictions = model.predict(flights)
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
    return ClassifyResponse(classifications=[str(p) for p in predictions])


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
    logger.info(
        "labels request_id=%s mode=%s",
        summary.get("request_id"),
        summary.get("mode"),
    )
    try:
        save_labels(payload)
    except Exception:
        logger.exception("labels: could not store payload")
    return {"status": "ok"}
