import logging

import pandas as pd
from fastapi import FastAPI

from serving.model import load_model
from serving.schemas import ClassifyRequest, ClassifyResponse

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
    logger.info(
        "classify request_id=%s mode=%s flights=%d",
        request.request_id,
        request.mode,
        len(flights),
    )
    return ClassifyResponse(classifications=[str(p) for p in predictions])
