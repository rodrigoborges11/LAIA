import pandas as pd
from fastapi import FastAPI

from serving.model import load_model
from serving.schemas import ClassifyRequest, ClassifyResponse

app = FastAPI(title="Flight Delay Severity API")
model = load_model()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/classify")
def classify(request: ClassifyRequest) -> ClassifyResponse:
    flights = pd.DataFrame([flight.model_dump() for flight in request.instances])
    predictions = model.predict(flights)
    return ClassifyResponse(classifications=[str(p) for p in predictions])
