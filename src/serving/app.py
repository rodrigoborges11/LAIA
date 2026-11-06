from fastapi import FastAPI

app = FastAPI(title="Flight Delay Severity API")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
