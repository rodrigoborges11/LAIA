# Training image. Data is not baked in: mount it at /app/data.
#   docker build -f docker/training.Dockerfile -t laia-training .
#   docker run --rm -v "$PWD/data:/app/data" \
#       -e MLFLOW_TRACKING_URI=http://10.17.0.204:5000 \
#       laia-training --data data/processed/flights.parquet --register
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /bin/uv

# LightGBM needs the OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so this layer is cached while only the code changes
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-cache

COPY src/ ./src/

RUN useradd --create-home --uid 1000 app
USER app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1

# Arguments after the image name (--data, --register, ...) go to the script
ENTRYPOINT ["python", "-m", "pipeline.train"]
