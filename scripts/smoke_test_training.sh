#!/usr/bin/env bash
# Builds the training image and checks the training script and its
# dependencies load inside the container. Does not train: that needs data
# and an MLflow server.
# Run from the repository root: bash scripts/smoke_test_training.sh
set -euo pipefail

IMAGE="laia-training:smoke-test"

docker build -f docker/training.Dockerfile -t "$IMAGE" .

docker run --rm "$IMAGE" --help >/dev/null \
    || { echo "FAIL: pipeline.train --help"; exit 1; }

docker run --rm --entrypoint python "$IMAGE" -c \
    "import lightgbm, pipeline.train, common.mlflow_utils, common.metrics" \
    || { echo "FAIL: imports inside the image"; exit 1; }

echo "OK: the training script and its dependencies load in the container"
