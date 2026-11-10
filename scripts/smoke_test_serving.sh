#!/usr/bin/env bash
# Builds the serving image, starts a container and checks /health and /classify.
# Run from the repository root: bash scripts/smoke_test_serving.sh
set -euo pipefail

IMAGE="laia-serving:smoke-test"
CONTAINER="laia-serving-smoke-test"
PORT="${PORT:-8000}"

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT

docker build -f docker/serving.Dockerfile -t "$IMAGE" .
docker run -d --name "$CONTAINER" -p "$PORT:8000" "$IMAGE" >/dev/null

for _ in $(seq 1 30); do
    curl -sf "http://localhost:$PORT/health" >/dev/null && break
    sleep 1
done

health=$(curl -sf "http://localhost:$PORT/health")
status=$(echo "$health" | python3 -c "import json, sys; print(json.load(sys.stdin)['status'])")
[ "$status" = "ok" ] || { echo "FAIL /health: $health"; exit 1; }
echo "Model in the image: $(echo "$health" | python3 -c "import json, sys; print(json.load(sys.stdin)['model'])")"

classify=$(curl -sf -X POST "http://localhost:$PORT/classify" \
    -H "Content-Type: application/json" \
    -d '{"instances": [
          {"FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX"},
          {"FL_DATE": "1/1/2023 12:00:00 AM", "OP_UNIQUE_CARRIER": "9E", "ORIGIN": "ABE", "DEST": "ATL"}
        ]}')
count=$(echo "$classify" | python3 -c "import json, sys; print(len(json.load(sys.stdin)['classifications']))")
[ "$count" = "2" ] || { echo "FAIL /classify: $classify"; exit 1; }

echo "OK: /health and /classify respond in the container"
