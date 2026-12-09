#!/usr/bin/env bash
# Demo of the inference API, step by step (needs the DEI VPN for VM2):
#   scripts/demo_api.sh                          # production on VM2
#   scripts/demo_api.sh http://localhost:8080    # a local container
#
# Requests are sent with mode "demo", so they show up as mode="other" in
# /metrics and never mix with the leaderboard's live or sandbox traffic.
# Step 5 stores one mode="demo" label in the labels file of the target. On
# production this is harmless (only mode="live" labels are used), but to keep
# production's file clean, rehearse against a local container (the staging
# port on VM1 is not reachable from outside the VM):
#   uv run python scripts/download_model.py --alias production --dst model
#   docker build -f docker/serving.Dockerfile -t laia-serving .
#   docker run --rm -p 8080:8000 laia-serving
#   scripts/demo_api.sh http://localhost:8080
# Press Enter between steps.
set -euo pipefail

URL="${1:-http://10.17.0.240:8080}"
REQUEST_ID="demo-$(date +%s)"

step() {
  printf '\n\033[1m== %s\033[0m\n' "$1"
  [ -t 0 ] && read -r -p "(Enter)" _ || true
}

step "1. Health: is the API up, and with the trained model (Pipeline) or the dummy?"
curl -s "$URL/health"
echo

# A real flight from the leaderboard example: 9E, LaGuardia -> Omaha,
# 8 Jan 2024, with a few of the 36 fields it sends (the rest are ignored)
step "2. Classify one real flight, in the leaderboard's format"
curl -s -X POST "$URL/classify" -H "Content-Type: application/json" -d '{
  "request_id": "'"$REQUEST_ID"'",
  "mode": "demo",
  "instances": [{
    "FL_DATE": "2024-01-08", "OP_UNIQUE_CARRIER": "9E",
    "ORIGIN": "LGA", "DEST": "OMA",
    "CRS_DEP_TIME": 856, "CRS_ARR_TIME": 1135,
    "CRS_ELAPSED_TIME": 219.0, "DISTANCE": 1148.0,
    "TAIL_NUM": "N485PX", "ORIGIN_CITY_NAME": "New York, NY"
  }]
}'
echo

step "3. Robustness: nulls, an unseen carrier and airport, and an unknown field"
curl -s -X POST "$URL/classify" -H "Content-Type: application/json" -d '{
  "request_id": "'"$REQUEST_ID"'",
  "mode": "demo",
  "instances": [
    {"FL_DATE": null, "OP_UNIQUE_CARRIER": null, "ORIGIN": null, "DEST": null},
    {"FL_DATE": "2024-01-08", "OP_UNIQUE_CARRIER": "ZZ", "ORIGIN": "XYZ",
     "DEST": "QQQ", "NEW_FIELD": "ignored"}
  ]
}'
echo

step "4. A wrong type is rejected explicitly (HTTP 422), not guessed"
curl -s -o /dev/null -w "HTTP %{http_code}\n" -X POST "$URL/classify" \
  -H "Content-Type: application/json" \
  -d '{"instances": [{"FL_DATE": "not a date", "OP_UNIQUE_CARRIER": "AA",
       "ORIGIN": "JFK", "DEST": "LAX"}]}'

step "5. Labels: always HTTP 200, so the leaderboard never marks us as down"
curl -s -w "  HTTP %{http_code}\n" -X POST "$URL/labels" \
  -H "Content-Type: application/json" \
  -d '{"request_id": "'"$REQUEST_ID"'", "mode": "demo",
       "labels": ["on_time"], "outcomes": [{"ARR_DELAY": -11.0}]}'
curl -s -w "  HTTP %{http_code} (body that is not JSON)\n" -X POST "$URL/labels" \
  -H "Content-Type: application/json" -d 'not json'

step "6. Metrics for Prometheus: live, sandbox and other (this demo) counted apart"
# Without the fallback, set -e would end the script silently when no
# laia_* metric is found (e.g. an image from before /metrics)
curl -s "$URL/metrics" | grep -E '^laia_[a-z_]+_total' | sort \
  || echo "(no laia_* metrics: is this an image from before /metrics?)"
