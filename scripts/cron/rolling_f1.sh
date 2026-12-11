#!/usr/bin/env bash
# Host-cron fallback for .github/workflows/rolling_f1.yml, on VM2.
#
# GitHub runs scheduled workflows on a best-effort basis: on 10-11 Dec it ran
# the hourly rolling_f1.yml only twice in 24 h, so the rolling F1 and drift
# metrics went stale and PerformanceDegradation could not fire. This runs the
# same two steps from the VM's own crontab (see docs/runbook.md); the GitHub
# schedule stays, and both write the same files.
#
# Install on VM2:
#   mkdir -p ~/laia-cron && cp scripts/cron/rolling_f1.sh ~/laia-cron/
#   (crontab -l 2>/dev/null; echo '35 * * * * ~/laia-cron/rolling_f1.sh >> ~/laia-cron/rolling_f1.log 2>&1') | crontab -
set -euo pipefail

# The runner's checkout of main: kept up to date by every VM2 job
REPO=${REPO:-$HOME/actions-runner/_work/LAIA/LAIA}
OUT=${OUT:-/home/admin/laia-textfile}
IMAGE=${TRAINING_IMAGE:-ghcr.io/rodrigoborges11/laia-training:latest}
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-http://10.17.0.236:5000}
# The API already has the DSN: no second copy of the password on disk
MONITORING_DSN=$(docker exec laia-serving printenv MONITORING_DSN)
export MONITORING_DSN

# One run at a time (a slow MLflow call must not stack the next hour's)
exec 9>/tmp/laia-rolling-f1.lock
flock -n 9 || { echo "$(date -u +%FT%TZ) previous run still going"; exit 0; }

run() {
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER="$(id -un)" \
    -v "$REPO:/repo:ro" -w /repo -e PYTHONPATH=/repo/src \
    -v "$OUT:/textfile" -e MONITORING_DSN -e MLFLOW_TRACKING_URI \
    --entrypoint python "$IMAGE" "$@"
}

echo "$(date -u +%FT%TZ) start"
# As in the workflow: drift runs even when the F1 step fails
run -m monitoring.compute_rolling_f1 --output-dir /textfile || echo "rolling F1 failed" >&2
run -m monitoring.drift compute --output-dir /textfile
echo "$(date -u +%FT%TZ) done"
