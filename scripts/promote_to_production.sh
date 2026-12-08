#!/usr/bin/env bash
# Promotes what passed the staging checks: the :staging image becomes
# :production in GHCR and the model version gets the @production alias.
# Called by .github/workflows/promote.yml on VM1.
#
#   IMAGE=ghcr.io/<owner>/laia-serving TRAINING_IMAGE=... \
#     scripts/promote_to_production.sh <model version>
set -euo pipefail

version="${1:?usage: promote_to_production.sh <model version>}"

# Image first: if the push fails, the alias still points at what VM2 serves
docker pull "$IMAGE:staging"
docker tag "$IMAGE:staging" "$IMAGE:production"
docker push "$IMAGE:production"

docker run --rm --network host \
  -v "$PWD:/repo" -w /repo \
  -e MLFLOW_TRACKING_URI \
  --entrypoint python "$TRAINING_IMAGE" \
  model-promotion/promote_model.py --to-alias production --version "$version"
