#!/usr/bin/env bash
# Makes an image the production one: it becomes :production in GHCR and its
# model version gets the @production alias. The image it replaces is kept as
# :previous-production, so a rollback needs no tag to look up.
# Called by promote.yml (from :staging) and rollback.yml (from any tag).
#
#   IMAGE=ghcr.io/<owner>/laia-serving TRAINING_IMAGE=... [SOURCE_TAG=staging] \
#     scripts/promote_to_production.sh <model version>
set -euo pipefail

version="${1:?usage: promote_to_production.sh <model version>}"
source_tag="${SOURCE_TAG:-staging}"

# The source is fixed by its ID first: in a rollback it may be
# :previous-production itself, which the next step overwrites
docker pull "$IMAGE:$source_tag"
source_id=$(docker image inspect -f '{{.Id}}' "$IMAGE:$source_tag")

# Keep what is in production now (absent before the first promotion)
if docker pull -q "$IMAGE:production" >/dev/null 2>&1; then
  docker tag "$IMAGE:production" "$IMAGE:previous-production"
  docker push -q "$IMAGE:previous-production"
fi

# Image first: if the push fails, the alias still points at what VM2 serves
docker tag "$source_id" "$IMAGE:production"
docker push "$IMAGE:production"

docker run --rm --network host \
  -v "$PWD:/repo" -w /repo \
  -e MLFLOW_TRACKING_URI \
  --entrypoint python "$TRAINING_IMAGE" \
  model-promotion/promote_model.py --to-alias production --version "$version"
