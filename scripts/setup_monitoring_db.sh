#!/usr/bin/env bash
# One-off setup of the monitoring database on VM1 (decision 1: schema
# "monitoring" in the MLflow Postgres). Safe to run again.
#
#   MONITORING_PASSWORD=$(openssl rand -hex 24) scripts/setup_monitoring_db.sh
#
# 1. creates the tables and the view (src/monitoring/schema.py), as the
#    MLflow user, from inside the Docker network of the MLflow compose
# 2. creates the role monitoring_writer, which can only read and insert in
#    schema monitoring: that is the one VM2 uses, never the MLflow user
# 3. prints the MONITORING_DSN to store as a GitHub secret
#
# Opening the port to VM2 is separate (needs sudo), see docs/runbook.md.
set -euo pipefail

: "${MONITORING_PASSWORD:?set MONITORING_PASSWORD (e.g. openssl rand -hex 24)}"
PG=mlflow-postgres
TRAINING_IMAGE="${TRAINING_IMAGE:-ghcr.io/rodrigoborges11/laia-training:latest}"
VM1_IP="${VM1_IP:-10.17.0.236}"

# Credentials of the MLflow user, read from the container: nothing to type
pg_user=$(docker exec "$PG" printenv POSTGRES_USER)
pg_pass=$(docker exec "$PG" printenv POSTGRES_PASSWORD)
pg_db=$(docker exec "$PG" printenv POSTGRES_DB)
network=$(docker inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{$k}}{{end}}' "$PG")

echo "== 1. Tables and view (network $network)"
docker run --rm --network "$network" \
  -v "$PWD:/repo" -w /repo -e PYTHONPATH=/repo/src \
  -e MONITORING_DSN="postgresql+psycopg://$pg_user:$pg_pass@postgres:5432/$pg_db" \
  --entrypoint python "$TRAINING_IMAGE" -m monitoring.schema

echo "== 2. Role monitoring_writer"
# Over the local socket inside the container, so no password is needed here
docker exec -i "$PG" psql -v ON_ERROR_STOP=1 -U "$pg_user" -d "$pg_db" \
  -v pw="$MONITORING_PASSWORD" <<'SQL'
SELECT 'CREATE ROLE monitoring_writer LOGIN'
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'monitoring_writer')
\gexec
ALTER ROLE monitoring_writer PASSWORD :'pw';
GRANT CONNECT ON DATABASE :"DBNAME" TO monitoring_writer;
GRANT USAGE ON SCHEMA monitoring TO monitoring_writer;
GRANT SELECT, INSERT ON ALL TABLES IN SCHEMA monitoring TO monitoring_writer;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA monitoring TO monitoring_writer;
ALTER DEFAULT PRIVILEGES IN SCHEMA monitoring
  GRANT SELECT, INSERT ON TABLES TO monitoring_writer;
ALTER DEFAULT PRIVILEGES IN SCHEMA monitoring
  GRANT USAGE, SELECT ON SEQUENCES TO monitoring_writer;
SQL

echo "== 3. Check"
docker exec "$PG" psql -U "$pg_user" -d "$pg_db" -c '\dt monitoring.*' -c '\dv monitoring.*'

echo
echo "GitHub secret MONITORING_DSN (Settings > Secrets > Actions):"
echo "  postgresql+psycopg://monitoring_writer:<MONITORING_PASSWORD>@$VM1_IP:5432/$pg_db"
