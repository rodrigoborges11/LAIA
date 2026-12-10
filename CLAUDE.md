# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

End-to-end MLOps pipeline for predicting the severity of flight arrival delays (three classes: `on_time`, `moderate_delay`, `severe_delay`) using US BTS data from 2022–2023. Team project for a university course; grading emphasises reproducibility, automation, reliability, and monitoring, not predictive performance. The checkpoint (10 Nov 2026) is done and documented in `Plano_ate_ao_Checkpoint_MLOps_v2.md`; the final submission (11 Dec 2026) is planned in `Plano_Final_MLOps_v1.md`. Project spec: `enunciado_mlops_flight_v1_1.md`.

## Common commands

```bash
# Install deps + hooks
uv sync --extra dev
uv run pre-commit install

# Lint + format (same as CI)
uv run ruff check .
uv run ruff format .

# All tests
uv run pytest

# A single test
uv run pytest tests/serving/test_api.py::test_classify_preserves_order

# Prepare data (needs data/raw/ with BTS monthly CSVs first)
uv run python scripts/download_data.py           # downloads BTS CSVs to data/raw/
uv run python scripts/prepare_data.py            # → data/processed/flights.parquet
uv run python scripts/make_samples.py            # → tests/data/ci_sample.csv + data/processed/dev_sample.parquet

# Train (needs MLFLOW_TRACKING_URI reachable)
uv run python -m pipeline.train --data data/processed/dev_sample.parquet
uv run python -m pipeline.train --data data/processed/flights.parquet --register   # also registers in MLflow Registry

# Promote in MLflow Registry
uv run python model-promotion/promote_model.py --list-aliases
uv run python model-promotion/promote_model.py --from-alias staging --to-alias production

# Local dev stack (MLflow + API)
docker compose -f docker-compose.dev.yml up -d --build
# macOS port 5000 is taken by AirPlay:
MLFLOW_PORT=5050 docker compose -f docker-compose.dev.yml up -d --build

# Run API outside Docker
uv run uvicorn serving.app:app --app-dir src --reload
```

The source layout uses `pythonpath = ["src"]` (see `pyproject.toml`), so imports are `from pipeline.train …`, `from common.metrics …`, `from serving.app …` — never prefix with `src.`.

## Architecture: the "single pipeline" invariant

The whole system hinges on **one sklearn `Pipeline` artifact** that goes end-to-end: raw BTS columns in, delay class out. That same pipeline is what the training script fits, what MLflow registers, and what the serving image loads. This is why:

- `src/pipeline/model.py::build_pipeline` wraps `FunctionTransformer(add_features)` + `LGBMClassifier` into a single pipeline. **Never** apply feature engineering outside this transformer — both training and serving call the pipeline's `predict` and it does the transformation internally.
- `src/pipeline/features.py::add_features` is the single preprocessing module referenced by both training and serving, imported through the pipeline (not called directly from the API).
- Categorical columns are declared as `category` dtype so LightGBM remaps unseen categories to missing values at predict time — never-before-seen carriers/airports don't crash the API. There's a test for this in `tests/pipeline/test_baseline.py`.
- MLflow serialises the pipeline with **skops**, which only loads types in an explicit allowlist. If you add a new transformer or classifier, extend `SKOPS_TRUSTED_TYPES` in `src/pipeline/model.py` with its exact fully-qualified name (no wildcards).
- The MLflow signature is logged with **float64** sample data, not the Parquet float32, because MLflow refuses to downcast JSON numbers. If a training run fails signature validation when the API calls it, check `pipeline/train.py::api_like`.

## Architecture: data columns, naming and leakage

- Monthly PREZIP CSVs use names like `FlightDate`, `Reporting_Airline`. The BTS field-selection page (and the leaderboard/API) uses `FL_DATE`, `OP_UNIQUE_CARRIER`. `src/pipeline/data.py::COLUMNS` renames at load time. **Always use the BTS/API names downstream.**
- `make_target` uses `pd.cut(..., right=False)` — intervals are closed on the left. A delay of exactly 15 min is `moderate_delay`, not `on_time`. There's a test for this.
- Leakage: only columns known before scheduled departure may be used. Full list of forbidden columns in `docs/dados.md` ("Colunas proibidas"). The filtered table drops `CANCELLED`/`DIVERTED` and never keeps `ARR_DELAY` past target construction.

## Architecture: infrastructure topology

Two VMs, both inside the DEI network (not externally reachable):

- **VM1 `rborges-mei` (10.17.0.236, 8 GiB, 100 GiB disk):** MLflow server (Postgres + artifacts, `docker/mlflow/docker-compose.yml`), DVC remote (`ssh://admin@10.17.0.236/home/admin/dvc-store`), self-hosted runner tagged `vm1` (runs training), training data lives in `/data` on-disk. Training image pulls data from DVC, not from the repo. **Also runs the staging container** (`laia-serving:staging` on port 8001) for pre-production contract tests — staging-as-an-alias isn't enough, we need an actual deployed instance to catch startup bugs before promotion.
- **VM2 `rborges-mei-2` (10.17.0.240, 4 GiB, 30 GiB):** production serving container on host port 8080, container port 8000 (port 8000 is blocked on the 10.17.0.x VMs) (`ghcr.io/<org>/laia-serving:production`), self-hosted runner tagged `vm2` (runs deploy). **Monitoring stack** (Prometheus + Grafana + Alertmanager) also runs here, scraping the API's `/metrics` endpoint.

Beyond MLflow's own tables, the Postgres on VM1 has a `monitoring` schema with two tables used by API and dashboards: `predictions` (one row per flight in a `/classify` batch, including `request_id`, `mode`, prediction, carrier/origin/dest/dep_hour copy for subgroup queries) and `labels` (ground-truth from `/labels` endpoint, same `(request_id, flight_index)` key). A view `prediction_vs_label` joins them. Retention is 90 days; the `dvc_ingest.yml` workflow exports older rows to Parquet via DVC before truncating.

Workflow chain (`.github/workflows/`):
- `ci.yml` → lint + pre-commit + pytest on GitHub-hosted runners for each PR (not on push, which ran the same tests twice)
- `images.yml` → on PR to `main` and push to `main` (paths-filtered on Dockerfiles, deps and `src/**`); builds `laia-training` and `laia-serving` in parallel on `ubuntu-latest`, pushes to GHCR with `:sha-<short>` + `:pr-<num>` (PR) or `:latest` (training) / `:base` (serving) on main. buildx cache per-image via GHA. Replaces the old pattern where training/serving were built on the runner itself (feedback from stor).
- `train.yml` → on `main` pushes that touch `src/pipeline/**` or any `*.dvc`, or manual; runs on `vm1`; pulls `laia-training:latest` and runs `dvc pull` + training + staging promotion **all inside the training image**. Runner only needs Docker (no uv/Python). `MLFLOW_TRACKING_URI=http://localhost:5000` via `--network host` so the hardcoded VM1 IP never appears here.
- `build.yml` → after `train.yml` succeeds (new model), on `main` pushes that touch `src/serving/**`, `src/common/**`, `docker/serving.Dockerfile`, `pyproject.toml`, `uv.lock` or the build/promote workflows (same model, new code), or manual; runs on `vm1`; bakes into the serving image the `@staging` model after a training, or the `@production` one after a code change (so the promotion sees the same model), plus `model/registered_version.txt` with its registry version; pushes `laia-serving:staging` + `:<sha>`
- `promote.yml` → after `build.yml`; runs on `vm1`; restarts the staging container (`docker/staging.compose.yml`, port 8001), runs the contract tests over HTTP (`serving/contract_tests.py`), then `common/promotion.py` decides on the version baked into the image (`--candidate-version`): automatic if staging beats production by > 0.005 on `test_macro_f1` (falls back to `macro_f1` until runs log it) and no active alert, or if it is the same model version (code-only change); otherwise production is kept and VM2 is not touched. Running it by hand with `force` promotes anyway; only the team (write access) can, and the run summary records who (Environments with required reviewers need a paid plan on a private repo). Promotion (`scripts/promote_to_production.sh`) tags the image `:production` and sets the `@production` alias, then calls `deploy.yml`.
- `deploy.yml` → called by `promote.yml` after a promotion (never when production is kept), or manual; runs on `vm2`; pulls `laia-serving:production` and restarts the container (rollback: point `@production` back, re-tag, redeploy)
- `monitoring.yml` → on `main` pushes that touch `docker/monitoring/**`, or manual; runs on `vm2`; `docker compose -f docker/monitoring/compose.yml up -d` (Prometheus scraping the API on host 8080, Grafana on 3000 with dashboards provisioned from the repo, Alertmanager, node-exporter textfile collector in `/home/admin/laia-textfile`). Only Grafana is published outside localhost
- `rolling_f1.yml` → hourly on `vm2`; runs `monitoring.compute_rolling_f1` (overall and per-subgroup macro-F1) and `monitoring.drift` (PSI per input feature and of the labels against `configs/drift_reference.json`, plus the production model's offline macro-F1 from MLflow) in the training image against `MONITORING_DSN` (secret, role `monitoring_writer`, driver URL `postgresql+psycopg://`), writing the `.prom` files node-exporter serves; a no-op until the secret exists. Alert rules live in `docker/monitoring/prometheus/rules/` with `promtool` unit tests in `docker/monitoring/prometheus/tests/` (run in CI); email only when the `SMTP_*`/`ALERT_EMAILS` secrets exist
- `rollback.yml` → manual only (decision 12); re-tags an earlier `laia-serving:<sha>` (default `:previous-production`, kept by `scripts/promote_to_production.sh` at every promotion) as `:production`, points `@production` at the model version baked into it, calls `deploy.yml` and checks VM2 serves that version
- `continuous_train.yml` → every 6 h on `vm2`; if Prometheus has `InputDrift`, `LabelShift`, `PerformanceDegradation` or `SubgroupDegradation` firing, dispatches `train.yml` with `final` (at most once per 24 h); `simulate_alert` input to test it
- `dvc_ingest.yml` → daily on `vm1` (group `model-release`); `monitoring.ingest` appends labelled live flights (`predictions.instance` + `labels.arr_delay`) to `data/processed/flights.parquet`, exports rows older than 90 days to `data/monitoring/`, `dvc add`/`push`, deletes the exported rows, and pushes a `data-ingest/<date>` branch (PR if Actions may open one; merging starts Train). `dry_run` input
- One-off VM steps (opening Postgres to VM2, `scripts/setup_monitoring_db.sh`, rollback) are in `docs/runbook.md`

**Branch protection:** PRs need 3 approvals (everyone except the author) and green CI before merge. The repo is private so that PRs don't trigger the self-hosted runner from third-party forks.

## Architecture: the serving side

- `src/serving/app.py` is tiny on purpose — load model at startup, delegate to the single pipeline.
- `src/serving/model.py::load_model` reads `MODEL_PATH`; if missing or not an MLflow model dir, it returns `DummyModel` (always `on_time`). The `/health` endpoint reports `type(model).__name__` so you can see which one is loaded without SSH'ing in.
- It uses `mlflow.sklearn.load_model`, not `mlflow.pyfunc`, so the API controls input types rather than being forced to match the logged signature.
- `src/serving/schemas.py::FlightRecord` uses `ConfigDict(extra="ignore")`: unexpected fields are silently dropped (the leaderboard sends 36 fields; we use ~8). Required fields are kept small to tolerate partial inputs.
- `FlightRecord.parse_bts_date` accepts both ISO (`"2025-05-15"`) and BTS download format (`"1/1/2023 12:00:00 AM"`). Both are tested.
- The Docker image bakes the production model into `/app/model` via the `build.yml` step (`scripts/download_model.py`). The serving image boots self-contained — it does **not** need to reach MLflow on VM1 at runtime.
- **`mode` field is load-bearing.** `ClassifyRequest` carries `mode` (the leaderboard sends `"sandbox"` or `"live"`; any other string is accepted and logged as a warning, so an unexpected value never fails a scored batch). Only `live` counts for the rolling macro-F1, drift detection and continuous training triggers; `sandbox` traffic is counted separately for pipeline health, never mixed in. `January 2024 flights come as sandbox` repeatedly and would wreck all monitoring signals if conflated. Grep for `mode == "live"` when adding new metrics.
- **`GET /metrics`** (Prometheus): `prometheus-fastapi-instrumentator` gives latency, request counts and status codes per endpoint; `src/serving/metrics.py` adds `laia_classify_requests_total{mode}`, `laia_flights_classified_total{mode, prediction}`, `laia_labels_received_total{mode}` and `laia_labels_store_errors_total`. The `mode` label is `live`, `sandbox` or `other` (missing/unexpected), so dashboards and alerts filter `mode="live"`.
- **`POST /labels` endpoint** receives ground-truth outcomes after scoring (minutes for sandbox, hours for live), joined to predictions via `(request_id, flight_index)`. Always returns HTTP 200, even on persistence failure — the leaderboard uses non-200 to mark the endpoint unavailable. Orphan labels (no matching prediction, e.g. after a serving restart) are persisted anyway; the join view handles the mismatch and the `dvc_ingest.yml` workflow still uses them for future training. `src/serving/labels.py` also appends each payload as it arrives to a JSONL file (`LABELS_PATH`, default `/tmp/laia/labels.jsonl`), kept as a raw copy of everything that arrived.
- **Predictions and labels go to Postgres** (`src/serving/store.py`) when `MONITORING_DSN` is set (only in production; staging and CI run without it): one row per flight in `monitoring.predictions` (with `dep_hour` = `CRS_DEP_TIME // 100` and the whole flight in `instance`) and `monitoring.labels`, `INSERT ... ON CONFLICT DO NOTHING`. Writes run on a single worker thread of their own with a bounded queue (200 batches), so a slow or down database never delays nor fails `/classify` or `/labels`; rows written, failures and drops are counted in `laia_monitoring_rows_written_total{table, mode}`, `laia_monitoring_store_errors_total{table, mode}` and `laia_monitoring_store_dropped_total{table, mode}` (same `mode` label as `laia_flights_classified_total`), and a lost batch is logged with its `request_id`. Requests without `request_id` are not stored (they could never be joined).

## Architecture: MLflow conventions

- Registered model: `flight-delay-classifier` (env `MLFLOW_MODEL_NAME`)
- Experiment: `flight-delay-severity`
- Aliases: `staging` (automatic if quality gate passes: macro-F1 > 0.35, > production - 0.01, F1_severe > 0.15, all CV folds > 0.32), `production` (**auto-conditional** — promoted automatically if the staging container's contract tests pass AND macro-F1 > current production + 0.005 AND no active Prometheus alert on production; otherwise production is kept; a manual `force` run of `promote.yml` promotes anyway and records who did it). **No MLflow Stages** — they're deprecated; we use aliases only. Rollback is **always manual** (`rollback.yml`: image re-tag + alias + redeploy, since the model is baked into the image); procedure in `docs/runbook.md`.
- Every run is tagged with `git_commit`, `dvc_version`, `triggered_by`, and `split.val_start` / `split.test_start` (see `common/mlflow_utils.py::log_training_run`).
- The MLflow server runs with `--serve-artifacts --artifacts-destination /mlflow/artifacts` so remote clients don't try to write artifacts to their local filesystem.

Reference docs: `docs/dados.md` (dataset decisions, leakage rules, baseline results with macro-F1 numbers, feature importances), `docs/mlflow_conventions.md` (naming and promotion evidence flow).

## Data samples

- `tests/data/ci_sample.csv` (1200 flights, 50/month, stratified by class and month with min 5 per class) is committed to the repo — the GitHub-hosted runner cannot reach the VMs. Tests load it; the DummyClassifier reference uses it.
- `data/processed/dev_sample.parquet` (1 % of flights, ~132 k rows, stratified) is DVC-tracked, not in Git. Used for fast iteration.
- Full `data/processed/flights.parquet` (~13 M rows) is DVC-tracked; `data/raw.dvc` tracks the monthly CSVs. Run `dvc pull` on VM1 before full training.

## Commits and PRs

Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`). Commit history is graded — keep messages meaningful and reflect the development process, not the LLM prompt. Decisions are logged at the bottom of `Plano_*.md` files with motive; add new entries there instead of only in commit messages.
