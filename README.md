# LAIA – MLOps Pipeline for Flight Delay Severity Prediction

End-to-end MLOps pipeline to predict the severity of flight arrival delays
(`on_time`, `moderate_delay`, `severe_delay`) using BTS data.

## Requisitos

- [uv](https://docs.astral.sh/uv/) (instala sozinho o Python 3.12 fixado em `.python-version`)
- Docker, só para as imagens e a stack local

## Do clone a uma API a responder

Testado num clone limpo a 10 Dez (macOS, uv 0.13): ~5 min com os dados já
descarregados.

```bash
# 1. Clonar e instalar
git clone https://github.com/rodrigoborges11/LAIA.git
cd LAIA
uv sync --extra dev                 # o extra dev traz o pytest, o ruff e o pre-commit
uv run pre-commit install           # só para quem vai fazer commits

# 2. Dados (escolher um)
#    a) público: descarrega os 24 meses do BTS (2022–2023) para data/raw/
#       e prepara o dataset (filtro, variável-alvo)
uv run python scripts/download_data.py
uv run python scripts/prepare_data.py      # data/processed/flights.parquet
#    b) equipa (VPN + chave SSH na VM1): o mesmo ficheiro, versionado com DVC
uv run dvc pull data/processed/flights.parquet

# 3. Amostras com seed fixa (o ci_sample.csv sai igual ao do git)
uv run python scripts/make_samples.py      # data/processed/dev_sample.parquet

# 4. Testes
uv run pytest

# 5. Treinar e registar num MLflow local (SQLite, sem servidor)
export MLFLOW_TRACKING_URI=sqlite:///$PWD/mlruns.db
uv run python -m pipeline.train --data data/processed/dev_sample.parquet --register
#    dev_sample: macro-F1 de validação ≈ 0,38. Dados completos com CV e teste:
#    --data data/processed/flights.parquet --cv --final

# 6. Pôr o alias e descarregar o modelo para ./model
uv run python model-promotion/promote_model.py --to-alias production --version 1
uv run python scripts/download_model.py    # models:/flight-delay-classifier@production -> model/

# 7. API
MODEL_PATH=model uv run uvicorn serving.app:app --port 8080
curl localhost:8080/health                 # {"status":"ok","model":"Pipeline"}
curl localhost:8080/classify -H 'Content-Type: application/json' -d '{
  "request_id": "demo-1", "mode": "sandbox",
  "instances": [{"FL_DATE": "2024-01-08", "OP_UNIQUE_CARRIER": "AA",
                 "ORIGIN": "JFK", "DEST": "LAX", "CRS_DEP_TIME": 900}]}'
```

O `scripts/demo_api.sh` mostra a API passo a passo (`/classify`, `/labels`,
`/metrics`). Com Docker, `docker-compose.dev.yml` levanta MLflow (Postgres)
e a API; ver o comentário no topo do ficheiro.

Decisões de dados, leakage e features: [`docs/dados.md`](docs/dados.md).
Convenções do MLflow: [`docs/mlflow_conventions.md`](docs/mlflow_conventions.md).
Procedimentos nas VMs (Postgres, monitorização, rollback, alertas):
[`docs/runbook.md`](docs/runbook.md).

## Variáveis de ambiente

Copiar `.env.example` para `.env`. Para usar o MLflow da equipa (VPN) em vez
do local:

```
MLFLOW_TRACKING_URI=http://10.17.0.236:5000
MLFLOW_EXPERIMENT_NAME=flight-delay-severity
MLFLOW_MODEL_NAME=flight-delay-classifier
```

## Em produção

Tudo corre em GitHub Actions, com runners self-hosted nas duas VMs:

```
merge em src/pipeline ou dados → train.yml (CV, quality gate, @staging)
  → build.yml (imagem :staging com o modelo)
  → promote.yml (staging na VM1:8001, contract tests, promove se for melhor)
  → deploy.yml (:production na VM2:8080)
```

- `monitoring.yml`: Prometheus, Grafana, Alertmanager e node-exporter na VM2
- `rolling_f1.yml`: de hora a hora, macro-F1 das últimas 24 h (total e por
  subgrupo) e drift (PSI/Chi²) do tráfego live
- `continuous_train.yml`: retreina quando um alerta de drift ou de F1 está
  ativo (ver `docs/runbook.md`)
- `rollback.yml`: à mão, volta à imagem e ao modelo anteriores

## Arquitetura

| Componente | Localização |
|---|---|
| MLflow (Postgres) + DVC remote + staging | VM1 `rborges-mei` (`10.17.0.236`) |
| API de inferência + monitorização | VM2 `rborges-mei-2` (`10.17.0.240`) |
| CI/CD | GitHub Actions (runners self-hosted nas VMs) |
