# LAIA – MLOps Pipeline for Flight Delay Severity Prediction

End-to-end MLOps pipeline to predict the severity of flight arrival delays using BTS data.

## Requisitos

- Python 3.12
- [uv](https://docs.astral.sh/uv/) (gestor de pacotes)

## Instalação

```bash
# 1. Clonar o repositório
git clone <url-do-repo>
cd laia-flight-delay

# 2. Criar ambiente virtual e instalar dependências
uv sync

# 3. Instalar hooks de pre-commit
uv run pre-commit install
```

## Dados

Descarregar os 24 meses de dados BTS (2022–2023) para `data/raw/`:

```bash
uv run python scripts/download_data.py
```

A pasta `data/` está no `.gitignore` e não é versionada no Git (usar DVC).

Preparar os dados (filtro, variável-alvo e amostras com seed fixa):

```bash
uv run python scripts/prepare_data.py   # data/processed/flights.parquet
uv run python scripts/make_samples.py   # tests/data/ci_sample.csv e data/processed/dev_sample.parquet
uv run python scripts/eda.py            # opcional, resumo dos dados
```

Decisões de dados, leakage e features: [`docs/dados.md`](docs/dados.md).

## Testes

```bash
uv run pytest
```

## Variáveis de ambiente

Copiar `.env.example` para `.env` e preencher:

```
MLFLOW_TRACKING_URI=http://10.17.0.236:5000
MLFLOW_EXPERIMENT_NAME=flight-delay-severity
MLFLOW_MODEL_NAME=flight-delay-classifier
FROM_ALIAS=staging
TO_ALIAS=production
```

## Operações MLflow (checkpoint)

Reiniciar o servidor MLflow com a configuração da `main` (proxy de artefactos, sem `--default-artifact-root` local):

```bash
docker compose -f docker/mlflow/docker-compose.yml down
docker compose -f docker/mlflow/docker-compose.yml build --no-cache mlflow
docker compose -f docker/mlflow/docker-compose.yml up -d
docker compose -f docker/mlflow/docker-compose.yml logs -f mlflow
```

Renomear ou apagar a experiência antiga e recriá-la com `artifact_location` atribuído pelo servidor:

```bash
# opção A: renomear experiência antiga para preservar histórico
uv run python scripts/reset_mlflow_experiment.py --name flight-delay-severity --rename --recreate

# opção B: apagar experiência antiga
uv run python scripts/reset_mlflow_experiment.py --name flight-delay-severity --delete --recreate
```

Ao terminar, confirma no output do script que `artifact_location` deixou de apontar para caminho local antigo.

## Arquitetura

| Componente | Localização |
|---|---|
| MLflow + dados | VM1 `rborges-mei` (`10.17.0.236`) |
| API de inferência | VM2 `rborges-mei-2` (`10.17.0.240`) |
| CI/CD | GitHub Actions (runners self-hosted nas VMs) |
