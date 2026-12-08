# Convenções MLflow e Variáveis de Ambiente

## Nomes Oficiais
* Registered Model: flight-delay-classifier
* Experiment Name: flight-delay-severity
* Aliases de Promoção: staging e production

## Dicionário de Variáveis
* MLFLOW_TRACKING_URI: http://10.17.0.236:5000 (aponta para a VM1)
* MLFLOW_EXPERIMENT_NAME: flight-delay-severity
* MLFLOW_MODEL_NAME: flight-delay-classifier (suporta também MODEL_NAME)
* FROM_ALIAS: Alias de origem no Model Registry (ex: commit-sha ou staging)
* TO_ALIAS: Alias de destino no Model Registry (ex: staging ou production)
* MONITORING_DSN: DSN completo do Postgres para tabelas de monitoring (schema `monitoring` no mesmo Postgres do MLflow)

## Quality Gate (Promoção automática para staging)

Um modelo só é promovido a `staging` se passar **todos** os critérios:

| Critério | Limiar | Justificativa |
|---|---|---|
| `test_macro_f1` absoluto | > 0.35 | Acima da referência dummy (0.29) com margem |
| Não regressão vs production | `test_macro_f1 > production - 0.01` | Não piora mais que 1 ponto percentual |
| Classe `severe_delay` | `test_f1_severe_delay > 0.15` | Classe mais rara não colapsa |
| Estabilidade temporal (CV) | Todos folds `macro_f1 > 0.32` | `time_folds` 5 folds de 30 dias, janelas expansivas |

Script: `python -m monitoring.quality_gate <run_id> [--promote]`

Lê métricas da run MLflow (`test_macro_f1`, `test_f1_severe_delay`, `cv_fold_1_macro_f1` ... `cv_fold_5_macro_f1`) e compara com production actual.

## Promoção para Production (Automática Condicional)

Promoção a `production` é **automática condicional** (Opção C do plano, revista 7 Dez):

1. Contract tests do container `staging` na VM1:8001 passam (health, classify, latência, robustez)
2. `test_macro_f1_staging > test_macro_f1_production + 0.005` (ganho mínimo real)
3. **Nenhum alerta ativo** em production no Prometheus

Se **todas** passarem → promove automaticamente: a imagem `:staging` que passou é retagada como `:production` (não é rebuild), o modelo recebe alias `@production`.

Se **qualquer** falhar → produção mantém-se. Para promover à mesma (dados mais frescos, fix de leakage), corre-se o workflow `promote.yml` à mão com `force=true` (só quem tem write access no repo; o run regista quem fez).

**Mesmo modelo** (staging e production são a mesma versão): só código ou imagem mudou; contract tests são o check e promove automaticamente.

Rollback é **sempre manual**: `promote_model.py --to-alias production --version <anterior>` + redeploy via `deploy.yml`. Procedimento em `docs/runbook.md`.

> **Nota (fallback)**: enquanto as runs de produção não tiverem `test_macro_f1` (ex.: v4 actual só tem `macro_f1` no validação jan-jun), o gate e o `promotion.py` usam `macro_f1` para a comparação. Quando a run final logar `test_macro_f1`, a comparação muda para esse.

## Tags Obrigatórias em Cada Run

| Tag | Origem | Exemplo |
|---|---|---|
| `git_commit` | `git rev-parse HEAD` ou `$GITHUB_SHA` | `a1b2c3d` |
| `dvc_version` | md5 do ficheiro `.dvc` | `07f5912dd375fc51...` |
| `triggered_by` | `$GITHUB_ACTOR` ou `$USER` | `github-actions` / `duarte` |
| `split.val_start` | Parâmetro de treino | `2023-01-01` |
| `split.test_start` | Parâmetro de treino | `2023-07-01` |
| `final` | Modelo final para produção | `true` / `false` |

**Param (não tag)**: `experiment` — tipo de experiência: `baseline`, `feature_ablation`, `cv_grid`, `historical_features`

## Métricas Registadas em Cada Run

### Principais
- `macro_f1` — métrica principal do leaderboard (validação jan–jun 2023)
- `test_macro_f1` — métrica do teste jul–dez 2023 (run final)
- `test_f1_severe_delay` — F1 classe rara no teste (run final)
- `accuracy` — accuracy global, para comparação com leaderboard
- `f1_on_time`, `f1_moderate_delay`, `f1_severe_delay` — F1 por classe na validação
- `fit_seconds` — tempo de treino

### Cross-Validation (quando aplicável)
- `cv_fold_1_macro_f1` ... `cv_fold_5_macro_f1` — macro-F1 por fold temporal (por data, `time_folds`)
- `cv_macro_f1_mean`, `cv_macro_f1_std` — agregados

### Subgrupos (top-10 carriers + top-20 origins + other)
- `subgroup.carrier.AA.macro_f1`, `subgroup.carrier.DL.macro_f1`, ...
- `subgroup.origin.JFK.macro_f1`, `subgroup.origin.LAX.macro_f1`, ...
- `subgroup.carrier.other.macro_f1`, `subgroup.origin.other.macro_f1`

### Artefactos
- `confusion_matrix.png` — matriz de confusão
- Tabelas históricas dentro do pipeline (HistoryFeatures, quando `--hist-features`)
- Modelo serializado via skops (pipeline completo: features + LightGBM)

## Convenções de Nomenclatura

- Experiência: `flight-delay-severity`
- Modelo registado: `flight-delay-classifier`
- Runs: nomes descritivos opcionais, tags fazem a rastreabilidade
- Aliases: apenas `staging` e `production` (stages MLflow descontinuados)

## Workflow de Evidência (Atualizado)

1. Treinar com CV temporal (`--cv`) → regista run com tags + métricas CV + subgroup + experiment (param)
2. `python -m monitoring.quality_gate <run_id> --promote` → promove a staging se gate passa
3. CI faz deploy automático de `:staging` na VM1:8001 + contract tests (health, classify, latência, robustez)
4. Se contract tests passam + `test_macro_f1` ganho > 0.005 + sem alertas → auto-promove a production (retag `:staging` → `:production`, alias `@production`)
5. Caso contrário → produção mantém-se; para forçar, corre `promote.yml` com `force=true` (write access)
6. Deploy na VM2:8080 via `deploy.yml` (imagem `:production` já existe)

## Comandos Úteis

```bash
# Listar versões e aliases
uv run python model-promotion/promote_model.py --list-aliases

# Promover manualmente
uv run python model-promotion/promote_model.py --from-alias staging --to-alias production

# Quality gate (dry-run)
uv run python -m monitoring.quality_gate <run_id>

# Quality gate + promoção a staging
uv run python -m monitoring.quality_gate <run_id> --promote

# Métricas de subgrupo para run existente
uv run python -m monitoring.subgroup_metrics --log-to-mlflow --run-id <run_id>

# Rolling F1 para Prometheus (cron job)
uv run python -m monitoring.compute_rolling_f1 --mode live
```


