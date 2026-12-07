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

## Métricas Standard (nomes exactos)
**Modelos regulares (validação jan-jun 2023):**
* `macro_f1` — macro-F1 global na validação
* `f1_severe_delay` — F1 da classe severe_delay na validação
* `cv_fold_1_macro_f1` … `cv_fold_5_macro_f1` — macro-F1 por fold da CV temporal (1-indexed, 5 folds)
* `cv_macro_f1_mean` / `cv_macro_f1_std` — média/desvio padrão dos folds

**Modelo final (teste jul-dez 2023, avaliado uma vez antes do retreino completo):**
* `test_macro_f1` — macro-F1 no test set
* `test_f1_severe_delay` — F1 severe_delay no test set

## Quality Gate (promoção automática a staging)
* `test_macro_f1 > 0.35` (mínimo absoluto acima da baseline 0.292)
* `test_macro_f1 > current_production_test_macro_f1 - 0.01` (sem regressão significativa)
* `test_f1_severe_delay > 0.15` (classe rara não colapsa)
* **Todos** os `cv_fold_*_macro_f1 > 0.32` (estabilidade temporal — CV é obrigatória)

## Promoção a Production (automática condicional)
Após o quality gate passar a staging, o workflow `promote_staging.yml`:
1. Sobe container `laia-serving:staging` na VM1:8001
2. Corre contract tests (health, classify 1200 voos <30s, p95<100ms, 3 classes, sem 5xx) — **sem assertion de macro-F1 no ci_sample** (é in-sample e estratificado)
3. Promove a `production` automaticamente **SE**:
   - Contract tests passam
   - `test_macro_f1_staging > test_macro_f1_production + 0.005` (mesmo test set jul-dez 2023; migra para `rolling_f1_live_24h` quando houver volume)
   - **Nenhum alerta ativo** em produção no Prometheus
4. Caso contrário, aprovação manual via GitHub Environment `production`

## CI/CD
* Deploy production: VM2 (10.17.0.240), host port 8080 → container port 8000
* Staging container: VM1 (10.17.0.236), port 8001
* `dvc_version` é o MD5 do ficheiro `.dvc` (não do parquet)
* Experimento é um **param** (`experiment_name`), não tag

## Workflow sugerido de evidência
1. Treinar o modelo, registar a run em MLflow e manter o `git_sha` e a versão dos dados (`dvc_version`).
2. Verificar a versão atual do registered model com `python model-promotion/promote_model.py --model-name flight-delay-classifier --list-aliases`.
3. Promover com `python model-promotion/promote_model.py --from-alias staging --to-alias production`.
4. Usar o alias `production` no build/serving para garantir que o endpoint usa o modelo recomendado.

