### B · Duarte – Quality gate, métricas por subgrupo, storage de labels

**Sábado 5**

- [x] Adicionar `accuracy` como métrica no treino (a par do macro-F1, F1 por classe, matriz de confusão) · útil para o leaderboard que também mostra accuracy • **DONE (PR #28)**
- [x] Preparar o **quality gate** `[fb]`: script `src/quality_gate.py` que recebe `run_id` e devolve (**nomes de métricas revistos 6 dez** para os que o Alex loga com `--eval-test`):
  - `test_macro_f1 > 0,35` (mínimo absoluto, acima da referência 0,29; teste jul-dez 2023 avaliado uma vez antes do retreino final)
  - `test_macro_f1 > current_production_test_macro_f1 - 0,01` (não piora mais de 1 ponto no mesmo test set)
  - `test_f1_severe_delay > 0,15` (classe mais rara não se desmancha)
  - Em cada CV fold (`cv_fold_1_macro_f1` … `cv_fold_5_macro_f1`), nenhum abaixo de 0,32 (estabilidade temporal)
- [x] **Integrar no `train.yml`** - script pronto, mas **integração pendente** (precisa do modelo final do Alex com `--cv --eval-test` para gerar os `test_*` e `cv_fold_*` metrics) • script `quality_gate.py` DONE (PR #30)
- [x] Esquema no Postgres para `predictions` e `labels` • **DONE (PR #30: schema `monitoring` com `request_id` String(64), `true_label`, `raw_payload`, `model_version`, view usa `true_label`, `make_interval`)** • **IP corrigido .236**

**Domingo 6**

- [x] Métricas **por subgrupo** no treino `[enunciado 3C]`: macro-F1 por `OP_UNIQUE_CARRIER` (top 10 carriers) e por `ORIGIN` (top 20 aeroportos); registar no MLflow como `subgroup.carrier.AA.macro_f1 = 0,37` etc. • **DONE (PR #30: `subgroup_metrics.py` + `log_subgroup_metrics_to_mlflow`)** • usa `make_interval`
- [ ] Figura adicional: heatmap dos F1 por subgrupo (eixo = carrier, cor = F1) • **PENDENTE**
- [x] Documentar as convenções de tags/métricas no `docs/mlflow_conventions.md` • **DONE (PR #29: folds cv_fold_1..5, gate usa test_\*, CV por data time_folds, dvc_version = md5 .dvc, experiment param, deploy 8080, trailing newline)**

**Segunda 7**

- [x] Script `src/monitoring/compute_rolling_f1.py` que lê o Postgres, filtra `mode='live'`, calcula macro-F1 das últimas 24 h e por subgrupo, e escreve num ficheiro que o Prometheus apanha via textfile collector • **DONE (PR #30: `compute_rolling_f1.py` com `make_interval`, skip empty → no false alerts, `model_version` col in view)** • `make_interval`
- [ ] Promover a `staging` o modelo final do Alex; registar no log • **PENDENTE (precisa modelo final do Alex com --cv --eval-test)**

**Terça 8**

- [ ] Documentar a estratégia de promoção no capítulo 3 do relatório (gate automático staging + gate manual production; log com todas as promoções); escrever secção "Experiment & Model Versioning" • **PENDENTE**
- [ ] Preparar demo: MLflow UI com runs, métricas por subgrupo, aliases e histórico de promoções • **PENDENTE**

**Quarta 9**

- [ ] Ajudar o Rodrigo no capítulo 4 "Monitoring and drift detection approach": parte do rolling macro-F1 + subgrupo • **PENDENTE**
- [ ] Rever os capítulos dos colegas • **PENDENTE**

---

### Checklist consolidado do bloco Duarte (tudo até agora)

| Tarefa | Status | PR/Commit |
|---|---|---|
| **Métricas base** (macro-F1, F1/class, confusion matrix) | ✅ Checkpoint | — |
| **Accuracy metric** | ✅ | PR #28 (`src/common/metrics.py`) |
| **Quality gate script** | ✅ | PR #30 (`src/monitoring/quality_gate.py`) |
| - Gate usa `test_macro_f1` / `test_f1_severe_delay` | ✅ | impl. em `quality_gate.py` |
| - Gate usa `cv_fold_1..5_macro_f1` (1-indexed) | ✅ | impl. em `quality_gate.py` |
| - Gate falha se **sem CV folds** (obrigatório) | ✅ | `cv_stability` fails if no folds |
| - Comparação production usa **mesmo tipo de métrica** | ✅ | `test_*` vs `test_*`, `macro_f1` vs `macro_f1` |
| - Integração no `train.yml` | ⏳ | script pronto, aguarda modelo final do Alex |
| **Postgres schema `monitoring`** | ✅ | PR #30 (`schema.py`) |
| - `request_id` String(64) | ✅ | compatível com API Tiago |
| - `true_label` + `raw_payload` (JSON) + `model_version` | ✅ | `labels` table |
| - View `prediction_vs_label` usa `true_label` | ✅ | `make_interval` |
| - IP corrigido `.236` | ✅ | em `schema.py` + `quality_gate.py` |
| **Subgroup metrics** | ✅ | PR #30 (`subgroup_metrics.py`) |
| - Top-10 carriers + top-20 origins + `other` | ✅ | `TOP_CARRIERS=10`, `TOP_ORIGINS=20` |
| - Logging MLflow (`subgroup.carrier.*.macro_f1`) | ✅ | `log_subgroup_metrics_to_mlflow` |
| - `make_interval` | ✅ | substituí `INTERVAL ':hours hours'` |
| **Rolling F1** | ✅ | PR #30 (`compute_rolling_f1.py`) |
| - 24h + 6h windows, live mode | ✅ | `compute_all_rolling_metrics` |
| - Skip write if empty (no false alerts) | ✅ | early return in `main()` |
| - `make_interval` | ✅ | SQL fix |
| **CI fix** | ✅ | `.github/workflows/ci.yml` sem `uv pip install -e .` |
| **Docs MLflow conventions** | ✅ | PR #29 (decisões 6 Dez) |
| **Testes** | ✅ | 107 passed, 7 skipped |
| **Lint** | ✅ | `ruff check .` clean |

---

### Pendente (próximos dias)

- [ ] Modelo final do Alex com `--cv --eval-test` → gera `test_macro_f1`, `test_f1_severe_delay`, `cv_fold_1..5_macro_f1`
- [ ] Gate passa → promove a `staging`
- [ ] Contract tests staging → promove a `production`
- [ ] Build + deploy VM2:8080
- [ ] `/labels` → Postgres (migra de JSONL)
- [ ] Heatmap subgrupos (visualização)
- [ ] Capítulo 3 (Experiment & Model Versioning) + demo MLflow
- [ ] Capítulo 4 ajuda Rodrigo (rolling F1 + subgrupos)
- [ ] Revisão capítulos colegas