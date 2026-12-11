# Plano Final – MLOps Atrasos de Voos (pós-checkpoint)

5 Dez 2026 · @rodrigo · aplicado o feedback do stor e cruzado com o enunciado v1.1

**Deadline interno: quinta, 10 de dezembro, final do dia.** A entrega oficial é **sexta, 11 de dezembro**, mas sexta fica reservada para buffer, envio e ensaio final. Tudo o que tem de ficar pronto, fica pronto na quinta.

A entrega vale 95 % da nota. A defesa é individual e qualquer um pode ser questionado sobre qualquer bloco. Entregáveis: sistema fim-a-fim com deployment, monitorização e drift management; relatório técnico; auto e peer-assessment.

**Princípio orientador:** o endpoint no leaderboard **nunca** pode cair e tudo tem de poder voltar atrás em menos de 5 minutos. Primeiro consolida-se o que já funciona (API, treino, deploy), depois adiciona-se monitorização e melhorias do modelo. Um sistema completo com um modelo médio vale mais do que um modelo bom sem monitorização.

**Macro-F1 é o critério do leaderboard** (média das últimas 24 h), mas a nota do projeto é dada à qualidade da engenharia — reprodutibilidade, automação, fiabilidade. Não corremos atrás do macro-F1 à custa da robustez.

---

## Feedback do stor no checkpoint (base deste plano)

Cada ponto está depois marcado nas tarefas abaixo com `[fb]`.

1. **Cross-validation com time series.** O split único treino/val/teste não chega. Precisamos de `TimeSeriesSplit` com várias janelas para escolher hiperparâmetros com rigor.
2. **Features posteriores ao voo mas só de voos passados.** Médias de atrasos por companhia, aeroporto e hora, calculadas a partir de voos cuja chegada é anterior à partida prevista do voo que estamos a prever. Não é leakage porque a estatística só vê o passado em relação ao instante da previsão.
3. **CI faz build das imagens antes do treino.** Os `smoke_test_*.sh` não deviam correr na máquina. Uma imagem de treino e uma de serving são construídas na CI (uma fase antes do treino), e o treino corre dentro da imagem de treino, não com `uv sync` à parte no runner.
4. **Staging não está feito.** Ter o alias `@staging` no MLflow não é staging. Precisamos de um deploy real a correr algures contra o qual se fazem testes antes de promover a `production`.
5. **Leaderboard já está online.** Live scoring desde 28 Nov; o endpoint tem de aceitar `POST /classify` **e** `POST /labels`, distinguir `sandbox` de `live` no campo `mode`, e responder em menos de 30 s.

---

## O que o enunciado (v1.1) exige e onde está no plano

### A. Data and Model Management (20 %)

- Reproducible data preprocessing pipelines → feito; reforçado por DVC
- MLflow experiment tracking e Model Registry → feito; reforçado por métricas por subgrupo e quality gate
- Git e GitHub → feito
- **(Bónus) DVC** → feito no checkpoint; **integração no CI/CD reforçada** com push automático quando o `/labels` enche novos dados

### B. Automation and Deployment (20 % + 20 %)

- Automated testing + training em GitHub Actions → feito; refactor para imagens construídas antes do treino `[fb]`
- Docker container para serving → feito
- CI/CD automático do deploy → feito; **staging deployado real** antes de production `[fb]`
- API FastAPI com `/classify` batch → feito
- `instances` array; nomes originais da BTS → feito
- `classifications` array na mesma ordem → feito
- Input validation + categorias nunca vistas → feito
- **Multiple evaluation rounds + ground-truth labels delayed** → `/labels` novo; sandbox vs live; drift + CT para rounds de 2024+ `[fb-leaderboard]`

### C. Monitoring and Drift Detection (20 %)

- Overall predictive performance → macro-F1 rolling 24 h em Grafana
- **Subgrupos (operating airlines + origin airports)** → métricas por companhia e aeroporto
- Input distribution drift + performance drift ao longo do tempo → PSI + Chi² + macro-F1 rolling
- **Degradação por subgrupo mesmo com performance global estável** → alerta dedicado por companhia/aeroporto com volume mínimo
- Alerting strategies → Grafana alerting
- **(Bónus) Automated retraining por drift/degradação** → workflow `continuous_train.yml`

### Deliverables obrigatórios

- GitHub Repository + commits significativos → em curso
- Experiment & Model Versioning com promoção entre stages → feito + evidência visual do staging container a correr
- CI/CD pipeline testing + training + packaging + deployment → feito + refactor novo
- Monitoring com drift detection → novo
- **Technical report** → secções exactamente iguais às do enunciado (ver abaixo)
- Evidence of MLOps practices → commits, PRs, logs MLflow, histórico de versões, scripts
- **Self- and Peer-Assessment** → último dia (quinta)

**Secções do relatório (do enunciado, secção 6A):**

1. Dataset and preprocessing steps · Alex
2. Model architecture and training strategy · Alex
3. MLOps pipeline design and implementation · Rodrigo
4. Monitoring and drift detection approach · Rodrigo + Duarte
5. Discussion of results and reflections on challenges faced · todos (1 parágrafo cada)

---

## O que já está feito (resumo do checkpoint)

- Modelo baseline LightGBM: macro-F1 0,380 na validação jan-jun 2023 (referência 0,292)
- Pipeline único (pré-processamento + modelo) registado no MLflow com aliases `staging` e `production`
- MLflow + Postgres na VM1 (`10.17.0.236:5000`) com proxy de artefactos
- API FastAPI com `POST /classify` + `GET /health`, imagem Docker em GHCR, deployada na VM2 (`10.17.0.240:8080`; a 8000 está bloqueada nas VMs 10.17.0.x)
- CI de testes em PRs e push (ruff + pre-commit + pytest)
- Workflows encadeados: `train.yml` (merge na `main` em `src/pipeline/` ou dados) → `build.yml` (imagem `:staging`; também corre sozinho em merges que mexem na API ou na imagem) → `promote.yml` (staging na VM1:8001 + contract tests → promove se for melhor ou o mesmo modelo, senão a produção fica) → `deploy.yml` (`:production` na VM2, só depois de uma promoção). O quality gate do Duarte corre no `train.yml` antes de pôr o modelo em `staging` (#30)
- Dados versionados com DVC, remote SSH na VM1
- Runners self-hosted em ambas as VMs
- `docker-compose.dev.yml` com MLflow + API para desenvolvimento local

---

## Por que razão o staging precisa de estar deployado

O stor tem razão: `staging` como alias no registry não protege nada. Precisa de estar deployado por três motivos práticos:

1. **Apanha bugs que os testes unitários não apanham.** A imagem pode construir, os unit tests podem passar, e a API cair ao arrancar por causa de uma dependência que não chegou à imagem, de um `MODEL_PATH` mal mapeado, ou de uma categoria no sklearn que serializou e não desserializou. Só subindo o container e batendo nele com HTTP é que isto aparece.
2. **Serve de rede de segurança para o leaderboard.** O endpoint da VM2 é avaliado em janelas de 30 min desde 28 Nov. Promover uma versão que rebenta a 10 % dos pedidos é perder uma ronda inteira de scoring. Com staging a correr, o workflow de promoção faz smoke + testes de contrato + comparação de métricas contra ele; só se passar é que a versão vai para a produção.
3. **É evidência concreta de "promotion between stages"** que o enunciado exige (secção 6A, "Experiment Tracking and Model Versioning"). Mostrar na defesa um container de staging a responder com um modelo e um de production com outro, e o workflow que faz a transição, é o que converte o alias em prática.

Decisão: container de serving na VM1 (porta 8001, nome `laia-serving-staging`) aponta sempre para a imagem `:staging` do GHCR. Fica na VM1 porque é onde já corre o MLflow e porque não compete com a produção na VM2 por rede ou CPU.

## Por que razão as features históricas ficam dentro da imagem (e são recalculadas no treino)

As médias por companhia, aeroporto e hora vêm do histórico — só sabemos o atraso médio do carrier `AA` em `JFK` depois de os voos reais terem acontecido. A questão é onde vivem em produção:

- **Opção escolhida: pré-calcular no treino e meter dentro do pipeline.** Um transformer sklearn dentro do pipeline único calcula no `fit` as tabelas das features históricas (chaves e definições na tarefa do Alex: companhia, origem, origem×hora, rota; janela de 30 dias, decisão 4) e vai buscar os valores no `transform`. As tabelas ficam no mesmo artefacto do modelo no MLflow e a imagem de serving não carrega nenhum ficheiro à parte (decisão de 7 Dez). O `/labels` pode guardar os atrasos reais num ficheiro local para alimentar o próximo treino, mas **não é lido pelo `/classify`**.
- **Porquê:** o `/classify` não depende de nenhum serviço externo (Redis, base de dados). Se o storage de labels cair, o endpoint continua a responder, o que é requisito do enunciado (robustez a pedidos durante a avaliação). Além disso, as previsões ficam determinísticas por imagem, o que facilita os testes de contrato — pode-se verificar que um input fixo dá sempre a mesma saída.
- **Trade-off:** as médias ficam congeladas entre treinos. Para atrasos médios por companhia e aeroporto isto é aceitável (mudam lentamente). Se precisarmos de reagir mais depressa a mudanças de contexto, aumenta-se a frequência do retreino ou dispara-se treino quando o drift passa um limiar — é o que o bónus de treino contínuo faz.

---

## Divisão por pessoa (continua igual ao checkpoint)

| Pessoa                 | Bloco                                                                                | Entrega até quinta 10                                                                                                                              |
| ---------------------- | ------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| **A** · Alex    | Modelo, features históricas, CV temporal                                            | Modelo final retreinado com 2022+2023, CV temporal como evidência, features históricas sem leakage                                                |
| **B** · Duarte  | Quality gate, métricas por subgrupo, storage de labels                              | Quality gate automático para `staging`; métricas por companhia e aeroporto no MLflow; tabela de predictions+labels em Postgres                  |
| **C** · Tiago   | `/labels`, sandbox vs live, testes com o formato do leaderboard                    | `POST /labels` a receber e persistir; distinção `sandbox`/`live`; endpoint testado contra o formato real                                    |
| **D** · Rodrigo | CI (imagens antes do treino), staging deployed, monitorização, drift, DVC no CI/CD | Build de imagens em cada PR; treino dentro da imagem; staging na VM1; Prometheus+Grafana na VM2; dashboard; alertas; drift detection; DVC push auto |

**Para todos:** rever os PRs dos colegas, escrever o próprio capítulo do relatório à medida que faz a parte, e registar decisões no log.

---

## Tarefas por pessoa

### A · Alex – Modelo, features históricas, CV temporal

**Sábado 5**

- [x] Tirar o `DAY_OF_MONTH` numa run comparativa (a importância 11,7 % estava a soar a decorar 2022) · `--experiment feature_ablation --drop DAY_OF_MONTH --cv`. Compara-se na **validação e na CV, nunca no teste** (o teste jul-dez é usado uma única vez, no modelo final). Regra (decisão 7 Dez): se sem ele o `cv_macro_f1_mean` não piora mais de 0,005, **sai**; senão fica. Primeiro no `dev_sample`, confirmar com os dados completos quando o MLflow da VM1 responder
- [x] Projetar as **features históricas** `[fb]` (PR #33; ficam desligadas, ver decisão de 7 Dez): para cada voo `t` com companhia `c`, origem `o`, destino `e` e hora `h`, acrescentar:
  - `avg_delay_carrier_last_30d` = média de `ARR_DELAY` de voos da companhia `c` com `FL_DATE ∈ [t-30d, t-1d]`
  - `pct_severe_carrier_last_30d` = fração desses voos com `ARR_DELAY ≥ 60`
  - `avg_delay_origin_last_30d` idem por `ORIGIN`
  - `pct_severe_origin_hour_last_30d` por `(ORIGIN, DEP_HOUR)` (congestionamento horário do aeroporto)
  - `avg_delay_route_last_30d` por `(ORIGIN, DEST)`
  - Calculadas numa única passagem com `groupby.rolling` sobre a tabela ordenada por data; janela de 30 dias com fim exclusivo em `t-1d` **garante que não há leakage**
  - **Sem histórico fica NaN** (decisão 7 Dez), igual no treino e na API: primeiros 30 dias de 2022, companhia/aeroporto/rota/origem×hora nunca vistos, e grupos com **menos de 10 voos** na janela. Não se usa média global: o LightGBM trata NaN nativamente e treino e serving ficam iguais
  - Atrás da flag `--hist-features`, **desligada por omissão**; só passa a ligada se melhorar o `cv_macro_f1_mean` **em mais de 0,005**, confirmado nos dados completos (decisões 7 Dez)
- [x] Documentar a invariante no código e no relatório (`pipeline/history.py` e secção *Historical Features Without Leakage* do `report/main.tex`): para o voo `t`, a feature só olha para voos com data estritamente anterior

**Domingo 6**

- [x] Implementar **time-series cross-validation** `[fb]` (PR #22): folds por data (`time_folds`, ver decisão de 6 Dez), não `TimeSeriesSplit`; 5 janelas de 30 dias em 2023; devolve `cv_macro_f1_mean`, `cv_macro_f1_std` e as métricas por fold
- [x] Usar o CV para escolher hiperparâmetros — grid pequeno, sem Optuna (falta de tempo): `num_leaves` ∈ {31, 63}, `learning_rate` ∈ {0,05, 0,1}, `n_estimators` ∈ {200, 500} = 8 configurações × 5 folds; ganha o maior `cv_macro_f1_mean`; corre no `dev_sample` (decisão 7 Dez)
- [x] Guardar as médias históricas **dentro do pipeline** (transformer com as tabelas calculadas no `fit`), não num `lookup_tables.pkl` à parte; acrescentar o transformer ao `SKOPS_TRUSTED_TYPES`. Sem histórico → NaN (ver acima), não média global (decisão 7 Dez)

**Segunda 7**

- [x] Retreinar o modelo final com 2022 + jan-jun 2023 usando a melhor configuração do CV; validar no teste jul-dez 2023 **uma única vez**, e só depois retreinar com 2022+2023 completo para o modelo que vai para o Registry **(10 Dez, run `1a5db268` = v5, pelo merge do #47 com `--final`):** CV 0,381 ± 0,009 (folds 0,370–0,397); teste jul–dez 2023 avaliado uma vez: `test_macro_f1` 0,3794, F1 severe 0,191, accuracy 0,558; registado o modelo treinado com 2022+2023 (63 · 0,1 · 500, sem features históricas nem feriados)
- [x] Registar a run final no MLflow com tags `final=true`, métricas por subgrupo (ver Duarte); as tabelas históricas já vão dentro do modelo (10 Dez: tag `final=true`, 32 métricas `subgroup.*`; a pior é a B6 com 0,313)
- [x] **Métricas com nomes exactos (PR #37) (contrato com o gate do Duarte, decisão 9 revista 6 dez)**: `test_macro_f1`, `test_f1_severe_delay` (avaliadas uma vez no test set jul-dez 2023 antes do retreino final), `cv_fold_1_macro_f1` … `cv_fold_5_macro_f1`, `cv_macro_f1_mean`, `cv_macro_f1_std`. Sem estes nomes exactos o gate rebenta.
- [x] Pedir ao Duarte para promover a `staging` (10 Dez: o gate pôs o v5 em `@staging` sozinho)

**Terça 8**

- [x] Escrever o **capítulo 1 "Dataset and preprocessing steps"** do relatório (expande o `docs/dados.md`)
- [x] Escrever o **capítulo 2 "Model architecture and training strategy"**: pipeline, CV temporal, features históricas, quality gate, resultados (macro-F1, F1 por classe, matriz de confusão, F1 por subgrupo)
- [x] Experiência extra se sobrar tempo: feriados dos EUA como feature (10 Dez, #47: `--holidays`, +0,0040 na CV, abaixo da margem; fica desligada, ver decisão de 10 Dez)

**Quarta 9**

- [ ] Preparar slide + explicação da própria parte (3 min, estrutura de 5 bullets)
- [x] Ajudar o grupo a escrever o parágrafo "reflexões e desafios" (capítulo 5) (11 Dez, #56/#58)

### B · Duarte – Quality gate, métricas por subgrupo, storage de labels

**Sábado 5**

- [x] Adicionar `accuracy` como métrica no treino (a par do macro-F1, F1 por classe, matriz de confusão) · útil para o leaderboard que também mostra accuracy (feito: `test_accuracy` registado nas runs finais; v6 0,579)
- [x] Preparar o **quality gate** `[fb]`: script `src/monitoring/quality_gate.py` que recebe `run_id` e devolve (**nomes de métricas revistos 6 dez** para os que o Alex loga com `--eval-test`):
  - `test_macro_f1 > 0,35` (mínimo absoluto, acima da referência 0,29; teste jul-dez 2023 avaliado uma vez antes do retreino final)
  - `test_macro_f1 > current_production_test_macro_f1 - 0,01` (não piora mais de 1 ponto no mesmo test set)
  - `test_f1_severe_delay > 0,15` (classe mais rara não se desmancha)
  - Em cada CV fold (`cv_fold_1_macro_f1` … `cv_fold_5_macro_f1`), nenhum abaixo de 0,32 (estabilidade temporal)
- [x] Integrar no `train.yml`: só promove a `staging` se o gate passar; caso contrário, falha o job com mensagem clara
- [x] Esquema no Postgres para `predictions` e `labels` (schema `monitoring` no mesmo Postgres do MLflow)

**Domingo 6**

- [x] Métricas **por subgrupo** no treino `[enunciado 3C]`: macro-F1 por `OP_UNIQUE_CARRIER` (top 10 carriers) e por `ORIGIN` (top 20 aeroportos); registar no MLflow como `subgroup.carrier.AA.macro_f1 = 0,37` etc. (função no #30, run final no #37)
- [x] Figura adicional: heatmap dos F1 por subgrupo (eixo = carrier, cor = F1) — PR #40
- [x] Documentar as convenções de tags/métricas no `docs/mlflow_conventions.md`

**Segunda 7**

- [x] Script `src/monitoring/compute_rolling_f1.py` que lê o Postgres, filtra `mode='live'`, calcula macro-F1 das últimas 24 h e por subgrupo, e escreve num ficheiro que o Prometheus apanha via textfile collector
- [x] Promover a `staging` o modelo final do Alex; registar no log (10 Dez: gate passou — 0,3794 > 0,35; severe 0,191 > 0,15; folds > 0,32; e, com o #48, 0,3794 > v4 no mesmo teste 0,3802 − 0,01 → v5 em `@staging`; ver log 10 Dez)

**Terça 8**

- [x] Documentar a estratégia de promoção no capítulo 3 do relatório (gate automático staging + gate manual production; log com todas as promoções); escrever secção "Experiment & Model Versioning" (11 Dez, #58)
- [ ] Preparar demo: MLflow UI com runs, métricas por subgrupo, aliases e histórico de promoções

**Quarta 9**

- [x] Ajudar o Rodrigo no capítulo 4 "Monitoring and drift detection approach": parte do rolling macro-F1 + subgrupo (11 Dez, #58)
- [x] Rever os capítulos dos colegas (11 Dez: reviews dos #54–#58)

### C · Tiago – `/labels`, sandbox vs live, formato do leaderboard

**Sábado 5**

- [x] **Verificar o endpoint no leaderboard** (feito a 7 Dez: deploy do PR #23, a porta 8080 já estava aberta, equipa registada como **Atrasados** às 15:56 UTC, Sandbox com `/classify` OK em 72 ms e `/labels` delivered): abrir `http://dsn2026hotcrp.dei.uc.pt:8501`, confirmar na Sandbox table que `/classify` está `OK` e `/labels` está `delivered`. A 6 Dez a equipa não estava na tabela "Registered endpoints" (porta 8000 bloqueada). **Caminho crítico, já atrasado.** Passos depois do merge do PR #23:
  - a. `sudo ufw allow 8080/tcp` na VM2 (no checkpoint só se abriu a 8000)
  - b. correr o `build.yml` e depois o `deploy.yml`
  - c. `curl localhost:8080/health` na VM2
  - d. voltar a registar o endpoint com `http://10.17.0.240:8080/classify`
  - e. confirmar na tabela Sandbox o `/classify` a `OK` e o `/labels` a `delivered`
- [x] **`POST /labels` endpoint** `[fb-leaderboard]` (PR #23; por agora grava cada entrega num JSONL na VM2, em `/home/admin/laia-labels`, montado no container para sobreviver aos deploys; a escrita no Postgres fica com a tarefa de domingo): recebe `{request_id, mode, labels: [...], outcomes: [{ARR_DELAY, ARR_TIME, TAXI_IN, CAUSE, ...}, ...]}`; devolve `HTTP 200`. Persiste tudo (schema do Duarte); nunca falha o pedido se a persistência falhar — regista em log e devolve 200 à mesma, para não ficar fora do leaderboard. **Labels órfãos (decisão 10)**: se o `request_id` não tem predição correspondente em `monitoring.predictions` (ex.: reiniciámos a API entretanto), persistir à mesma na tabela `labels`; a view `prediction_vs_label` só junta o que casa, e os labels órfãos continuam úteis para o `dvc_ingest.yml` e para o treino futuro. **Pré-requisito (decisão 9 revista 6 dez)**: a persistência dos labels `mode='live'` é o que vai permitir ao gate migrar de `test_macro_f1` para `rolling_f1_live_24h`; quanto mais cedo os dados forem fluindo, mais cedo temos sinal real para a comparação de promoção.
- [x] Extender `ClassifyRequest` para aceitar `mode` e `request_id` (PR #23). Os dois são **opcionais**, para os pedidos manuais continuarem a funcionar; o `mode` aceita qualquer texto e um valor que não seja `sandbox` nem `live` só gera um aviso no log, para nunca falhar um lote do leaderboard. Só `live` conta como tráfego live

**Domingo 6**

- [x] Guardar as predictions no Postgres com o `request_id` (sem tocar no `/classify` crítico: escrita assíncrona, erros apanhados e logados mas nunca a bloquear a resposta) (9 Dez, `src/serving/store.py`: previsões e labels, uma linha por voo, com o voo inteiro em `instance`; thread própria em vez de `BackgroundTasks`, ver decisão 9 Dez; o JSONL fica como cópia)
- [x] **Filtrar `sandbox` das métricas de produção** `[fb-leaderboard]`: os contadores do `/metrics` têm a label `mode` (`live`, `sandbox` ou `other` para pedidos sem `mode` ou com outro valor); dashboards e alertas filtram `mode="live"`. Métricas: `laia_classify_requests_total{mode}`, `laia_flights_classified_total{mode, prediction}`, `laia_labels_received_total{mode}`, `laia_labels_store_errors_total`
- [x] Novos testes (PR #23):
  - Formato exato do leaderboard (exemplos copiados da página do leaderboard) em `tests/serving/test_leaderboard_format.py`
  - `/labels` com `mode='sandbox'` + `/labels` com `mode='live'` ficam guardados com o modo de cada um
  - `/classify` responde a um lote de 1000 voos (na imagem Docker: 0,04 s, limite 30 s)

**Segunda 7**

- ~~Carregar `lookup_tables.pkl` no `load_model()`~~ deixa de ser precisa: as tabelas vão dentro do pipeline e o `load_model()` fica igual (decisão 7 Dez)
- [x] Subir nova imagem com o modelo final; confirmar que o leaderboard continua a receber respostas (10 Dez 17:42: Promote com `force` → `:production` com o v5 na VM2, contract tests OK, `MONITORING_DSN` mantido; o v4 ficou em `:previous-production` para rollback)
- [x] Ajudar o Rodrigo a expor `/metrics` com `prometheus-fastapi-instrumentator` (latência, pedidos e status HTTP por endpoint; os scrapes ao próprio `/metrics` não contam)

**Terça 8**

- [x] Escrever a secção "Inference API" dentro do capítulo 3 do relatório (schemas, validação, handling do sandbox, formato do leaderboard, robustez do `/labels`) (11 Dez, #55)
- [x] Preparar demo: `curl` manual à API com sample real e mostrar a resposta no formato correto — `scripts/demo_api.sh` (health, voo real, nulos/valores nunca vistos, 422, `/labels`, `/metrics`), com `mode="demo"` para não se misturar com o live

**Quarta 9**

- [x] Rever os capítulos dos colegas (11 Dez: reviews dos #54–#58)
- [ ] Preparar slide + explicação da própria parte

### D · Rodrigo – CI refactor, staging deployed, monitorização, drift, DVC no CI/CD

**Sábado 5**

- [X] **Refactor da CI `[fb]`**: novo workflow `images.yml` (matrix com training e serving em paralelo, ubuntu-latest, cache buildx por scope, tags `:sha-<short>` + `:pr-<num>` / `:latest` / `:base`). Escrito em 6 dez; testado no primeiro PR a merge
- [X] Na `main`, o mesmo workflow dá push a `:latest` de treino e `:base` de serving — feito no `images.yml` via tags condicionais por `github.event_name`
- [X] Workflow `train.yml` refactor: tudo corre dentro de `laia-training:latest` (DVC pull + train + promote); runner só precisa de Docker; `MLFLOW_TRACKING_URI=http://localhost:5000` via `--network host` em vez de IP hardcoded **Nota (8 Dez):** os runs de 7 Dez falharam no `dvc pull` (`Permission denied: .dvc/config.local`): a imagem corre como uid 1000 e o checkout é do runner (uid 1001 na VM1). Corrigido com `--user "$(id -u):$(id -g)" -e HOME=/tmp` nos 3 `docker run`
- [X] Confirmado em 6 dez que `scripts/smoke_test_{training,serving}.sh` não estão referenciados em nenhum workflow — ficam só para dev-local (documentado no CLAUDE.md). **Apagados a 10 Dez (#46):** a CI já faz o mesmo (`images.yml` constrói as imagens, os contract tests do `promote.yml` testam a API no contentor)
- [X] **Skeleton LaTeX no repo** (decisão 7 ajustada 6 dez): `report/main.tex` com template IEEE e as 5 secções pré-criadas com dono e `\todo{...}`; cada colega edita a sua secção via PR na `main`; Rodrigo faz download do `.tex` e cola no Overleaf pessoal para compilar e partilha o PDF com o grupo

**Domingo 6**

- [x] **Ligar a cadeia CI/CD de ponta a ponta** (7 Dez; o passo do gate entrou com o PR #30 a 8 Dez): antes, o `train.yml` deixava o modelo em `staging` e a cadeia parava aí, e o `build.yml` só corria à mão com o modelo `production`. Ficou assim:
  `train.yml` → `build.yml` (imagem `:staging`) → `promote_staging.yml` (contract tests + gate → `production`) → `deploy.yml` (`:production`)
  - `build.yml` corre sozinho (`workflow_run`) depois do `train.yml` e gera `laia-serving:staging` com o modelo `@staging` (hoje só gera `:latest` e `:<sha>` com o `@production`)
  - `promote.yml` (o `promote_staging.yml` da tarefa seguinte), ao promover, põe também a tag `:production` na imagem que passou
  - `deploy.yml` corre depois do `promote_staging.yml` (em vez de depois do `build.yml`)
  - `ci.yml` deixa de correr duas vezes em cada PR: tirar o trigger `push:` e ficar só com `pull_request`
  - Depende de: quality gate do Duarte (PR #30); porta 8080 no `deploy.yml` (PR #23 do Tiago)
- [x] **Staging deployado `[fb]`** (7 Dez; workflow `promote.yml`, contract tests em `src/serving/contract_tests.py` em vez de `.sh`, testados na CI; a comparação usa `macro_f1` até o Alex gravar `test_macro_f1`, e os alertas só entram quando houver Alertmanager, via `ALERTMANAGER_URL`): compose `docker/staging.compose.yml` corre `laia-serving:staging` na VM1 porta 8001; workflow `promote_staging.yml` após promoção do Duarte:
  - `docker pull ghcr.io/.../laia-serving:staging` na VM1 (imagem gerada pelo `build.yml`, ver tarefa anterior)
  - Reinicia o container de staging
  - Corre `scripts/staging_contract_tests.sh` contra `http://localhost:8001`:
    - `/health` responde `ok`
    - `/classify` com CI sample (1200 voos) devolve 1200 classificações em menos de 30 s
    - Latência média < 100 ms por voo em lotes de 100
    - Nenhum erro 5xx em 1000 pedidos mal formatados (robustez)
    - As 3 classes aparecem na saída (não está a degenerar para uma só)
    - **(revisto 6 dez)** Sem assertion de qualidade aqui — o `quality_gate.py` do Duarte lê métricas da run no MLflow; o ci_sample é in-sample para o modelo final e a distribuição é estratificada, portanto qualquer macro-F1 aqui engana
  - **Promoção automática condicional (decisão 9, revista 6 e 7 dez)**: se os contract tests passam **e** `test_macro_f1_staging > test_macro_f1_production + 0,005` (mesmo test set jul-dez 2023, lido das métricas da run no MLflow — migra para `rolling_f1_live_24h` do `/labels` quando houver volume suficiente) **e** nenhum alerta ativo em produção no Prometheus → promove a `:production` automaticamente. Caso contrário, **a produção fica como está** (revisto 7 dez); para promover à mesma, corre-se o `promote.yml` à mão com `force` (só quem tem acesso de escrita; a run regista quem foi).
- [x] Workflow `deploy.yml` passa a usar `:production` em vez de `:latest` (a tag `:production` é posta pelo `promote.yml`, que depois chama o `deploy.yml`)

**Segunda 7**

- [x] **Prometheus + Grafana na VM2** `[enunciado 3C]` (9 Dez, #39: a correr na VM2; Prometheus lê a API, Grafana em `http://10.17.0.240:3000` pela VPN): `docker/monitoring/compose.yml` com Prometheus (scrape `/metrics` da API a cada 15 s), Grafana (dashboards provisionados do repo, porta 3000), Alertmanager (sem email até haver conta SMTP) e node-exporter (textfile collector para o F1 do Duarte); deploy pelo workflow `monitoring.yml` na VM2. Secret `GRAFANA_ADMIN_PASSWORD`
- [x] API expõe `/metrics` via `prometheus-fastapi-instrumentator` (feito pelo Tiago na API, com contadores por `mode`) (histogram de latência, counter de pedidos, counter de predictions por classe, counter de erros)
- [x] Métricas **por subgrupo** `[enunciado 3C]`: gauges `prediction_rate{carrier, origin, class}` e `rolling_macro_f1_24h{carrier}` / `{origin}` para **top-10 carriers + top-20 aeroportos**; tudo o resto agregado num label `other` (decisão 6, senão o Grafana fica ilegível com 372 aeroportos); alimentadas pelo script do Duarte via textfile collector. **Ligação (8 Dez):** `rolling_f1.yml` corre o `compute_rolling_f1.py` de hora a hora na VM2 e escreve em `/home/admin/laia-textfile`; os painéis por companhia e aeroporto estão no dashboard. **Depende de:** tabelas + Postgres aberto à VM2 (eu, terça) → Tiago grava previsões e labels no Postgres. Nota para o Duarte: o script gera um nome de métrica por subgrupo (`subgroup_carrier_AA_macro_f1_24h`) em vez de labels (`{carrier="AA"}`); funciona, mas com labels os painéis e alertas ficam mais simples **(9 Dez)** Ligadas e testadas com dados simulados; com labels (`laia_subgroup_macro_f1{group, value}`) e volume, para o alerta `SubgroupDegradation`. Números reais quando o Tiago gravar o live
- [x] Dashboard Grafana base com: pedidos/s, latência p50/p95, taxa de erros, predictions por classe, macro-F1 24 h (9 Dez, #39, no Grafana da VM2: `docker/monitoring/grafana/dashboards/laia.json`; os painéis de F1 ficam vazios até haver previsões e labels live no Postgres, ver terça)

**Terça 8**

- [x] **Drift detection** `[enunciado 3C]` (9 Dez, no PR #39; testado com tráfego simulado no Postgres → textfile → Prometheus; valores reais quando o Tiago gravar o live; ver decisão 9 Dez): script `src/monitoring/drift.py`, corrido de hora a hora pelo `rolling_f1.yml`, que calcula:
  - PSI (Population Stability Index) entre a distribuição de cada feature nas últimas 24 h e a distribuição no treino
  - Chi² para categóricas (`OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`)
  - Diferença de macro-F1 das últimas 24 h vs baseline do treino
  - Expõe tudo como métricas Prometheus
- [x] **Alertas** `[enunciado 3C]` (9 Dez, no PR #39: regras em `docker/monitoring/prometheus/rules/`, testes `promtool` na CI; extra `LabelShift`, `ApiDown` e `MonitoringStale`. **Email:** `laiaatrasados@gmail.com` → os 4; alerta de teste enviado a 9 Dez (`alertmanager_notifications_total{integration="email"} 1`, 0 falhados). Buckets de latência até 30 s (review do Alex no #39: com os de omissão o `LatencyRegression` nunca disparava)) — destino **email para os 4** via Alertmanager (decisão 8):
  - `macro_f1_24h < 0,32` durante mais de 2 h → alerta `Performance degradation`
  - `psi_any_feature > 0,25` → alerta `Input drift`
  - `prediction_latency_p95 > 5s` → alerta `Latency regression`
  - `error_rate_5xx > 1%` → alerta `API errors`
  - **Subgrupo:** algum carrier com macro-F1 < 0,25 com volume > 50 voos/24 h → alerta `Subgroup degradation` (**obrigatório pelo enunciado 3C**: "Identify performance degradation affecting specific subgroups, even when overall performance remains relatively stable")
- [x] `train.yml`: input `final` no `workflow_dispatch` (run final do Alex pela cadeia gate → staging → contract tests → promote; precisa do `--final` do PR #37) e `PYTHONPATH=/repo/src` no treino, para usar o código do commit e não o da imagem `:latest` antiga (o `images.yml` reconstrói-a em paralelo no mesmo merge)
- [x] **Criar as tabelas de monitorização na VM1** (feito 9 Dez) (schema do Duarte, #30): `scripts/setup_monitoring_db.sh` (passos em `docs/runbook.md`) cria tabelas e view a partir da rede Docker do MLflow, e o role `monitoring_writer` (só SELECT/INSERT no schema `monitoring`), que é o que a VM2 usa; o Duarte confirma tabelas e view
- [x] **Postgres da VM1 acessível à VM2** (feito 9 Dez: serviço `laia-pg-firewall` na VM1, testado que a VM2 entra e a VPN não; falta só o secret `MONITORING_DSN`) (desbloqueia o Tiago a gravar predictions/labels e o rolling F1 no Grafana): a 5432 já está publicada no compose do MLflow, só em localhost salvo `POSTGRES_BIND=10.17.0.236` no `.env` da VM1. ⚠️ Portas publicadas pelo Docker passam ao lado do `ufw`: regra na chain `DOCKER-USER` **com `-i <interface>`** (sem ela corta também o MLflow, que fala com o Postgres pela bridge). Passos em `docs/runbook.md`. Secret `MONITORING_DSN` = `postgresql+psycopg://monitoring_writer:...@10.17.0.236:5432/mlflow` (o `deploy.yml` já o passa à API quando existe)
- [x] Testar rollback (decisão 12, só manual) (9 Dez): workflow `rollback.yml` (à mão; sem tag volta à imagem anterior à última promoção, `:previous-production`, que o `promote_to_production.sh` guarda a cada promoção; re-tag + alias `@production` + deploy + verificação de que a VM2 serve a versão certa); procedimento em `docs/runbook.md`. **Teste real:** produção → imagem `23fb03e` (modelo v4) em **63 s**, e rollback do rollback sem argumentos de volta à imagem anterior em **77 s**, ambos com a verificação na VM2 verde; objetivo < 5 min cumprido. Auto-rollback descartado por risco de loop quando o problema é drift.

**Quarta 9**

- [x] **Treino contínuo (bónus)** `[enunciado 3C-bónus]` (10 Dez, #46; 1.ª run na VM2 às 17:45 com `simulate_alert`: detetou o alerta, encontrou o Train das 16:58 e o cooldown travou o retreino, como devia; de 6 em 6 h, lê os alertas do Prometheus e lança o Train com `final`; um retreino por 24 h no máximo; ver runbook): workflow `continuous_train.yml` agendado a cada 24 h que:
  - Corre o drift script
  - Se algum alerta disparou, aciona o `train.yml` automaticamente
  - O novo modelo passa pelo mesmo gate; se chegar a staging e passar os contract tests, dispara email ao grupo a pedir aprovação de production
- [x] **DVC integrado no CI/CD + retenção** `[enunciado 6A-bónus]` (10 Dez: `dvc_ingest.yml` + `src/monitoring/ingest.py` escritos; testados em SQLite e num Postgres 16 descartável, incluindo a retenção e o `DELETE`, e com os 13,3 M de voos reais (~6 s, ~3,5 GB de RAM); 1.ª run na VM1 às 17:46 com `dry_run`: 14 000 voos live com atraso real no Postgres (até 27 fev 2024), todos novos, o parquet passaria a 13 289 415 linhas; nada alterado; o `GITHUB_TOKEN` não pode abrir PRs neste repo, por isso o resumo da run deixa o link): workflow `dvc_ingest.yml` agendado que puxa os labels novos do `/labels` endpoint (Postgres), filtra `mode='live'`, acrescenta ao `data/processed/flights.parquet`, faz `dvc add` + `dvc push` para o remote da VM1, e abre PR automático com o `.dvc` atualizado. Fecha o loop dados → treino → dados. **Retenção (decisão 11)**: no mesmo workflow, exportar linhas com `received_at < now() - 90 days` para `data/monitoring/{predictions,labels}_YYYY-MM.parquet` via DVC antes de truncar; para o projeto de 1 mês o caminho nunca dispara, mas fica demonstrado e documentado no relatório.
- [x] **Rounds de 2024+** `[enunciado]` (10 Dez: `tests/monitoring/test_rounds.py` com a referência e as regras reais: um mês igual ao treino dá PSI < 0,002, uma companhia nova a 30 % dá PSI 2,5 (> 0,25, `InputDrift`), mais atrasos dão PSI das labels 0,30 (`LabelShift`); os alertas que o CT vigia existem nas regras; o CT lança o Train com `final`, porque sem ele o modelo registado só vê 2022): confirmar que o pipeline de drift + CT reage a dados de meses futuros sem intervenção manual; registar no capítulo 4 do relatório que isto é o mecanismo para rounds
- [x] **Verificar reprodutibilidade:** num clone limpo da `main`, seguir o README e chegar a um modelo treinado e a uma API a responder (10 Dez: clone limpo → `dvc pull` → amostras (o `ci_sample.csv` sai igual ao do git) → 188 testes → treino no `dev_sample` com MLflow local (macro-F1 0,376) → alias → `download_model.py` → API `Pipeline` a classificar. README reescrito com estes passos; corrigido: faltava o `--extra dev` no `uv sync` (sem ele não há `pytest`), não havia passos de treino nem de API, `cd` para uma pasta errada; `.python-version` com 3.12 (o `uv` escolhia o 3.14 do sistema). O download público do BTS não deu daqui: o site corta a ligação a esta rede)
- [x] Escrever o **capítulo 3 "MLOps pipeline design and implementation"** do relatório: CI/CD, imagens, staging, promoção, DVC (11 Dez, #54)
- [x] Escrever o **capítulo 4 "Monitoring and drift detection approach"** do relatório: Prometheus+Grafana, PSI/Chi², alertas, subgrupo, CT (11 Dez, #54; rolling F1 e subgrupos do Duarte no #58)

### Transversais (todos, quinta 10)

- [X] **Skeleton LaTeX no repo criado em sábado/domingo** (decisão 7 ajustada 6 dez): `report/main.tex` com template IEEE e 5 secções pré-criadas com dono e `\todo{...}`; fluxo é Git (PR por secção) e Rodrigo compila no seu Overleaf pessoal e distribui o PDF
- [x] **Capítulo 5 "Discussion of results and reflections on challenges faced"** (1 parágrafo por pessoa, max 2 páginas) (11 Dez: os 4 parágrafos, #54/#55/#56/#58)
- [x] **Abstract + introdução + conclusão** (Rodrigo monta a partir dos capítulos de todos) (11 Dez, #54)
- [ ] **Auto e peer-assessment:** cada um escreve o seu relatório individual de contribuição e preenche a matriz de peer-assessment
- [ ] **Slides + demo final (quinta tarde):**
  - Abertura (30 s): problema e arquitetura (Rodrigo)
  - Dados, features e CV (2 min): Alex
  - MLflow, quality gate, promoção (2 min): Duarte
  - API e leaderboard (2 min): Tiago
  - CI/CD, staging, monitorização, drift, CT (3 min): Rodrigo
  - Demo ao vivo com screencast de backup (3 min): todos
  - Reflexão e limitações (1 min): Alex
- [ ] **Submissão quinta à noite** + sexta de manhã apenas para ensaio final e eventual correção

---

## Dependências entre tarefas

**Pode começar já (sábado 5):** Alex (ablação + features históricas), Duarte (accuracy + quality gate), Tiago (`/labels` + verificar sandbox), Rodrigo (imagens na CI).

**Caminho crítico até ao leaderboard estável:**
`/labels` implementado → endpoint registado → imagens construídas pela CI → treino dentro da imagem → modelo novo promovido a staging → contract tests passam → promoção a production → deploy na VM2 → leaderboard a ver o novo modelo

**Caminho crítico até ao relatório:**
Features + CV + modelo final → métricas por subgrupo → monitorização a correr → drift + CT a mostrar valores → relatório → slides → ensaio → submissão

| Quem espera     | Por quê                                                   | De quem      |
| --------------- | --------------------------------------------------------- | ------------ |
| Tiago           | Schema de `predictions`/`labels` no Postgres              | Duarte       |
| Duarte          | Run final do Alex para passar pelo gate                   | Alex         |
| Rodrigo         | `/metrics` exposto na API para o Prometheus               | Tiago        |
| Rodrigo         | Métricas por subgrupo no Postgres para alimentar Grafana | Duarte       |
| Rodrigo         | Imagem de serving com modelo novo para encher staging     | CI (auto)    |
| Alex e Duarte   | Imagem de treino nova para treinar dentro dela            | Rodrigo      |

---

## Calendário e marcos de integração (6 dias)

| Dia              | Marco                                                                                                                                           |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| **Sáb 5** | Decisões em equipa; `/labels` no ar; imagens de treino e serving a construírem na CI; endpoint registado confirmado no leaderboard          |
| **Dom 6**  | Features históricas e CV temporal no treino; staging container no ar na VM1:8001 com contract tests                                            |
| **Seg 7**  | Modelo final promovido a staging → gate → production; Prometheus + Grafana a correr com métricas base                                        |
| **Ter 8**  | Drift detection + alertas no Grafana; métricas por subgrupo a fluir; API a persistir predictions e labels; capítulos do relatório começados |
| **Qua 9**  | Continuous training workflow pronto; DVC push automático; ensaio técnico fim-a-fim; drafts do relatório fechados individualmente             |
| **Qui 10** | Relatório final integrado; slides e demo; peer-assessment; **submissão à noite**                                                       |
| **Sex 11** | Buffer: ensaio final e eventual patch; **entrega oficial**                                                                                |


---

## Plano B

- **Features históricas não acabam a tempo:** entrega-se o modelo sem elas (ficam atrás da flag `--hist-features`, desligada, sem mexer no código), a CV temporal sozinha já é evidência suficiente do ponto do stor.
- **Drift detection não acaba:** entrega-se Prometheus + Grafana com métricas de latência, throughput, erros e macro-F1 rolling; o drift fica como limitação declarada no relatório.
- **Alertas automáticos não acabam:** mostram-se os queries do Grafana prontos e explica-se que o destino é email/Slack.
- **Continuous training não acaba:** fica como "projetado, não implementado" e escreve-se o diagrama. Não é obrigatório.
- **DVC push auto não acaba:** mantém-se o DVC só a montante (treino) como no checkpoint; perde-se metade do bónus de DVC mas mantém-se a integração mínima.
- **Staging na VM1 pisa o MLflow:** cai-se para staging efémero no runner da CI (docker run + testes + docker stop).
- **Modelo novo rebenta no leaderboard:** `git revert` do deploy + `promote_model.py --to-alias production --version <anterior>` + redeploy. Testado terça.

---

## Decisões fechadas (sábado 5 de manhã)

Fechadas 12 decisões (as 7 já marcadas no plano + 5 que ficaram implícitas e se descobriram ao detalhar o fluxo do leaderboard e o storage). O racional de cada uma está nas linhas de 5 Dez do log em baixo.

- `monitoring` como schema no mesmo Postgres do MLflow (1)
- Janela rolling macro-F1 em 24 h (principal) + 6 h (secundária) (2)
- CV temporal com 5 folds, test_size 30 dias (3)
- Features históricas com janela de 30 dias (4)
- CT acionado por drift/degradação, nunca por cron — **confirmado pelo enunciado 3C** (5)
- Subgrupos: top-10 carriers + top-20 aeroportos + bucket agregado "outros" (6)
- Relatório em **LaTeX no repo (`report/main.tex`), fluxo Git; Overleaf só como preview pessoal do Rodrigo** (7, ajustada 6 dez)
- Alertas por email para os 4 (8)
- Promoção a production: **automática condicional** — Opção C: automático se gate passa **e** macro-F1 nova > produção + 0,005 **e** staging contract tests passam **e** nenhum alerta ativo em produção; caso contrário, a produção fica (promoção forçada só à mão, com `force`) (9, revista 7 Dez)
- `/labels` para `request_id` órfão: persiste à mesma, nunca bloquear 200 OK (10)
- Retenção de 90 dias em Postgres; antes de truncar, exportar para Parquet via DVC (11)
- Rollback só manual, documentado em `docs/runbook.md`, testado terça 8; sem auto-rollback por risco de loop (12)

---

## Pós-entrega (depois de sexta 11)

- Defesa individual (dia a combinar): cada um tem de perceber e justificar qualquer parte do projeto, incluindo o código do colega. Ensaiar perguntas difíceis na segunda-feira seguinte entre o grupo.
- Expiração das VMs: **31 de janeiro de 2027.** Se as defesas forem depois disso, pedir prolongamento com antecedência.

---

## Pontos a lembrar ao grupo

- Commits pequenos e com mensagens úteis. Conta para a nota (evidência de "Code Versioning").
- Explica a tua parte ao grupo assim que a acabares, não só no ensaio.
- **O endpoint não pode cair.** Qualquer coisa que toque na imagem de produção passa pelo gate; qualquer deploy é testável em staging primeiro.
- **"O LLM sugeriu" não é justificação.** Cada decisão tem uma razão própria registada no log.
- Até quarta 9 à noite, a monitorização tem de estar a mostrar métricas reais do leaderboard. Se não estiver, corta-se âmbito (CT primeiro, depois alertas por subgrupo), não pipeline.
- **Sexta 11 é apenas buffer.** O objetivo é submeter quinta à noite; sexta só serve para apagar fogos.

---

## Log de decisões (continuação do checkpoint)

| Data  | Questão                             | Decisão                                                                                                              | Motivo                                                                                                                                                | Quem propôs |
| ----- | ------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| 5 Dez | Staging deployado                     | Container na VM1 porta 8001 com imagem `:staging`; contract tests contra ele antes de promover a `production`     | `staging` como alias no Registry não protege contra bugs de arranque; staging real apanha regressões antes do leaderboard                            | Grupo        |
| 5 Dez | Features históricas                   | Pré-calculadas no treino, serializadas junto do modelo, carregadas na imagem de serving; `/labels` só alimenta próximo treino | `/classify` fica auto-contido e não cai se o storage cair; previsões determinísticas por imagem simplificam testes                          | Grupo        |
| 5 Dez | CI antes do treino                    | Workflow dedicado em cada PR constrói imagens de treino e serving; o treino corre dentro da imagem de treino, não com `uv sync` no runner | Feedback do stor; reprodutibilidade definida pela imagem, não por ferramentas locais; o runner da VM1 fica mais simples                | Grupo        |
| 5 Dez | Quality gate                          | macro-F1 > 0,35 e > produção - 0,01 e F1_severe > 0,15 e todos os folds > 0,32                                  | Ficou em aberto no checkpoint; números vêm do baseline atual (0,38) mais uma margem razoável                                                        | Duarte       |
| 5 Dez | Monitorização                         | Prometheus + Grafana na VM2; API expõe `/metrics`; métricas de infra, modelo e subgrupo                              | Pedido do enunciado; Prometheus é padrão e integra-se com Grafana nativamente; a VM2 tem recursos para correr isto ao lado da API                   | Rodrigo      |
| 5 Dez | Drift detection                       | PSI para numéricas, Chi² para categóricas, janela 24 h vs treino                                                     | PSI e Chi² são standard, interpretáveis (0,1 moderado, 0,25 significativo) e baratos de calcular                                                    | Rodrigo      |
| 5 Dez | DVC integrado no CI/CD (bónus)        | Workflow puxa labels do `/labels` endpoint, acrescenta aos dados e faz `dvc push` com PR automático                 | Enunciado 6A pede "integração no CI/CD"; fecha o loop dados → treino → dados e dá peso ao bónus de DVC                                            | Rodrigo      |
| 5 Dez | Prazo interno                         | Quinta 10 fim do dia; sexta 11 é buffer                                                                              | Nunca entregar no último dia útil; margem para apagar fogos sem comprometer a entrega                                                               | Grupo        |
| 5 Dez | **(1) Schema predictions/labels**     | Schema `monitoring` no mesmo Postgres do MLflow                                                                      | Reaproveita a infra que já corre na VM1; volume baixo (~48 k linhas/dia); backup único; sem novo container para manter                              | Grupo        |
| 5 Dez | **(2) Janela rolling macro-F1**       | 24 h principal + 6 h secundária                                                                                      | A de 24 h alinha com o scoring do leaderboard e permite comparação direta; a de 6 h reage mais depressa a problemas agudos para alertas internos  | Grupo        |
| 5 Dez | **(3) CV temporal: nº de folds**      | `TimeSeriesSplit` com 5 folds, test_size 30 dias                                                                     | Feedback do stor; o split único sobrestima/subestima com um fold de sorte; 3 folds dão pouca estabilidade, 7 duplicam o tempo de treino sem ganho    | Grupo        |
| 5 Dez | **(4) Janela features históricas**    | 30 dias                                                                                                              | 7 dias dá sinal demasiado ruidoso; 90 esborrata sazonalidade mensal; 30 captura efeitos recentes (tempestades, operação do mês) e tem estatística estável | Grupo        |
| 5 Dez | **(5) Trigger do treino contínuo**    | Só acionado por drift ou degradação de performance, nunca por cron                                                  | **Confirmado pelo enunciado 3C-bónus**: "Implement automated retraining triggered by detected drift or performance degradation"                      | Enunciado    |
| 5 Dez | **(6) Subgrupos monitorizados**       | Top-10 carriers + top-20 aeroportos + bucket agregado `other`                                                        | Enunciado 3C pede "relevant subgroups" (não todos); 372 aeroportos tornava o Grafana ilegível; os `other` continuam a contar para o F1 global          | Grupo        |
| 5 Dez | **(7) Formato do relatório**          | LaTeX / Overleaf partilhado, template IEEE                                                                           | O grupo vai editar em paralelo; o Overleaf resolve conflitos de LaTeX melhor que markdown + pandoc; template IEEE é universal para defesa             | Grupo        |
| 5 Dez | **(8) Destino dos alertas**           | Email para os 4 via Alertmanager                                                                                     | Não exige infra nova (SMTP do DEI ou Gmail); evita Slack (burocracia de criar workspace); fica no histórico do email para evidência                  | Rodrigo      |
| 5 Dez | **(9) Promoção a production**         | **Automática condicional (Opção C)**: auto se contract tests passam **e** macro-F1 nova > produção + 0,005 **e** nenhum alerta ativo; caso contrário, aprovação manual (GitHub Environment) | Mais pontos na dimensão "CI/CD Automation"; protege contra o caso dúbio (ganhos marginais) e contra promover para dentro de um incêndio; humano só decide quando a máquina não tem confiança | Rodrigo |
| 5 Dez | **(10) Labels órfãos**                | Persistir à mesma na tabela `labels`; a view `prediction_vs_label` só junta o que casa                              | O `/labels` tem de devolver 200 sem falhar (requisito do leaderboard); os órfãos continuam úteis para o `dvc_ingest.yml` e treino futuro             | Grupo        |
| 5 Dez | **(11) Retenção Postgres**            | 90 dias nas tabelas `predictions` e `labels`; exportar para Parquet via DVC antes de truncar                        | Evita crescimento indefinido do disco partilhado com MLflow; o DVC preserva o histórico completo; para 1 mês de projeto nunca dispara mas fica demonstrado | Rodrigo    |
| 5 Dez | **(12) Trigger de rollback**          | Só manual; procedimento em `docs/runbook.md`; testado na terça 8                                                    | Auto-rollback tem risco de loop (novo modelo mau → antigo também → CT retreina → ...); falsos positivos do alerta podem rebentar produção; humano confirma em 5 min | Grupo |
| 6 Dez | **CV temporal: implementação dos folds** | Folds feitos por data (`pipeline.data.time_folds`), não com `TimeSeriesSplit`: 5 janelas seguidas de 30 dias, de 2023-02-01 a 2023-06-30; cada fold treina com todos os voos anteriores à sua janela (janela expansiva). Métricas no MLflow: `cv_fold_1_macro_f1` … `cv_fold_5_macro_f1`, `cv_macro_f1_mean`, `cv_macro_f1_std` (`--cv` no `train.py`) | O `test_size` do `TimeSeriesSplit` conta linhas e não dias (~500 mil voos por mês), por isso não dá janelas de 30 dias. As janelas acabam onde começa o teste (2023-07-01), para o teste jul–dez só ser usado uma vez, na avaliação final. A janela expansiva imita o treino real, que usa todo o histórico disponível | Alex |
| 7 Dez | **Ablação: validação, não teste** | A ablação do `DAY_OF_MONTH` compara-se na validação jan-jun 2023 e na CV (`cv_macro_f1_mean`); sai se sem ele não piorar mais de 0,005 | O teste jul-dez só se usa uma vez, no modelo final; escolher features pelo teste é escolher pelo teste. Corrige a tarefa do Alex, que dizia jul-dez; o `docs/dados.md` já dizia validação. Modelo mais simples generaliza melhor para 2024 | Grupo |
| 7 Dez | **Features históricas: NaN e flag** | Sem histórico (início de 2022, chaves nunca vistas, grupos com < 10 voos na janela) → NaN, igual no treino e na API; atrás de `--hist-features`, desligada por omissão até melhorar o `cv_macro_f1_mean` | Média global na API e NaN no treino dariam ao modelo valores que nunca viu; o LightGBM trata NaN nativamente, como já faz com as categóricas. A flag deixa entregar sem elas se não acabarem a tempo, sem mexer no código | Grupo |
| 7 Dez | **Grid de hiperparâmetros** | `num_leaves` {31, 63} × `learning_rate` {0,05, 0,1} × `n_estimators` {200, 500}, 5 folds, no `dev_sample`; ganha o maior `cv_macro_f1_mean` | 40 treinos cabem no tempo que falta; com os 13 M de voos seriam horas | Grupo |
| 7 Dez | **Tabelas históricas dentro do pipeline** | Transformer sklearn no pipeline único (tabelas calculadas no `fit`), não `lookup_tables.pkl` à parte; cai a tarefa do Tiago de o carregar no `load_model()` | O `CLAUDE.md` proíbe feature engineering fora do pipeline; modelo e tabelas ficam no mesmo artefacto e nunca se desencontram; a API não muda | Grupo |
| 7 Dez | **Promoção a production: casos extra** | Mesma versão do modelo em staging e production (só mudou código ou imagem) → automática, os contract tests são a verificação; sem métrica em comum para comparar → a produção fica; sem Alertmanager → alertas não verificados, dito no resumo da run | Sem isto, uma mudança só na API (ex.: PR do Tiago) ficava sempre à espera de aprovação, porque o ganho de macro-F1 é 0; comparar métricas diferentes (teste vs validação) daria uma decisão sem sentido | Rodrigo |
| 7 Dez | **(9 revisão) Modelo que não é melhor** | Se o staging não bate a produção por mais de 0,005, ou há alertas ativos, a produção fica como está e a VM2 não é reiniciada; para promover à mesma corre-se o `promote.yml` à mão com `force`; correr à mão já é a aprovação (só os 4 têm acesso de escrita) e a run regista quem foi. Sem Environment com aprovadores: o plano gratuito do GitHub não os permite em repos privados | O gate já trava regressões de mais de 0,01 antes do staging, por isso o que chega aqui sem ganho é praticamente um empate e manter a produção é o seguro; pedir aprovação em cada empate deixava a cadeia parada à espera de um clique. Os casos em que vale a pena promover sem ganho (dados mais recentes, correção de leakage) são raros e quem os provoca sabe | Grupo |
| 8 Dez | **Modelo dentro da imagem de staging** | Depois de um treino, o `build.yml` mete o modelo `@staging`; depois de uma mudança de código, o `@production`; a versão fica em `model/registered_version.txt` e o `promote.yml` compara e promove essa versão. O `train.yml` passa a correr com `--cv` | Com o `@staging` sempre, um merge só de API (ex.: `/metrics` do #34) era construído com um modelo novo que não é melhor e a produção ficava, por isso o código nunca chegava à VM2 (review do Alex no #36). Ler a versão da imagem também evita promover outra versão se o alias mudar entre o Build e o Promote. O `--cv` dá ao gate do Duarte as `cv_fold_*` | Rodrigo + Alex |
| 6 Dez | **(7 revisão) Formato do relatório**  | Skeleton LaTeX em `report/main.tex` no repo como source of truth; cada colega edita a sua secção via PR; Rodrigo faz download do `.tex` e cola no Overleaf pessoal para compilar e distribui PDF | Overleaf partilhado precisava de plano pago (free limit: 1 collaborator); evitar pagamento e manter a estrutura de owners por secção; Git continua a dar evidência de "code versioning" nos PRs do relatório | Rodrigo |
| 6 Dez | **(9 revisão) Comparação de promoção** | Gate usa `test_macro_f1` / `test_f1_severe_delay` / `cv_fold_*_macro_f1` lidos da run no MLflow (teste jul-dez 2023, avaliado uma vez antes de retreinar com tudo); contract tests do staging ficam só smoke (latência, 3 classes, sem 5xx). Quando o `/labels` tiver volume suficiente, comparação migra para `rolling_f1_live_24h` | Alex flagged: ci_sample é in-sample para o modelo final e tem distribuição estratificada (não real), portanto qualquer macro-F1 medido aí dá verde sempre; qualidade tem de vir da run + test set que o modelo não viu | Alex + Duarte + Rodrigo |
| 6 Dez | **Porta da API em produção**          | Host 8080 → container 8000 (`-p 8080:8000`)                                                                          | A porta 8000 está bloqueada nas VMs 10.17.0.x (email do leaderboard); o container continua a escutar na 8000, só muda a porta exposta | Tiago |
| 6 Dez | **`mode` no `/classify`**             | Opcional e aceita qualquer texto; um valor fora de `sandbox`/`live` só gera aviso no log; só `live` conta para monitorização | Um 422 por um valor inesperado faria perder um lote inteiro do leaderboard; opcional para os pedidos manuais (curl, testes) continuarem a funcionar | Tiago + Rodrigo |
| 6 Dez | **Labels persistidas na VM2**         | JSONL em `/home/admin/laia-labels` na VM2, montado em `/tmp/laia` no container; o deploy cria a pasta com dono uid 1000 | Dentro do container perdiam-se em cada deploy; sem o dono certo a API (uid 1000) não consegue escrever e o `/labels` responderia 200 sem gravar nada. Provisório até à escrita no Postgres | Tiago + Rodrigo |
| 7 Dez | **Chaves das features históricas** | As 5 features da lista de sábado (`avg_delay_carrier_last_30d`, `pct_severe_carrier_last_30d`, `avg_delay_origin_last_30d`, `pct_severe_origin_hour_last_30d`, `avg_delay_route_last_30d`); a justificação "features históricas dentro da imagem" passa a referir estas tabelas em vez de `(carrier, origin, hour, dia_da_semana)` | O plano tinha duas definições diferentes; a lista de sábado é a que foi detalhada (chave, estatística e janela por feature) e é a que está implementada em `pipeline/history.py` | Alex + Rodrigo |
| 7 Dez | **Ablação do `DAY_OF_MONTH`: resultado** | **Sai** no `train.py` (`ALWAYS_DROP`, em todas as runs; o `--drop` só acrescenta) (9 features nos modelos novos); o `add_features` continua a calculá-lo; a API não muda | Pela regra acima: sem ele o `cv_macro_f1_mean` desce 0,0025 nos dados completos (0,3810 → 0,3785, runs `dc04e4ab` e `e4141f57`) e 0,0013 no `dev_sample` (runs `47bb16df` e `9218f62e`), menos que o limite de 0,005. Pelo `--drop` e não no `add_features` porque o modelo em produção foi guardado com uma referência a essa função e espera 10 features: tirá-la da função partia o `/classify` no próximo deploy (apontado pelo grupo no PR #33) | Alex + Grupo |
| 7 Dez | **Margem para mudanças no modelo** | Uma mudança no modelo (feature, hiperparâmetros) só entra se melhorar o `cv_macro_f1_mean` em **mais de 0,005**; as features históricas confirmam-se nos dados completos antes de ligar | Coerente com a regra do `DAY_OF_MONTH`; com `cv_macro_f1_std` ≈ 0,011, diferenças menores são ruído. No `dev_sample`, `--hist-features` deu +0,0023 (runs `409e7083` e `00d4e0d6`) e o F1 de severe desceu: não chega | Grupo |
| 7 Dez | **Grid: resultado** | Ganha `num_leaves=63`, `learning_rate=0,1`, `n_estimators=500` (`cv_macro_f1_mean` 0,3792, o desvio padrão mais baixo, run `409e7083`); passam a ser os valores por omissão do `train.py`. Se der tempo, uma run com `num_leaves=127`, porque o vencedor ficou no limite do grid | O grid (8 runs, `experiment=cv_grid`, `dev_sample`) escolhe pelo maior `cv_macro_f1_mean`; a configuração anterior (31 · 0,05 · 300) ficou entre as piores (vizinha `31 · 0,05 · 200` com 0,3608) | Grupo |
| 7 Dez | **Features históricas: resultado** | Ficam **desligadas** (`--hist-features` continua no código, desligada por omissão) | Nos dados completos, com `63 · 0,1 · 500`, o `cv_macro_f1_mean` desce de 0,3809 para 0,3769 e o desvio padrão passa de 0,0088 para 0,0296 (runs `1b80fc7d` e `e71ccf9f`). As tabelas congeladas envelhecem: com a tabela do mês anterior ajudam (fold 5, junho: 0,4218), com a de um mês atípico prejudicam (fold 1, fevereiro com a tabela de janeiro: 0,3294; validação jan–jun com uma só tabela de dezembro: 0,3532). Só compensariam com retreino frequente | Alex (regra do grupo) |
| 7 Dez | **`num_leaves=127`** | Não entra; fica `num_leaves=63` | `cv_macro_f1_mean` 0,3800 contra 0,3792 no `dev_sample` (+0,0008, run `33ef39ce`), abaixo da margem de 0,005: o grid já estava no patamar | Alex (regra do grupo) |
| 8 Dez | **Run final: `--final` no `train.py`** | Uma só run: CV (`cv_fold_*`), treino com 2022 + jan–jun 2023 avaliado uma vez no teste jul–dez (`test_*`, com a matriz de confusão do teste), e retreino com 2022+2023 completo, que é o modelo registado; tag `final=true` (posta pelo `train.py` depois da run, porque o `log_training_run` não aceita tags extra). Sem `macro_f1` de validação | O gate e o Promote leem `test_*` e `cv_fold_*` da mesma run; jan–jun 2023 está dentro do treino do modelo registado, por isso um `macro_f1` aí seria in-sample. Sem métrica em comum com a produção atual (v4), a primeira promoção precisa de `force` (combinado nos reviews do #36 e #30) | Alex |
| 9 Dez | **Grid: confirmação nos dados completos** | Fica `63 · 0,1 · 500` (valores por omissão do `train.py`) | Nos dados completos ganha só +0,0024 à configuração anterior `31 · 0,05 · 300` (`cv_macro_f1_mean` 0,3809 contra 0,3785, runs `1b80fc7d` e `e4141f57`), abaixo da margem de 0,005: empate dentro do ruído. Como o valor por omissão já tinha mudado a 7 Dez, voltar atrás também seria uma mudança sem ganho; desempate pela estabilidade entre folds (`cv_macro_f1_std` 0,0088, o mais baixo). O custo não pesa: ~18 ms contra ~9 ms por lote de 1000 voos (limite 30 s) e 64 s contra 42 s de treino (medido pelo Tiago) | Grupo (PR #37) |
| 9 Dez | **Escrita no Postgres fora do pedido** | Previsões e labels gravadas por uma thread própria da API, com fila limitada (200 lotes; cheia → o lote é descartado e contado), timeout de 5 s a ligar e 10 s por comando, `ON CONFLICT DO NOTHING`; sem `request_id` não se grava; o JSONL das labels continua | Os `BackgroundTasks` do FastAPI correm na mesma pool de threads que o `/classify`: com o Postgres lento, as escritas ocupavam as threads e o leaderboard via a API lenta. Um lote repetido não deve duplicar linhas nem falhar o lote inteiro | Tiago |
| 9 Dez | **Drift: o que se mede** | PSI por feature (companhia, origem, destino, hora de partida) e das labels live, contra um perfil dos dados de treino 2022–2023 guardado no repo (`configs/drift_reference.json`, 13,3 M voos); aeroportos fora dos 30 maiores num bin `other`; Chi² só mostrado; não calcula com menos de 500 voos em 24 h. Alertas com PSI > 0,25 | Dia da semana e mês ficam de fora: numa janela de 24 h há um ou dois dias de um só mês, por isso estariam sempre "em drift" contra um ano inteiro. Com milhares de voos por dia, qualquer diferença dá p-value ≈ 0 no Chi², por isso alerta-se pelo tamanho do desvio (PSI) e não pela significância | Rodrigo |
| 9 Dez | **Postgres para a VM2** | A VM2 entra com um role próprio (`monitoring_writer`, só SELECT/INSERT no schema `monitoring`), nunca com o utilizador do MLflow; porta 5432 publicada só no IP da VM1 e regra `DOCKER-USER -i enX0` que só deixa entrar a VM2, aplicada por um serviço systemd | Um DSN na VM2 com o utilizador do MLflow dava acesso ao Registry inteiro. O Docker passa ao lado do `ufw`; sem `-i` a regra cortava também o MLflow, que fala com o Postgres pela bridge. `iptables-persistent` desinstala o `ufw` no Ubuntu, daí o serviço | Rodrigo |
| 9 Dez | **Rollback sem procurar tags** | Cada promoção guarda a imagem que sai como `:previous-production`; o `rollback.yml` sem argumentos volta a ela (com tag, a qualquer `laia-serving:<sha>`), lê a versão do modelo de dentro da imagem e verifica que a VM2 a serve | Com o modelo dentro da imagem, mudar só o alias não muda o que a VM2 serve; com um só botão o rollback fica dentro dos 5 min mesmo para quem não conhece a cadeia | Rodrigo |
| 9 Dez | **Voo completo em `monitoring.predictions`** | Coluna `instance` (JSON) com o voo tal como chegou ao `/classify` (`FlightRecord.model_dump(mode="json")`); `schema.migrate()` acrescenta-a a tabelas já criadas; aplicada na VM1 a 9 Dez | Sem ela o `dvc_ingest.yml` não consegue voltar a fazer linhas de treino a partir do live: as colunas copiadas (carrier, origin, dest, dep_hour, day_of_week) não têm `FL_DATE`, `CRS_*_TIME`, `DISTANCE`, `CRS_ELAPSED_TIME`. Feito antes de o Tiago ligar a escrita, para não se perderem os primeiros dias | Rodrigo |
| 10 Dez | **Treino contínuo pelos alertas** | `continuous_train.yml` de 6 em 6 h na VM2 lê os alertas do Prometheus (`InputDrift`, `LabelShift`, `PerformanceDegradation`, `SubgroupDegradation`) e lança o Train com `final`; máximo um retreino por 24 h; a promoção segue a regra de sempre (melhor 0,005 ou fica a produção) | Os alertas já dizem quando o modelo envelhece; reaproveita o gate, o staging e o Promote. Sem `final` o modelo registado só via 2022. Os alertas da API não retreinam: um modelo novo não os resolve | Rodrigo |
| 10 Dez | **Dados live para o treino por PR** | `dvc_ingest.yml` junta ao parquet os voos live com atraso real (coluna `instance`), sem repetidos, faz `dvc push` e abre PR; o merge é que lança o Train. Retenção de 90 dias: exporta para `data/monitoring/` (DVC) e só depois apaga do Postgres | Uma pessoa decide quando dados novos entram num modelo; o histórico fica completo no DVC antes de sair do Postgres. Os estados dos aeroportos vêm dos dados de treino (a API não os recebe); voos sem `ARR_DELAY` ficam de fora, como no `prepare_data.py` | Rodrigo |
| 10 Dez | **Train de um merge é sempre `final`** | No `train.yml`, um `push` (merge em `src/pipeline/**` ou num `.dvc`) corre com `--final`, como o treino contínuo; sem `--final` só para experiências à mão | Review do Alex no #46: sem `--final` o modelo registado via só 2022 e o gate não tinha `test_macro_f1`, por isso os dados do ingest nunca chegavam à produção. Consequência: o próximo merge em `src/pipeline/` (ex.: #47) é uma run final. Limitação que fica: o teste (≥ jul 2023) cresce com os meses novos, e candidato e produção passam a ser medidos em períodos diferentes | Rodrigo + Alex |
| 10 Dez | **Feriados dos EUA: código entra, feature desligada** | `HOLIDAY_DAYS` (dias com sinal até ao feriado federal mais próximo, dias observados, uma só coluna) atrás de `--holidays`, desligada por omissão; o modelo final não a usa | Nos dados completos dá +0,0040 no `cv_macro_f1_mean` (0,3849 contra 0,3809, runs `286ee024` e `1b80fc7d`), abaixo da margem de 0,005 que já se aplicou às features históricas e ao `num_leaves=127`; o fold de março desce e o std sobe (0,0088 → 0,0099). Abrir uma exceção a um dia da entrega enfraquecia a regra. Fica como experiência documentada e trabalho futuro com mais anos de treino | Grupo (PR #47) |
| 10 Dez | **v5 (run final) em produção com `force`, como exceção** | Gate passou e o v5 ficou em `@staging`; o Promote automático manteve o v4 ("no metric in common": o v4 só tem `macro_f1`). Promovido à mão com `force` (Rodrigo, 17:42). Avaliado no mesmo teste jul–dez 2023, o v4 dá 0,3802 e o v5 0,3794 (confirmado fora do gate): empate, abaixo da margem de 0,005 | Sem ganho offline, a regra mantinha o v4. Exceção porque o v5 tem 2023 completo, o mais perto dos rounds de 2024, o que só o live mede: compara-se o macro-F1 live 24 h com o do v4 (0,314 no leaderboard a 10 Dez 01:18) e faz-se rollback (`rollback.yml`, ~1 min) se piorar. Conclusão para o relatório: com as features conhecidas antes da partida o modelo satura em ~0,38 (sem `DAY_OF_MONTH`; com ele o v6 dá 0,3886 no teste, ver 11 Dez); mais dados e mais capacidade não melhoram (grid +0,0024, feriados +0,0040, v4 vs v5 −0,0008) | Grupo |
| 11 Dez | **O `DAY_OF_MONTH` volta** | `ALWAYS_DROP` fica vazio: os modelos voltam às 10 features. O merge treina um modelo final que passa pelo gate e pelo Promote automático, sem `force` | Em live o v5 (sem ele) previa `severe_delay` em 41 % dos voos de 29 fev 2024 (realidade 6 %): macro-F1 0,233 nesse dia contra 0,314 do v4. Nos mesmos 38 000 voos live, 10 variantes: só o `DAY_OF_MONTH` separa as que falham das que não falham (tamanho, regularização, dados de 2023 e calendário não). Com ele, a configuração do v5 dá 0,363 em live (v4 0,364, v5 0,347) e 0,3886 no teste. Revê a decisão de 7 Dez: a ablação foi feita com a configuração da altura e não foi repetida depois da grid; com a configuração final a CV também mostra o ganho (0,3869 contra 0,3809). Feriados (+0,003 live) e pesos à raiz quadrada (melhor teste, 0,395, mas −0,033 em live) ficam de fora. Tabela em `docs/dados.md`; runs no MLflow com a tag `experiment=live_eval`. Decidido pela regra da CV (+0,006, acima da margem de 0,005); os voos live serviram para encontrar o problema e ver as classes previstas, não para escolher o modelo | Rodrigo |
| 11 Dez | **Rolling F1 pelo cron da VM2** | `scripts/cron/rolling_f1.sh` corre os dois passos do `rolling_f1.yml` de hora a hora (aos :35) pelo crontab da VM2; o schedule do GitHub fica | O GitHub correu o `rolling_f1.yml` horário 2 vezes desde 9 Dez (os `schedule` são best-effort): métricas paradas, só o `MonitoringStale` disparava. O `dvc_ingest.yml` das 04:40 também não correu; esse fica no GitHub (precisa do token para o push) e pode lançar-se à mão | Rodrigo |
| 11 Dez | **v6 em produção sem ninguém mexer (primeira promoção automática de um modelo final)** | O merge do #49 (11:19 UTC) lançou a cadeia toda: Train final (run `4192c35d`, v6) → gate → Build → Promote (contract tests + `auto=true`; alertas não verificados: o Promote corre na VM1 e o Alertmanager só ouve em localhost na VM2, por isso a regra "sem alerta ativo" nunca correu, nesta promoção nem nas anteriores) → Deploy na VM2 (11:54:45). Sem `force`. Melhoria em live a confirmar com as respostas do v6. Fica no relatório (cap. 3 e 4) como o exemplo do ciclo completo | Gate: `test_macro_f1` 0,3886 > 0,3794 (v5) − 0,01; severe 0,197; folds 0,381–0,400 (CV média 0,3869 contra 0,3809 do v5). Promote: 0,3886 > 0,3794 + 0,005, a mesma métrica nas duas runs (o "no metric in common" de 10 Dez já não acontece). Contract tests: 0,2 ms por voo, 0 erros 5xx em 1000 pedidos malformados. 35 min do merge (11:19:53) ao fim do Deploy (11:54:45). Nota de desenho: com a regra dos alertas ativa, um alerta sobre o v5 a falhar em live podia ter bloqueado a promoção da própria correção. O ciclo: monitorização (v5 a prever `severe_delay` em 41 % dos voos live) → avaliação em live (13 variantes) → correção → retreino e promoção automáticos | Rodrigo |
| 11 Dez | **v6 fica em produção, sem rollback para o v4** | Mantém-se o v6. A comparação fica no relatório como limitação, e repete-se quando chegarem as labels de 1 mar | Nos 4 dias de 2024 com labels (31 jan sandbox, 27–29 fev live), o v6 ganha ao v5 em 3 mas não ao v4: média 0,324 contra 0,346. Prevê `severe_delay` a mais em dias calmos (26 % no sandbox, real 2,5 %, v4 6 %). Não se faz rollback porque: (1) a diferença assenta em 4 dias, a maior parte num dia de 1000 voos, e no teste de 2023 (3,5 M voos) o v6 ganha (0,389 contra 0,380); (2) contrariava o gate e a regra de promoção fixados antes, no dia da entrega; (3) o relatório descreve o v6 em produção. As labels de 1 mar só chegam depois da entrega | Rodrigo |
