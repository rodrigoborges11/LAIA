# Plano até ao Checkpoint – MLOps Atrasos de Voos (v2)

Nov 3, 2026 · @alexandre · revisto a 8 Nov 2026

**Checkpoint: terça, 10 de novembro.** Entregáveis: modelo baseline, versionamento de código e experiências (Git + MLflow), CI/CD, treino e serving em containers, registo do endpoint.

**Princípio orientador:** primeiro uma fatia vertical a funcionar de ponta a ponta (modelo simples → MLflow → API → Docker → deploy → endpoint registado), depois melhorar. Um pipeline completo com um modelo fraco vale mais do que um bom modelo sem endpoint.

---

## Urgente: hoje (sexta, 6)

- [X] VMs criadas: VM1 = `rborges-mei` (`10.17.0.236`; 4 vCPUs, 8 GiB, 100 GiB) e VM2 = `rborges-mei-2` (`10.17.0.240`; 4 vCPUs, 4 GiB, 30 GiB)
- [X] Questões urgentes fechadas em equipa (ver log de decisões)
- [X] Criar um repositório novo no GitHub (privado) e dar acesso aos 4 · **Rodrigo**
- [X] Pedir IP estático para as duas VMs · **Rodrigo**
- [X] Verificar se o mecanismo de registo do endpoint já existe e que requisitos impõe (porta, URL, health check) · **Rodrigo**
- [X] Fechar as interfaces entre blocos (secção seguinte) · **Todos**

---

## Tutorial de referência

O tutorial fornecido serve só para ter uma noção de como um pipeline destes pode ser montado. Não é o baseline do projeto e as nossas decisões não dependem dele.

Para consulta, mostra por exemplo:

- Workflows do GitHub Actions encadeados (CI → treino → staging → deploy)
- Imagens Docker de treino e serving publicadas num registry
- Promoção de modelos no MLflow Model Registry
- Um quality gate antes da promoção (exercício 2)

---

## Interfaces a fechar no primeiro dia

Estas decisões permitem que os quatro trabalhem em paralelo sem se bloquearem.

- [X] **Contrato de input:** lista das colunas BTS que a API aceita e usa (nomes originais, tipos, obrigatórias ou opcionais)
- [ ] **Pré-processamento partilhado:** um único módulo Python importado pelo treino e pela API
- [X] **Formato do artefacto:** um único pipeline (pré-processamento + modelo) registado no MLflow
- [X] **Nome do modelo no registry** (a promoção usa os aliases `staging` e `production`) · proposta do **Duarte**
- [X] **Mapeamento das classes:** `on_time`, `moderate_delay`, `severe_delay`
- [X] **Variáveis de ambiente comuns:** `MLFLOW_TRACKING_URI`, `MLFLOW_MODEL_NAME`, `FROM_ALIAS`, `TO_ALIAS` · proposta do **Duarte**

---

## Divisão por pessoa

| Pessoa                 | Bloco                                       | Entrega mínima no checkpoint                                                                                      |
| ---------------------- | ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| **A** · Alex    | Dados, features, pré-processamento, treino | Script de treino parametrizável que gera um modelo baseline e regista tudo no MLflow                              |
| **B** · Duarte  | MLflow, Model Registry e métricas          | Servidor MLflow na VM1, funções de métricas, várias runs registadas, modelo versionado e promovido com aliases |
| **C** · Tiago   | API de inferência e Docker                 | `/classify` com validação e testes, imagens Docker de treino e serving                                         |
| **D** · Rodrigo | Infraestrutura, DVC e CI/CD                 | VMs, DVC, runners self-hosted, workflows de testes, treino, build e deploy, endpoint registado                     |

**Para todos:** rever os PRs dos colegas, explicar a própria parte ao grupo assim que estiver feita, registar decisões no log no fim deste documento.

---

## Tarefas por pessoa

### A · Alex – Dados, features e treino

O Alex está no caminho crítico: para o checkpoint, mais vale um modelo simples treinado cedo do que um modelo bom treinado tarde.

**Sexta 6**

- [X] Descarregar os dados BTS de 2022 e 2023 (24 meses): o dataset com um voo por linha, com alguma folga de colunas

**Sábado 7**

- [X] Carregar e filtrar voos cancelados, desviados e sem atraso de chegada válido, com tipos leves (categorias, `float32`), porque a VM1 só tem 8 GiB
- [X] Criar a variável-alvo (`on_time` < 15 min, `moderate_delay` 15-59 min, `severe_delay` ≥ 60 min)
- [X] De manhã: lista das colunas que causam leakage, para o grupo validar (o Tiago precisa dela para a API) · em `docs/dados.md`, falta a validação do grupo
- [X] EDA rápida: confirmar o número de voos, o tamanho por linha e a percentagem de cada classe; valores em falta e cardinalidade das categóricas
- [X] Script com seed fixa que gera as duas amostras a partir dos dados filtrados, estratificadas por classe e mês:
  - [X] CI: 50 voos por mês (1.200 no total), com pelo menos alguns voos de cada classe, em `tests/data/` (o Tiago e o Rodrigo precisam dela para os testes)
  - [X] Desenvolvimento: 1% dos voos, em Parquet; passar ao Rodrigo, junto com os dados, para versionar no DVC · gerada; combinado com o Rodrigo copiar `data/processed/` (127 MB) para a VM1 e descarregar lá os CSV com `scripts/download_data.py`
- [X] Feature engineering mínima (data, hora prevista, companhia, origem, destino, distância)
- [X] Implementar o split temporal: treino 2022, validação jan-jun 2023, teste jul-dez 2023 (o teste só se usa uma vez no fim; o modelo final é retreinado com 2022 + 2023)
- [X] Script de treino parametrizável, usando o helper de logging e as funções de métricas do Duarte · `src/pipeline/train.py`, testado com MLflow local (referência macro-F1 0,29; LightGBM na amostra de 1 % 0,36)

**Domingo 8**

- [X] De manhã: treinar o baseline como um único pipeline (pré-processamento + LightGBM com pesos por classe), que trata categorias nunca vistas e valores em falta, e entregar o artefacto ao Duarte e ao Tiago · registado no MLflow da VM1: `models:/flight-delay-classifier/1` (dados todos, macro-F1 0,380 na validação); assinatura em `float64`, a API tem de converter os números para `float` antes do `predict`
- [X] Treinar também o modelo de referência que prevê sempre a classe mais comum · macro-F1 0,292
- [X] Correr algumas experiências comparáveis (2 a 3 configurações) · amostra de 1 % vs. dados todos, 31 folhas × 300 árvores vs. 63 × 500; resultados em `docs/dados.md`

**Segunda 9**

- [X] Documentar as decisões de dados e features (servem para o relatório final) · `docs/dados.md`, com justificação e importância de cada feature
- [ ] Preparar a explicação da sua parte para a apresentação

### B · Duarte – MLflow, Model Registry e métricas

**Sexta 6**

- [X] Montar o MLflow em local com `docker-compose`: PostgreSQL para a base de dados e disco local para os artefactos
- [X] Propor o nome do modelo no registry e os nomes das variáveis de ambiente comuns

**Sábado 7**

- [X] Passar o MLflow (PostgreSQL + artefactos) para a VM1, assim que o Rodrigo instalar lá o Docker
- [X] Helper de logging partilhado: parâmetros, métricas, artefactos e tags (commit do Git, versão dos dados do DVC, quem lançou, datas do split)
- [X] Funções de métricas para o treino do Alex: macro-F1 (principal), F1 por classe e matriz de confusão como artefacto
- [X] Convenções de nomes de experiências e runs
- [X] Script de promoção com os aliases `staging` e `production` (incluindo voltar atrás)

**Domingo 8**

- [X] Hardening do helper de MLflow para o LightGBM: logging com fallback para o logger nativo, trusted types explícitos e diagnóstico melhorado
- [X] Melhorar o script de promoção de modelos: validação de aliases, distinção entre alias inexistente e outros erros do MLflow, mensagens mais claras
- [X] Adicionar suporte para listar versões e aliases do registry para evidência e validação do bloco
- [X] Garantir que o treino do Alex e o CI falam com o MLflow na VM1
- [X] Registar e promover o primeiro baseline real (`staging` → `production`) quando o modelo do Alex estiver disponível · `flight-delay-classifier@staging` e `@production` apontam para v1 (macro-F1 0,380); promovido pelo Rodrigo em 10 Nov
- [X] Ajudar o Rodrigo a ligar o script de promoção aos workflows de treino e de build · promote_model.py integrado no train.yml (staging automático); 10 Nov

**Segunda 9**

- [X] Confirmar que há evidência visível no bloco de MLflow: testes focados em logging e promoção, documentação de convenções e script de inspeção do registry
- [ ] Preparar a parte da demo sobre MLflow com a evidência real do baseline concluído

### C · Tiago – API de inferência e Docker

**Sexta 6**

- [X] Esqueleto da API em FastAPI com `POST /classify` a usar um modelo falso (devolve sempre `on_time`)
- [X] Endpoint `GET /health`
- [X] Schema de input com `instances` e os nomes originais das colunas BTS

**Sábado 7**

- [X] Validação de input: pedido mal formado (não é JSON, sem `instances`, lista vazia, tipo errado num campo obrigatório) é rejeitado todo, com erro a indicar o voo e o campo
- [X] Ignorar campos a mais; campos opcionais em falta e valores nunca vistos não dão erro
- [X] Fechar com o Alex a lista de campos obrigatórios e opcionais, a partir das features do modelo
- [X] Testes unitários da API, usando a amostra do CI
- [X] Dockerfile de serving
- [X] Dockerfile de treino (o workflow de treino do Rodrigo precisa dele no domingo) · `docker/training.Dockerfile`, PR #11

**Domingo 8**

- [X] Trocar o modelo falso pelo modelo real, carregado de dentro da imagem · `load_model()` em `serving/model.py`, PR #14
- [X] `docker-compose` de desenvolvimento (MLflow + API) · `docker-compose.dev.yml`, PR #14
- [X] Testar batches pequenos e grandes e confirmar que a ordem é preservada · testes em `tests/serving/`, PR #14

**Segunda 9**

- [X] Testar o endpoint na VM2 a partir de fora, com o formato exato da avaliação · `POST /classify` responde `{"classifications":["on_time"]}`; 10 Nov
- [ ] Preparar a parte da demo sobre a API

### D · Rodrigo – Infraestrutura, DVC e CI/CD

**Sexta 6**

- [X] Criar as VMs
- [X] Nas duas VMs: copiar a chave SSH, mudar a password por omissão e atualizar o sistema
- [X] Instalar o Docker (e Docker Compose) nas duas, começando pela VM1 (desbloqueia o Duarte)
- [X] Testar a rede: saída para `github.com` e `ghcr.io` nas duas, e ligação da VM2 à VM1 (se falhar, contactar o Helpdesk do DEI)
- [X] Ver o mecanismo de registo do endpoint
- [X] Esqueleto do repositório, por esta ordem:
  - [X] Estrutura de pastas (`src/`, `tests/`, `docker/`, `configs/`, `notebooks/`, `.github/workflows/`)
  - [X] `pyproject.toml` com Python 3.12 e `uv`, e o `uv.lock` gerado
  - [X] `.gitignore` com os dados, os modelos (`*.pkl`) e as pastas do MLflow (`mlruns/`)
  - [X] `.pre-commit-config.yaml` com as verificações decididas
  - [X] README inicial com os passos para instalar o ambiente
  - [X] Workflow de testes (lint + pre-commit + pytest) em cada PR e em cada push às branches dos developers, nos runners do GitHub e rápido
  - [X] Primeiro commit na `main` e avisar o grupo para criarem as branches a partir dele
  - [X] **Só no fim**, proteger a `main`: merge só por PR, **3 aprovações** (todos menos o autor) e CI verde

**Sábado 7**

- [X] Acrescentar as chaves SSH dos outros 3 e, quando todos entrarem, desligar o login por password
- [X] Partilhar com o grupo os recursos e os IPs das VMs
- [X] VM1: ver com `lsblk` como estão os 100 GiB e criar a pasta dos dados (`/data`)
- [X] VM1: realocar disco — estender LVM de 28 GiB para 98 GiB (`growpart` + `pvresize` + `lvextend` + `resize2fs`)
- [X] DVC: `dvc init`, remote na VM1, cache com links em vez de cópias, e versionar os dados e a amostra de desenvolvimento que o Alex passar · remote ssh://admin@10.17.0.236/home/admin/dvc-store; data/raw.dvc + data/processed/flights.parquet.dvc commitados; 10 Nov
- [X] Runners self-hosted nas duas VMs, com as etiquetas `vm1` e `vm2` e instalados como serviço
- [X] Guardar credenciais e URLs como GitHub Secrets
- [X] Configurar o GitHub Container Registry e o acesso da VM2 para descarregar as imagens
- [X] VM2: confirmar que a porta da API está acessível dentro da rede do DEI (porta 8000, ufw allow)

**Domingo 8**

- [X] Workflow de treino no runner da VM1, com `dvc pull` antes de treinar: automático em merges na `main` que mexem no código de treino ou nos `.dvc`, e manual (`workflow_dispatch`) · `.github/workflows/train.yml`; 10 Nov
- [X] Workflow de build e push da imagem de serving no runner da VM1, que vai buscar ao MLflow o modelo promovido e o mete dentro da imagem · `.github/workflows/build.yml`; 10 Nov
- [X] Workflow de deploy na VM2 (descarrega e corre a imagem; limpa as imagens antigas com `docker image prune`) · `.github/workflows/deploy.yml`; 10 Nov

**Segunda 9**

- [X] Testar o pipeline de ponta a ponta (merge na `main` → treino → build → deploy → endpoint a responder) · train.yml → v4 staging → production → build.yml → deploy.yml → `curl http://10.17.0.240:8000/health` = `{"status":"ok","model":"Pipeline"}`; 10 Nov
- [ ] Registar o endpoint
- [ ] Verificar que o repositório é reproduzível (clone + README = tudo a funcionar)
- [ ] Quality gate para `staging` (macro-F1 acima do mínimo e melhor que a referência) e aprovação manual para `production` · fica para depois do checkpoint
- [ ] Adicionar accuracy como métrica adicional (a par do macro-F1, F1 por classe e matriz de confusão) · fica para depois do checkpoint

---

## Dependências entre tarefas

**Pode começar já, sem esperar por ninguém:** Alex (descarregar os dados), Duarte (MLflow local), Tiago (API com modelo falso), Rodrigo (VMs e esqueleto do repositório).

**Caminho crítico** (cada passo espera pelo anterior; um atraso aqui atrasa o checkpoint):
dados → features → pipeline treinado → registado e promovido no MLflow → build da imagem com o modelo → deploy na VM2 → endpoint registado

| Quem espera     | Por quê                                                                                   | De quem       |
| --------------- | ------------------------------------------------------------------------------------------ | ------------- |
| Todos           | Esqueleto do repositório (`pyproject.toml`, pastas) para criar as branches e o ambiente | Rodrigo       |
| Duarte          | Docker na VM1 para passar o MLflow para lá                                                | Rodrigo       |
| Alex            | MLflow a correr, helper de logging e funções de métricas                                | Duarte        |
| Rodrigo         | Dados e amostra de desenvolvimento para versionar no DVC                                   | Alex          |
| Tiago           | Lista de features para fechar os campos obrigatórios da API                               | Alex          |
| Tiago           | Pipeline treinado para trocar o modelo falso pelo real                                     | Alex          |
| Tiago e Rodrigo | Nome do modelo no registry e variáveis de ambiente                                        | Duarte        |
| Tiago e Rodrigo | Amostra do CI (`tests/data/`) para os testes                                             | Alex          |
| Rodrigo         | Dockerfiles de serving e de treino para os workflows                                       | Tiago         |
| Rodrigo         | MLflow na VM1, modelo promovido e script de promoção para o build                        | Duarte e Alex |
| Rodrigo         | Mecanismo de registo dos docentes para registar o endpoint                                 | Docentes      |
| Quality gate    | Métricas do primeiro baseline para definir o valor mínimo                                | Alex          |

---

## Calendário e marcos de integração

| Dia              | Marco                                                                                                           |
| ---------------- | --------------------------------------------------------------------------------------------------------------- |
| **Sex 6**  | VMs seguras e com Docker; esqueleto do repositório na `main`; download dos dados a correr                    |
| **Sáb 7** | MLflow na VM1; runners a funcionar; dados e amostras versionados no DVC; cada bloco funciona isoladamente       |
| **Dom 8**  | **Integração:** primeiro modelo treinado e promovido no MLflow; imagem com o modelo construída pelo CI |
| **Seg 9**  | Deploy na VM2 e endpoint registado até ao fim da tarde; à noite, slides e ensaio                              |
| **Ter 10** | Checkpoint                                                                                                      |

---

## Plano B

- **Dados demasiado pesados para os 8 GiB da VM1:** treinar numa amostra grande e justificar a escolha.
- **Mecanismo de registo indisponível:** documentar e demonstrar o endpoint com um pedido externo.
- **Integração atrasada no domingo:** cortar features e experiências, nunca o pipeline.
- **Sem tempo para o quality gate e a aprovação manual:** ficam para depois do checkpoint.

---

## Questões a decidir em equipa

✅ decidido · 🔴 decidir hoje · 🟡 decidir até sábado · 🟢 pode esperar

Cada decisão deve ficar no log com o motivo. Na defesa individual, qualquer um pode ser questionado sobre qualquer uma.

### Organização e repositório

1. ✅ **Fluxo de branches:** `main` + uma branch por developer.
2. ✅ **Regras de PR:** aprovação de todos (3 aprovações, já que o autor não aprova o próprio PR) e o CI tem de passar antes do merge.
3. ✅ **Convenção de commits:** Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`).
4. ✅ **Estrutura de pastas:** aprovada (`src/`, `tests/`, `docker/`, `configs/`, `notebooks/`, `.github/workflows/`).
5. ✅ **Ambiente Python:** Python 3.12 com `uv` (`pyproject.toml` + `uv.lock`).
   5b. ✅ **Pre-commit:** sim, com um conjunto simples que não atrapalhe: bloquear ficheiros grandes, detetar chaves privadas, marcadores de conflito de merge, validar YAML e TOML, e Ruff (lint e formatação).
6. 🔴 **Comunicação:** onde falamos, com que frequência fazemos ponto de situação (ex. 15 min por dia)?

### Dados

7. ✅ **Dados e DVC:** os dados ficam na VM1, que também é o remote do DVC. DVC já, com o básico (versionar os dados e a amostra de desenvolvimento).
8. ✅ **Amostras:** duas, estratificadas por classe e mês e geradas por script com seed fixa. CI: 50 voos por mês (1.200), no repo. Desenvolvimento: 1% dos voos, em Parquet, fora do Git (revê-se se ficar lenta ou com poucos voos de alguma classe).
9. 🟡 **Colunas proibidas (leakage):** validar em grupo a lista. Casos óbvios são tudo o que só se sabe depois da partida (atrasos reais, horas reais, tempos de taxi, causas de atraso). Casos duvidosos a discutir: matrícula do avião (`TAIL_NUM`)? Número do voo?
10. ✅ **Split temporal:** treino 2022, validação jan-jun 2023, teste jul-dez 2023 (usado só uma vez). Modelo final retreinado com 2022 + 2023 antes do deploy.
11. 🟡 **Categorias nunca vistas e valores em falta:** categoria "desconhecido", agrupar categorias raras, frequency encoding, imputação?

### Modelo

12. ✅ **Métricas:** macro-F1 como principal; registar também o F1 de cada classe e a matriz de confusão.
13. ✅ **Modelo baseline:** LightGBM, mais um modelo de referência que prevê sempre a classe mais comum.
14. ✅ **Desequilíbrio das classes:** pesos por classe.

### MLflow

15. ✅ **Armazenamento do MLflow:** PostgreSQL para a base de dados e disco da VM1 para os artefactos, com `docker-compose`.
16. ✅ **Stages ou aliases:** aliases chamados `staging` e `production` (cumpre o enunciado com a forma atual do MLflow).
17. ✅ **Critério de promoção:** `staging` automático se passar o quality gate (macro-F1 acima do mínimo e melhor que a referência); `production` se for pelo menos tão bom como o atual, passar os testes à API e tiver aprovação manual de uma pessoa. Falta fechar: o valor mínimo, depois do primeiro baseline.
18. ✅ **Rastreabilidade:** commit do Git, versão dos dados do DVC, quem lançou (CI ou local) e datas do split.

### API e deployment

19. ✅ **Como o modelo chega à API:** o CI vai buscar ao MLflow o modelo promovido e mete-o dentro da imagem no build (a API não depende da VM1 para arrancar).
20. ✅ **Formato do artefacto:** um único pipeline (pré-processamento + modelo); categorias nunca vistas tratadas dentro dele.
    20b. ✅ **Framework da API:** FastAPI.
21. ✅ **Input inválido:** pedido mal formado é rejeitado todo, com erro a indicar o voo e o campo.
22. ✅ **Campos extra e em falta:** campos a mais são ignorados; opcionais em falta e valores nunca vistos não dão erro. Falta fechar: a lista de campos obrigatórios, depois das features do Alex.
23. ✅ **Onde ficam as imagens:** GitHub Container Registry.
24. ✅ **Quando corre o treino no CI:** automático em merges na `main` que mexem no código de treino ou nos dados (`.dvc`), e manual.
25. ✅ **Deploy em produção:** com aprovação manual de uma pessoa.
    25b. ✅ **Repositório:** privado e partilhado com os docentes, por causa do runner self-hosted.

### Apresentação

26. 🟢 **Quem apresenta o quê** e por que ordem?
27. 🟢 **Demo:** ao vivo, com gravação ou capturas de ecrã como backup?

---

## Log de decisões

| Data  | Questão                         | Decisão                                                                                                                                                                                                                                                           | Motivo                                                                                                                                                                                                                                 | Quem propôs |
| ----- | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| 6 Nov | Divisão do trabalho             | A: Alex · B: Duarte · C: Tiago · D: Rodrigo                                                                                                                                                                                                                     | Um bloco independente por pessoa permite trabalhar em paralelo nos 4 dias até ao checkpoint; cada bloco corresponde a uma parte do enunciado.                                                                                         | Grupo        |
| 6 Nov | Branches                         | `main` + uma branch por developer                                                                                                                                                                                                                                | Cada um trabalha isolado sem partir a `main`, que fica sempre estável porque é dela que sai o deploy.                                                                                                                              | Grupo        |
| 6 Nov | Regras de PR                     | Aprovação de todos (3) e CI verde antes do merge                                                                                                                                                                                                                 | Todos revêem todo o código, o que prepara a defesa individual (cada um tem de perceber o projeto inteiro); o CI impede que código partido chegue à `main` e à produção.                                                       | Grupo        |
| 6 Nov | Estrutura de pastas              | `src/`, `tests/`, `docker/`, `configs/`, `notebooks/`, `.github/workflows/`                                                                                                                                                                            | Separa código, testes, containers, configuração e exploração; fácil de navegar e de explicar.                                                                                                                                    | Grupo        |
| 6 Nov | Ambiente Python                  | Python 3.12 + `uv`                                                                                                                                                                                                                                               | Versão estável suportada por todas as dependências; o `uv.lock` fixa todas as versões (reprodutibilidade) e instala depressa no CI e no Docker.                                                                                  | Grupo        |
| 6 Nov | Pre-commit                       | Ficheiros grandes, chaves privadas, conflitos de merge, YAML/TOML, Ruff                                                                                                                                                                                            | Apanha antes do commit os erros mais prováveis no projeto (dados no Git, segredos, workflows partidos, estilo inconsistente); conjunto pequeno para não atrasar ninguém.                                                            | Grupo        |
| 6 Nov | Convenção de commits           | Conventional Commits                                                                                                                                                                                                                                               | Histórico legível e consistente; o enunciado avalia commits que reflitam o processo de desenvolvimento.                                                                                                                              | Grupo        |
| 6 Nov | DVC                              | Já, com o básico (dados e amostra de desenvolvimento)                                                                                                                                                                                                            | Liga cada modelo à versão exata dos dados; começar cedo custa menos do que migrar depois; conta para o bónus.                                                                                                                      | Grupo        |
| 6 Nov | Onde ficam os dados              | VM1 (também remote do DVC)                                                                                                                                                                                                                                        | Separa dados e experiências (VM1) da produção (VM2), como no enunciado; o treino fica junto aos dados e ao MLflow e não compete com a API.                                                                                         | Grupo        |
| 6 Nov | Métricas                        | Macro-F1 principal + F1 por classe + matriz de confusão                                                                                                                                                                                                           | Classes desequilibradas: o macro-F1 dá o mesmo peso às 3 e penaliza falsos alarmes; o F1 por classe e a matriz mostram onde o modelo falha.                                                                                          | Grupo        |
| 6 Nov | Amostras                         | CI: 50 voos/mês no repo · Dev: 1% em Parquet fora do Git · estratificadas, script com seed                                                                                                                                                                      | Os runners do GitHub não chegam às VMs e têm pouca memória; o pre-commit limita o tamanho no repo; a estratificação evita enviesamento; o script com seed torna-as reprodutíveis.                                               | Grupo        |
| 6 Nov | Split temporal                   | Treino 2022 · Validação jan-jun 2023 · Teste jul-dez 2023 · Final retreinado com tudo                                                                                                                                                                         | A avaliação usa anos seguintes, por isso valida-se no "futuro"; um split aleatório daria resultados otimistas; 2022 cobre um ano inteiro de sazonalidade; o retreino final usa os dados mais recentes.                              | Grupo        |
| 6 Nov | Framework da API                 | FastAPI                                                                                                                                                                                                                                                            | Valida o input automaticamente e devolve erros claros, que é um requisito do enunciado.                                                                                                                                               | Grupo        |
| 6 Nov | Modelo baseline                  | LightGBM + referência (classe mais comum)                                                                                                                                                                                                                         | Eficiente em recursos (pedido no enunciado), forte em dados tabulares e categorias; a referência mostra quanto o modelo ganha de facto.                                                                                               | Grupo        |
| 6 Nov | Desequilíbrio                   | Pesos por classe                                                                                                                                                                                                                                                   | As classes raras deixam de ser ignoradas sem duplicar nem apagar dados; coerente com o macro-F1.                                                                                                                                       | Grupo        |
| 6 Nov | Artefacto                        | Pipeline único (pré-processamento + modelo)                                                                                                                                                                                                                      | Treino e API aplicam exatamente as mesmas transformações; categorias novas tratadas num só sítio.                                                                                                                                  | Grupo        |
| 6 Nov | Modelo na API                    | CI mete o modelo promovido dentro da imagem                                                                                                                                                                                                                        | A API não depende da VM1 para arrancar durante as rondas de avaliação; cada imagem corresponde a uma versão rastreável do modelo.                                                                                                 | Grupo        |
| 6 Nov | Input inválido                  | Pedido mal formado rejeitado todo; campos a mais ignorados; opcionais em falta e valores novos não falham                                                                                                                                                         | A resposta só tem uma lista de categorias, sem sítio para erros por voo; o avaliador manda colunas que podemos não usar; não falhar com valores novos é requisito do enunciado.                                                   | Grupo        |
| 6 Nov | Promoção no MLflow             | Aliases `staging` e `production`                                                                                                                                                                                                                               | Cumpre a promoção entre fases pedida no enunciado com a forma atual do MLflow (os stages estão descontinuados); voltar atrás é só mudar o alias.                                                                                 | Rodrigo      |
| 6 Nov | Critério de promoção          | Quality gate automático para `staging`; `production` com testes à API e aprovação manual                                                                                                                                                                   | Modelos maus não passam de fase; a aprovação humana protege o endpoint durante as rondas de avaliação.                                                                                                                            | Rodrigo      |
| 6 Nov | Armazenamento do MLflow          | PostgreSQL + disco da VM1, com `docker-compose`                                                                                                                                                                                                                  | O SQLite pode bloquear com escritas em simultâneo (4 pessoas + CI); o `docker-compose` torna a montagem reproduzível.                                                                                                              | Rodrigo      |
| 6 Nov | Tags das runs                    | Commit, versão DVC, quem lançou, datas do split                                                                                                                                                                                                                  | Rastreabilidade completa de cada modelo até ao código e aos dados que o geraram.                                                                                                                                                     | Rodrigo      |
| 6 Nov | Registry das imagens             | GitHub Container Registry                                                                                                                                                                                                                                          | Gratuito, integrado com o GitHub Actions e com autenticação automática.                                                                                                                                                             | Rodrigo      |
| 6 Nov | Treino no CI                     | Merges na `main` que mexem no treino ou nos `.dvc`, e manual                                                                                                                                                                                                   | O treino é pesado; só corre quando muda algo que afeta o modelo, e o botão manual cobre os casos especiais.                                                                                                                         | Rodrigo      |
| 6 Nov | Recursos das VMs                 | VM1 `rborges-mei`: 4 vCPUs, 8 GiB, 100 GiB · VM2 `rborges-mei-2`: 4 vCPUs, 4 GiB, 30 GiB                                                                                                                                                                      | A VM1 fica com mais memória e disco porque faz o treino e guarda os dados, o PostgreSQL e os modelos; a VM2 só corre a API e a monitorização, e os builds correm na VM1. Ajusta-se se a monitorização mostrar falta de recursos. | Rodrigo      |
| 6 Nov | Mecanismo de registo do endpoint | Não está definido no enunciado — será disponibilizado pelos docentes. VMs não são acessíveis de fora da rede do DEI, por isso o servidor de avaliação está dentro dessa rede. Sem requisito de porta específica nem formato de health check explícito. | O enunciado diz apenas "a registration mechanism will be provided". Verificado em 6 Nov.                                                                                                                                               | Rodrigo      |
| 6 Nov | Repositório                     | Privado, partilhado com os docentes                                                                                                                                                                                                                                | Com o repo público, PRs de terceiros podiam correr código nas nossas VMs através do runner self-hosted.                                                                                                                             | Rodrigo      |
| 7 Nov | Nomes das colunas                | Os CSV mensais (`FlightDate`, `Reporting_Airline`…) são renomeados ao carregar para os nomes da página de seleção de campos da BTS (`FL_DATE`, `OP_UNIQUE_CARRIER`…)                                                                                         | É o formato que a avaliação envia (exemplo `FL_DATE` do enunciado) e o que a API do Tiago já usa; treino e API ficam com os mesmos nomes, sem traduções em cada pedido.                                                    | Alex         |
| 7 Nov | Tipo errado em campo opcional    | Dá 422 com o voo e o campo, como nos campos obrigatórios (ex.: `"DISTANCE": "abc"`)                                                                                                                                                                       | Se um campo vem corrompido, o resto do registo também deixa de ser fiável; campos opcionais em falta e valores nunca vistos continuam a não dar erro.                                                                        | Rodrigo      |
| 8 Nov | Proxy de Artefactos MLflow       | Utilização de `--serve-artifacts` com `--artifacts-destination /mlflow/artifacts`                                                                                                                                                                                 | Evita que clientes remotos (runners CI / developers) tentem escrever artefactos no filesystem local; o servidor MLflow atua como proxy HTTP.                                                                                        | Duarte       |
| 8 Nov | Imagem Docker MLflow             | Criação de `docker/mlflow/Dockerfile` com `psycopg2-binary` pré-instalado em vez de `pip install` no arranque                                                                                                                                                      | Garante builds reproduzíveis e elimina a dependência de acesso à rede pública a cada reinício do contentor.                                                                                                                          | Duarte       |
| 8 Nov | Convenções e Nomes MLflow        | Fixar variáveis nativas `MLFLOW_BACKEND_STORE_URI` e nome padrão de modelo `flight-delay-classifier`                                                                                                                                                                | Segue o padrão canónico do MLflow e remove segredos em texto claro dos argumentos de linha de comando.                                                                                                                               | Duarte       |

---

## Pós-checkpoint (entrega final: 11 dezembro)

- [x] **Accuracy** como métrica adicional (macro-F1, F1/class, confusion matrix, accuracy) · **Duarte** • PR #28
- [x] **Quality gate** — `test_macro_f1 > 0.35`, `test_f1_severe_delay > 0.15`, `cv_fold_1..5_macro_f1 > 0.32`, `test_macro_f1 > production_test_macro_f1 - 0.01`; falha se sem CV; integração pending modelo final Alex • **Duarte** • PR #30
- [x] **Postgres schema `monitoring`** — `predictions`, `labels` (true_label, raw_payload, model_version), `prediction_vs_label` view com `true_label` + `make_interval`; IP .236 • **Duarte** • PR #30
- [x] **Subgroup metrics** — top-10 carriers + top-20 origins + other; log MLflow `subgroup.carrier.*.macro_f1`, `subgroup.origin.*.macro_f1` • **Duarte** • PR #30
- [x] **Rolling F1** — 24h/6h windows live mode, macro-F1 + subgroup + prediction counts; skip empty (no false alerts); `make_interval` • **Duarte** • PR #30
- [x] **Docs MLflow conventions** — folds cv_fold_1..5, gate usa test_*, promoção test_*, CV time_folds, dvc_version=md5 .dvc, experiment param, deploy 8080 • **Duarte** • PR #29
- [x] **CI fix** — removed `uv pip install -e .` (pythonpath=src suffices) • **Duarte** • PR #30
- [ ] **Monitorização Prometheus + Grafana VM2** — infra metrics + model metrics + subgroup gauges • **Rodrigo**
- [ ] **Drift detection** — PSI + Chi² + rolling F1 24h/6h; alertas Grafana performance/drift/latency/errors/subgroup • **Rodrigo**
- [ ] **Alerting** — queda macro-F1, drift, latency, errors, subgroup degradation
- [ ] **Relatório técnico** — dataset, modelo, MLOps, monitoring, reflexão • **Todos**
- [ ] **Auto/peer-assessment** • **Todos**
- [ ] **Treino contínuo (bónus)** — workflow `continuous_train.yml` acionado por drift/degradação • **Rodrigo**
- [ ] **Features históricas** — avg_delay_carrier/origin/route_last_30d, pct_severe, janela 30d expansiva • **Alex**
- [ ] **Avaliações externas** — rondas 2024+; monitorizar e adaptar • **Equipa**

---

## Pontos a lembrar ao grupo

- As VMs expiram a 31 de janeiro de 2027. Confirmar se isso cobre as defesas; se não, pedir prolongamento a tempo.
- Commits pequenos, frequentes e com mensagens claras. Isto conta para a nota.
- Ninguém deve usar "o LLM sugeriu" como justificação. Cada decisão tem de ter razão própria.
- Cada um explica a sua parte aos colegas assim que a termina, não só no ensaio.
- No domingo à noite a fatia vertical tem de estar a correr. Se não estiver, corta-se âmbito, não pipeline.
