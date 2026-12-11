# Dados, features e modelo

Decisões do bloco A (dados, features e treino), com a justificação de cada uma. Serve de base ao capítulo do relatório sobre o dataset, o pré-processamento e a estratégia de treino.

## Fluxo e reprodução

```
data/raw/*.csv (24 meses, BTS)
  └─ scripts/prepare_data.py   → data/processed/flights.parquet   (filtro, nomes, alvo)
       ├─ scripts/make_samples.py → tests/data/ci_sample.csv · data/processed/dev_sample.parquet
       ├─ scripts/eda.py          → resumo dos dados
       └─ python -m pipeline.train → run no MLflow (pipeline + métricas + matriz de confusão)
            └─ --final → CV + teste jul–dez 2023 uma vez + retreino em 2022+2023 (o modelo registado)
```

Os comandos estão no README. Tudo o que tem aleatoriedade usa seed 42, por isso as amostras e os modelos saem iguais em cada execução.

## Origem e nomes das colunas

O enunciado obriga a usar só 2022 e 2023. Os ficheiros mensais (`PREZIP`) usam nomes diferentes da página de seleção de campos da BTS, que é o formato que a avaliação envia (ex.: `FL_DATE`). O `src/pipeline/data.py` renomeia ao carregar:

| PREZIP | Nome BTS / API |
|---|---|
| `FlightDate` | `FL_DATE` |
| `Reporting_Airline` | `OP_UNIQUE_CARRIER` |
| `Tail_Number` | `TAIL_NUM` |
| `Flight_Number_Reporting_Airline` | `OP_CARRIER_FL_NUM` |
| `Origin` / `Dest` | `ORIGIN` / `DEST` |
| `OriginState` / `DestState` | `ORIGIN_STATE_ABR` / `DEST_STATE_ABR` |
| `CRSDepTime` / `CRSArrTime` | `CRS_DEP_TIME` / `CRS_ARR_TIME` |
| `CRSElapsedTime` | `CRS_ELAPSED_TIME` |
| `Distance` | `DISTANCE` |
| `ArrDelay` | `ARR_DELAY` (só para a variável-alvo) |

**Porquê:** treino e API ficam com os mesmos nomes, por isso a API não tem de traduzir nada em cada pedido. Só se carregam estas 15 das cerca de 110 colunas: as outras são leakage ou redundantes, e assim poupa-se memória.

## Filtro e variável-alvo

- Ficam só voos com `Cancelled == 0`, `Diverted == 0` e `ArrDelay` válido, como pede o enunciado (secção 2).
- O alvo vem de `ArrDelay`, em que um valor negativo quer dizer que o voo chegou adiantado: `on_time` < 15, `moderate_delay` 15–59, `severe_delay` ≥ 60. Os limites são intervalos fechados à esquerda (`pd.cut(..., right=False)`), por isso um atraso de exatamente 15 min conta como `moderate_delay`, e há um teste para isso.
- Tipos leves (`category`, `float32`) por causa dos 8 GiB da VM1. As colunas inteiras (horas previstas, número do voo) ficam em `float32` e não em `int16`, porque um único valor em falta em dados futuros faria a conversão falhar.

## Colunas proibidas (leakage)

**Regra:** só entra no modelo informação que se conhece antes da partida prevista (enunciado, secção 2). Estas colunas só se sabem depois e nunca entram:

- **Partida real:** `DepTime`, `DepDelay`, `DepDelayMinutes`, `DepDel15`, `DepartureDelayGroups`, `FirstDepTime`
- **Rolagem e voo:** `TaxiOut`, `WheelsOff`, `WheelsOn`, `TaxiIn`, `AirTime`, `ActualElapsedTime`
- **Chegada real (o próprio alvo):** `ArrTime`, `ArrDelay`, `ArrDelayMinutes`, `ArrDel15`, `ArrivalDelayGroups`
- **Causas de atraso:** `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`
- **Cancelamento e desvio:** `Cancelled`, `CancellationCode`, `Diverted`, `DivAirportLandings`, `DivReachedDest`, `DivActualElapsedTime`, `DivArrDelay`, `DivDistance`, todas as `Div1…Div5*`, `TotalAddGTime`, `LongestAddGTime`

Sem leakage mas inúteis: `Flights` (sempre 1), `Year`/`Quarter`/`Month`/`DayofMonth`/`DayOfWeek` (derivam de `FL_DATE`), e os IDs e nomes de cidade ou estado, que repetem `ORIGIN`/`DEST`.

**Casos duvidosos** (proposta; falta fechar em grupo, pergunta 9 do plano):

- `TAIL_NUM`: conhecida antes da partida, mas o avião pode ser trocado e a cardinalidade é muito alta (6349). Proposta: fora do baseline.
- `OP_CARRIER_FL_NUM`: conhecido antes da partida, mas é um identificador com pouca informação por si só. Proposta: fora do baseline.
- `DEP_TIME_BLK` / `ARR_TIME_BLK`: vêm das horas *previstas*, por isso não são leakage, mas repetem `DEP_HOUR`/`ARR_HOUR`.

## Features do baseline (`src/pipeline/features.py`)

A API recebe 8 colunas originais (`INPUT_COLUMNS`), e a função `add_features` transforma-as nas features do modelo: as 10 da tabela. Entre 7 e 11 Dez os modelos usaram 9, sem o `DAY_OF_MONTH`; voltou a 11 Dez (ver abaixo). O `add_features` calculou-o sempre, porque os modelos guardados têm uma referência a esta função. Está dentro do pipeline, por isso treino e API aplicam exatamente a mesma transformação.

| Feature | Origem | Porquê | Importância (gain) |
|---|---|---|---|
| `ORIGIN` | coluna original | Congestionamento e clima típico de cada aeroporto; os hubs atrasam mais | 19,2 % |
| `OP_UNIQUE_CARRIER` | coluna original | Cada companhia tem a sua frota, os seus hubs e a sua pontualidade | 18,5 % |
| `DEP_HOUR` | `CRS_DEP_TIME` // 100 | Os atrasos acumulam-se ao longo do dia (efeito cascata), e os voos da manhã saem mais a horas | 15,8 % |
| `MONTH` | `FL_DATE` | Sazonalidade: picos de verão, tempestades de inverno, férias | 14,5 % |
| `DAY_OF_MONTH` | `FL_DATE` | Junto com o mês, apanha datas específicas (feriados, fim de ano) | 11,7 % |
| `DEST` | coluna original | Congestionamento no destino | 11,5 % |
| `ARR_HOUR` | `CRS_ARR_TIME` // 100 | Chegadas em horas de ponta | 4,5 % |
| `DAY_OF_WEEK` | `FL_DATE` | Padrão semanal de tráfego | 4,0 % |
| `DISTANCE` | coluna original | Voos longos têm mais margem para recuperar atraso no ar | 0,3 % |
| `CRS_ELAPSED_TIME` | coluna original | Folga incluída no horário | 0,1 % |

A importância vem do baseline treinado com os dados todos (soma do ganho das divisões de cada feature, em percentagem do total).

Há ainda uma feature opcional, `HOLIDAY_DAYS` (`--holidays`): os dias, com sinal, até ao feriado federal dos EUA mais próximo. Está desligada por omissão (ver "Feriados dos EUA" abaixo). Fica atrás de uma opção do `add_features` pela mesma razão do `DAY_OF_MONTH`: os modelos guardados sem ela têm de continuar a receber as mesmas colunas.

**O que se tira daqui:**

- **Origem e companhia são as features mais importantes** (38 % juntas). É também uma razão concreta para a monitorização por companhia e por aeroporto de origem que o enunciado pede (secção 3C): se o comportamento de uma companhia ou aeroporto mudar, o modelo é dos primeiros a sofrer.
- **`DAY_OF_MONTH` pesa 11,7 %, o que é suspeito.** Junto com o mês identifica o dia exato, e com um único ano de treino o modelo pode estar a decorar acontecimentos de 2022 que não se repetem (tempestades, a crise operacional de dezembro de 2022). É a primeira coisa a testar: uma run sem esta feature, comparada na validação.
  **Resultado (7 Dez): saiu.** Com a CV temporal nos dados completos, o `cv_macro_f1_mean` passa de 0,3810 para 0,3785 sem ela (−0,0025; no `dev_sample`, −0,0013). A regra do grupo era tirá-la se piorasse menos de 0,005: o ganho não compensa o risco de decorar datas de 2022 que não se repetem em 2024. Runs `dc04e4ab` e `e4141f57` no MLflow, `experiment=feature_ablation`. Sai no `train.py` (`ALWAYS_DROP`, em todas as runs; o `--drop` só acrescenta), não do `add_features`: se a função deixasse de o calcular, o modelo em produção (que espera 10 features) deixava de conseguir prever depois do próximo deploy.
  **11 Dez: o `DAY_OF_MONTH` volta.** Em live, o v5 (sem ele) previa `severe_delay` em 41 % dos voos de 29 fev 2024 (a realidade: 6 %) e teve macro-F1 0,233 nesse dia, contra 0,314 do v4 (com ele). Treinámos variantes e avaliámo-las nos mesmos 38 000 voos live com label (27–29 fev 2024); o teste jul-dez 2023 dá-se só como referência:

  | Variante | Teste jul-dez 2023 | Live 27–29 fev | Live 29 fev | % severe previsto a 29 fev |
  |---|---|---|---|---|
  | v5: 2022+2023, sem `DAY_OF_MONTH` | 0,3794 | 0,347 | 0,233 | 41 % |
  | v4: só 2022, com `DAY_OF_MONTH`, modelo pequeno | 0,3802 | 0,364 | 0,314 | 24 % |
  | v4 sem `DAY_OF_MONTH` | 0,3724 | 0,353 | 0,230 | 42 % |
  | Tamanho do v4, 2022+2023, sem `DAY_OF_MONTH` | 0,3755 | 0,346 | 0,218 | 42 % |
  | Tamanho do v4, até jun 2023, sem `DAY_OF_MONTH` | 0,3755 | 0,350 | 0,233 | 41 % |
  | Tamanho do v4, 2022+2023, com `DAY_OF_MONTH` | 0,3823 | 0,356 | 0,271 | 28 % |
  | Sem dia da semana / sem dia da semana nem mês | 0,3745 / 0,3678 | 0,338 / 0,319 | 0,265 / 0,248 | 37 % / 49 % |
  | Mais regularização (`min_child_samples` 2000) | 0,3753 | 0,344 | 0,215 | 42 % |
  | **v5 com `DAY_OF_MONTH` (a configuração nova)** | **0,3886** | **0,363** | **0,306** | 22 % |
  | Nova + `HOLIDAY_DAYS` | 0,3876 | 0,366 | 0,331 | 20 % |
  | Nova sem pesos nas classes | 0,3224 | 0,294 | 0,297 | 0 % |
  | Nova com pesos à raiz quadrada do `balanced` | 0,3950 | 0,330 | 0,362 | 2 % |

  Os feriados ficam desligados: +0,003 em live e −0,001 no teste, abaixo da margem de 0,005. Sem pesos o modelo nunca prevê `severe_delay`. Os pesos à raiz quadrada mostram o perigo de escolher pelo teste: o melhor teste de todos (0,395), mas −0,033 em live, porque quase deixa de prever `severe_delay`.

  Só o `DAY_OF_MONTH` separa os modelos que falham a 29 fev dos que não falham: nem o tamanho do modelo, nem a regularização, nem os dados de 2023, nem tirar o calendário. Sem o dia do mês, o modelo não consegue prender um dia mau do treino à sua data e espalha-o por todos os voos com o mesmo mês e dia da semana. A ablação de 7 Dez foi feita com a configuração da altura e não foi repetida depois de a grid a mudar; com a configuração final, a CV também mostra o ganho (0,3869 com ele contra 0,3809 sem ele, acima da margem de 0,005). Avaliação feita à mão a 11 Dez, com os voos live exportados do Postgres (só leitura); as 13 variantes estão no MLflow como runs só com métricas, tag `experiment=live_eval` (o v4 real não precisou: a variante "só 2022, com `DAY_OF_MONTH`" reproduz os números dele exatamente).
- **`DISTANCE` e `CRS_ELAPSED_TIME` quase não contam** (0,4 % juntas). Se uma run sem elas der o mesmo resultado, saem, e a API fica com menos campos.

**Campos obrigatórios na API:** `FL_DATE`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`. Os restantes podem faltar e ficam como valores em falta, que o LightGBM trata nativamente.

## Split temporal

Treino 2022 · validação jan–jun 2023 · teste jul–dez 2023 (`temporal_split`).

**Porquê:**

- A avaliação usa anos seguintes, por isso a validação tem de ser feita "no futuro" em relação ao treino. Um split aleatório misturava dias vizinhos entre treino e validação e dava resultados otimistas.
- 2022 cobre um ano inteiro de sazonalidade.
- O teste só se usa uma vez, no fim, e nunca para escolher modelos ou hiperparâmetros.
- Antes do deploy final, o modelo escolhido é retreinado com 2022 + 2023, para usar os dados mais recentes. É o que faz o `--final` (ver "Modelo final" abaixo).

## EDA

Saída de `scripts/eda.py` sobre os dados filtrados (2022–2023):

- **Voos:** 13 275 415. Em memória ocupam 456 MiB (36 bytes por linha), medidos quando as colunas inteiras ainda eram `int16`; com `float32` são uns 76 MiB a mais. Cabem com folga nos 8 GiB da VM1, por isso dá para treinar com os dados todos.
- **Classes:** `on_time` 79,2 %, `moderate_delay` 13,9 %, `severe_delay` 6,9 %. O desequilíbrio justifica os pesos por classe e o macro-F1. Prever sempre `on_time` dá 79 % de accuracy, mas um macro-F1 de 0,29.
- **Estabilidade entre anos:** 2022 (78,9 / 14,1 / 7,0 %) e 2023 (79,4 / 13,7 / 6,9 %) são quase iguais, por isso o split temporal não altera muito a distribuição do alvo.
- **Split:** treino 6 532 012 · validação 3 279 959 · teste 3 463 444.
- **Valores em falta:** nenhum nas colunas que guardamos, depois do filtro. Mesmo assim, a API pode receber campos em falta, e o pipeline tem de os tratar.
- **Cardinalidade:** `OP_UNIQUE_CARRIER` 17 · `ORIGIN` 372 · `DEST` 373 · estados 53 · `TAIL_NUM` 6349. Origem e destino são tratáveis como categóricas no LightGBM; `TAIL_NUM` é demasiado alta para o baseline.

## Amostras (`scripts/make_samples.py`, seed 42)

- **CI:** 1200 voos (50 por mês, com pelo menos 5 de cada classe por mês): 783 / 237 / 180. Fica no repositório, em `tests/data/`, porque os runners do GitHub não chegam às VMs. As classes raras estão sobrerrepresentadas de propósito, para os testes terem sempre exemplos das três. Se um mês não tiver voos suficientes de uma classe, o script falha com uma mensagem clara, em vez de gerar uma amostra incompleta.
- **Desenvolvimento:** 132 758 voos (1 %), estratificados por mês e classe, com as mesmas proporções do total (79,2 / 13,9 / 6,9 %). Serve para experiências rápidas (segundos em vez de minutos). Fica fora do Git, para ser versionada no DVC.

## Modelo (`src/pipeline/model.py`, `src/pipeline/train.py`)

Um único pipeline scikit-learn, que é o artefacto registado no MLflow e carregado pela API: `FunctionTransformer(add_features)` seguido do classificador. Recebe as colunas originais da BTS e devolve a classe.

- **LightGBM** com `class_weight="balanced"`: dá peso às classes raras sem duplicar nem apagar dados, de forma coerente com o macro-F1. É rápido em CPU (treina com 6,5 M voos em 40 s), o que conta, porque o enunciado pede abordagens eficientes, e trata categóricas e valores em falta de forma nativa.
- **Categorias nunca vistas:** as categóricas entram como `category`. Na previsão, o LightGBM converte-as para as categorias do treino, e uma companhia ou aeroporto desconhecido passa a valor em falta, sem dar erro. É um requisito do enunciado (secção 3B), e há um teste em `tests/pipeline/test_baseline.py`.
- **Referência:** `DummyClassifier(strategy="most_frequent")` no mesmo pipeline, para medir quanto o modelo ganha de facto.
- **Serialização:** o MLflow guarda o modelo em skops, que, ao contrário do pickle, não executa código arbitrário ao carregar. Em troca, só carrega tipos autorizados, e com nomes exatos (não aceita curingas). A lista está em `SKOPS_TRUSTED_TYPES`, ao lado do pipeline, porque depende dele.
- **Rastreabilidade:** cada run regista os parâmetros, as métricas, a matriz de confusão, o commit do Git, as datas do split, os dados usados e o tempo de treino.

## Modelo final (`--final`, 11 Dez)

Uma run faz três coisas: a CV temporal; um modelo treinado em 2022 + jan–jun 2023 e avaliado **uma única vez** no teste (jul–dez 2023), com o F1 por classe, a matriz de confusão e o macro-F1 por subgrupo; e um modelo retreinado em 2022 + 2023 completo, que é o registado. Não se regista `macro_f1` de validação, porque jan–jun 2023 está dentro dos dados do modelo registado. Tag `final=true`. Desde o #46, um merge em `src/pipeline/**` ou num `.dvc` corre o Train com `--final`.

| Modelo | Run | CV média ± std | Teste macro | on_time | moderate | severe | accuracy |
|---|---|---|---|---|---|---|---|
| v5: 63 · 0,1 · 500, sem `DAY_OF_MONTH` | `1a5db268` | 0,3809 ± 0,0088 | 0,3794 | 0,716 | 0,231 | 0,191 | 0,558 |
| **v6: 63 · 0,1 · 500, com `DAY_OF_MONTH` (em produção)** | `4192c35d` | **0,3869 ± 0,0070** | **0,3886** | **0,735** | **0,234** | **0,197** | **0,579** |

- **O teste bate com a CV** (0,3886 contra 0,3869, dentro do desvio): a CV temporal estimava bem meses nunca vistos.
- **Matriz de confusão da v6:** o erro mais comum é o falso alarme. 37 % dos voos `on_time` saem como atrasados, e o modelo prevê `severe` em 19 % dos voos (são 6,3 %). Em troca, apanha 40 % dos `severe` (precisão 0,13) e 32 % dos `moderate` (precisão 0,19). É o efeito dos pesos `balanced`, que o macro-F1 recompensa.
- **Subgrupos da v6:** companhias de 0,335 (B6) a 0,387 (DL), aeroportos de 0,335 (LGA) a 0,418 (ATL). O `DAY_OF_MONTH` subiu mais os piores (B6 0,313 → 0,335, DFW 0,318 → 0,341). Todos ficam acima de 0,25, o limiar do `SubgroupDegradation`.
- **Promoção:** a v6 passou o gate e o Promote automático (0,3886 > 0,3794 + 0,005), sem `force`, 35 min do merge do #49 ao deploy.

## Resultados (validação jan–jun 2023)

Runs de 9 Nov, em MLflow local (a repetir na VM1 para ficarem como evidência):

| Run | Dados de treino | macro-F1 | F1 on_time | F1 moderate | F1 severe | Treino |
|---|---|---|---|---|---|---|
| Referência (classe mais comum) | 6,5 M | 0,2917 | 0,875 | 0,000 | 0,000 | 3 s |
| LightGBM 31 folhas · 300 árvores | 65 mil (1 %) | 0,3648 | 0,692 | 0,245 | 0,157 | 4 s |
| **LightGBM 31 folhas · 300 árvores** | 6,5 M | **0,3802** | 0,693 | 0,255 | 0,193 | 40 s |
| LightGBM 63 folhas · 500 árvores | 6,5 M | 0,3825 | 0,698 | 0,260 | 0,190 | 78 s |

- **O baseline ganha +0,09 de macro-F1 à referência.** As classes de atraso passam de F1 0 para 0,19–0,26. O F1 de `on_time` desce (0,875 → 0,69) por causa dos pesos por classe: é a troca que o macro-F1 premeia.
- **Mais dados ajudam:** de 1 % para os dados todos, +0,015.
- **Mais capacidade quase não ajuda:** o modelo maior ganha +0,002 com o dobro do tempo de treino, e o F1 de `severe` desce ligeiramente. O limite está na informação disponível antes da partida (sem meteorologia nem atrasos em cadeia), não no modelo.
- **Candidato à promoção:** 31 folhas · 300 árvores. O desempenho é praticamente igual, com metade do custo.

### Grid de hiperparâmetros com a CV temporal (7 Dez)

`dev_sample`, 5 folds de 30 dias (fev–jun 2023), sem `DAY_OF_MONTH`, tag `experiment=cv_grid`. Ganha o maior `cv_macro_f1_mean`:

| `num_leaves` | `learning_rate` | `n_estimators` | `cv_macro_f1_mean` | `cv_macro_f1_std` | Run |
|---|---|---|---|---|---|
| **63** | **0,1** | **500** | **0,3792** | **0,0112** | `409e7083` |
| 63 | 0,05 | 500 | 0,3757 | 0,0145 | `aeb52e22` |
| 63 | 0,1 | 200 | 0,3696 | 0,0138 | `a039d07b` |
| 31 | 0,1 | 500 | 0,3684 | 0,0121 | `1d92b00d` |
| 63 | 0,05 | 200 | 0,3670 | 0,0146 | `1c922e6d` |
| 31 | 0,05 | 500 | 0,3669 | 0,0130 | `a617061d` |
| 31 | 0,1 | 200 | 0,3647 | 0,0130 | `7d4ddd4f` |
| 31 | 0,05 | 200 | 0,3608 | 0,0149 | `39810dbc` |

- **63 · 0,1 · 500 passa a ser o valor por omissão do `train.py`.** Também é a mais estável entre meses (desvio padrão mais baixo).
- **Corrige a conclusão de 9 Nov** ("mais capacidade quase não ajuda"): com uma única validação a diferença não se via; com 5 folds, cada aumento de folhas, passo ou árvores sobe a média, e o vencedor ganha +0,018 à configuração mais pequena. O vencedor está no limite do grid, por isso falta testar `num_leaves=127`.
- **`num_leaves=127`** (run `33ef39ce`): 0,3800, só +0,0008 ao vencedor. Não entra; o grid já estava no patamar.

### Features históricas: com e sem, nos dados completos (7 Dez)

`flights.parquet`, `63 · 0,1 · 500`, 5 folds, tag `experiment=historical_features`. No `dev_sample` tinham dado +0,0023 (run `00d4e0d6`), mas aí quase todas as tabelas ficavam vazias (menos de 10 voos em 1 % dos dados).

| Run | `cv_macro_f1_mean` | `cv_macro_f1_std` | Folds (fev → jun) | Validação jan–jun |
|---|---|---|---|---|
| **Sem** (`1b80fc7d`) | **0,3809** | **0,0088** | 0,370 · 0,382 · 0,379 · 0,378 · 0,397 | 0,3765 |
| Com `--hist-features` (`e71ccf9f`) | 0,3769 | 0,0296 | 0,329 · 0,385 · 0,371 · 0,377 · 0,422 | 0,3532 |

- **Ficam desligadas:** a média desce 0,004 em vez de subir mais de 0,005, e o modelo fica três vezes mais instável entre meses.
- **Porquê: as tabelas congeladas envelhecem.** No treino cada voo vê os seus 30 dias anteriores, sempre frescos; na previsão vê a tabela do fim do treino. Com a tabela do mês anterior a feature ajuda (fold 5, junho com a tabela de maio: 0,422, o melhor fold de todas as runs). Com a tabela de um mês atípico prejudica (fold 1, fevereiro com a tabela de janeiro e as tempestades de inverno: 0,329). Na validação, uma só tabela de dezembro de 2022 serve seis meses e dá 0,353.
- **Limitação do desenho, medida:** guardar as tabelas dentro do modelo torna a API independente de qualquer base de dados, mas as médias só estão frescas logo a seguir a um treino. Estas features só compensariam com retreino frequente (por exemplo, o treino contínuo disparado por drift).

### Feriados dos EUA: com e sem, nos dados completos (10 Dez)

`HOLIDAY_DAYS` = dias até ao feriado federal mais próximo (−2 dois dias antes, 0 no dia, +1 no dia seguinte), do `USFederalHolidayCalendar` do pandas, com os dias observados (o Natal de 2022 conta a 26). Fica numa só coluna, porque um `IS_HOLIDAY` seria o mesmo que `HOLIDAY_DAYS == 0`. `flights.parquet`, `63 · 0,1 · 500`, 5 folds, tag `experiment=holidays`.

| Run | `cv_macro_f1_mean` | `cv_macro_f1_std` | Folds (fev → jun) | Validação jan–jun |
|---|---|---|---|---|
| **Sem** (`1b80fc7d`) | **0,3809** | **0,0088** | 0,370 · 0,382 · 0,379 · 0,378 · 0,397 | 0,3765 |
| Com `--holidays` (`286ee024`) | 0,3849 | 0,0099 | 0,387 · 0,372 · 0,382 · 0,381 · 0,402 | 0,3829 |

- **Fica desligada** (decisão do grupo no #47): +0,0040 fica abaixo da margem de 0,005, a mesma regra das features históricas e do `num_leaves=127`.
- Melhora 4 dos 5 folds, mas o de março (sem feriados federais) desce 0,0098, e o desvio-padrão sobe. O custo é pequeno: 68 s de treino contra 64 s.
- **Trabalho futuro:** com mais anos de treino (cada feriado só aparece uma vez em 2022), o ganho pode passar a margem. O código fica pronto: basta o `--holidays`.
- Confirmado que um modelo com a feature, guardado pelo MLflow com skops, volta a carregar pelo `serving.model.load_model` (o caminho da API) e prevê o mesmo: a opção vai no `kw_args` do `FunctionTransformer`, que já tinha o `drop`.

## Limitações e próximos passos

- **Informação limitada:** só se usa o horário. A meteorologia e os atrasos do voo anterior do mesmo avião explicam boa parte dos atrasos, mas não se sabem antes da partida, ou não vêm no pedido da avaliação.
- **Poucos anos de treino:** só 2022 e 2023, por isso o modelo pode decorar acontecimentos desses anos. O `DAY_OF_MONTH` saiu por essa razão a 7 Dez, e voltou a 11 Dez quando o live mostrou que sem ele era pior (ver acima).
- **Experiências a seguir:**
  - ~~sem `DAY_OF_MONTH`~~ (feito: saiu, 7 Dez);
  - sem `DISTANCE` e `CRS_ELAPSED_TIME`;
  - com e sem pesos por classe;
  - features de congestionamento calculadas a partir do horário (voos previstos por aeroporto e hora);
  - ~~feriados~~ (testado: fica desligado, 10 Dez, ver acima).
- ~~Antes do deploy final: retreinar com 2022 + 2023 e avaliar uma única vez no teste~~ (feito: `--final`, v6, ver "Modelo final").
