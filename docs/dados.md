# Dados e features

## Origem e nomes das colunas

Os ficheiros mensais (`PREZIP`, 2022–2023) usam nomes diferentes da página de seleção de campos da BTS, que é o formato que a avaliação envia (ex.: `FL_DATE`). O `src/pipeline/data.py` renomeia ao carregar:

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

## Filtro e variável-alvo

- Ficam só voos com `Cancelled == 0`, `Diverted == 0` e `ArrDelay` válido (enunciado, secção 2).
- Alvo a partir de `ArrDelay` (atrasos negativos = chegou adiantado): `on_time` < 15, `moderate_delay` 15–59, `severe_delay` ≥ 60.
- Tipos leves (`category`, `float32`) por causa dos 8 GiB da VM1. As colunas inteiras (horas previstas, número do voo) ficam em `float32` e não em `int16`, porque um único valor em falta faria a conversão falhar.

## Colunas proibidas (leakage) — para validar em grupo

Só se sabem depois da partida, por isso nunca entram no modelo:

- **Partida real:** `DepTime`, `DepDelay`, `DepDelayMinutes`, `DepDel15`, `DepartureDelayGroups`, `FirstDepTime`
- **Rolagem e voo:** `TaxiOut`, `WheelsOff`, `WheelsOn`, `TaxiIn`, `AirTime`, `ActualElapsedTime`
- **Chegada real (o próprio alvo):** `ArrTime`, `ArrDelay`, `ArrDelayMinutes`, `ArrDel15`, `ArrivalDelayGroups`
- **Causas de atraso:** `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`
- **Cancelamento e desvio:** `Cancelled`, `CancellationCode`, `Diverted`, `DivAirportLandings`, `DivReachedDest`, `DivActualElapsedTime`, `DivArrDelay`, `DivDistance`, todas as `Div1…Div5*`, `TotalAddGTime`, `LongestAddGTime`

Sem leakage mas inúteis: `Flights` (sempre 1), `Year`/`Quarter`/`Month`/`DayofMonth`/`DayOfWeek` (derivam de `FL_DATE`), IDs e nomes de cidade/estado redundantes com `ORIGIN`/`DEST`.

**Casos duvidosos (decidir em grupo):**

- `TAIL_NUM`: conhecida antes da partida, mas o avião pode ser trocado e a cardinalidade é muito alta. Proposta: fora do baseline.
- `OP_CARRIER_FL_NUM`: conhecido antes da partida, mas é um identificador com pouca informação por si só. Proposta: fora do baseline.
- `DEP_TIME_BLK` / `ARR_TIME_BLK`: vêm das horas *previstas*, por isso não são leakage, mas são redundantes com a hora prevista.

## Features do baseline (`src/pipeline/features.py`)

| Feature | Origem | Tipo |
|---|---|---|
| `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST` | colunas originais | categórica |
| `MONTH`, `DAY_OF_WEEK`, `DAY_OF_MONTH` | `FL_DATE` | numérica |
| `DEP_HOUR`, `ARR_HOUR` | `CRS_DEP_TIME`, `CRS_ARR_TIME` (HHMM // 100) | numérica |
| `DISTANCE`, `CRS_ELAPSED_TIME` | colunas originais | numérica |

Campos obrigatórios na API: `FL_DATE`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`. Os restantes podem faltar e ficam como valores em falta, que o LightGBM trata nativamente.

## Split temporal

Treino 2022 · validação jan–jun 2023 · teste jul–dez 2023 (`temporal_split`).

## EDA

Saída de `scripts/eda.py` sobre os dados filtrados (2022–2023):

- **Voos:** 13 275 415, que ocupam 456 MiB em memória (36 bytes por linha). Cabem com folga nos 8 GiB da VM1, por isso dá para treinar com os dados todos, sem plano B.
- **Classes:** `on_time` 79,2 %, `moderate_delay` 13,9 %, `severe_delay` 6,9 %. O desequilíbrio justifica os pesos por classe e o macro-F1. Prever sempre `on_time` dá 79 % de accuracy, mas um macro-F1 de cerca de 0,29.
- **Estabilidade entre anos:** 2022 (78,9 / 14,1 / 7,0 %) e 2023 (79,4 / 13,7 / 6,9 %) são quase iguais, por isso o split temporal não altera muito a distribuição do alvo.
- **Split:** treino 6 532 012 · validação 3 279 959 · teste 3 463 444.
- **Valores em falta:** nenhum nas colunas que guardamos, depois do filtro. Mesmo assim, a API pode receber campos em falta, e o pipeline tem de os tratar.
- **Cardinalidade:** `OP_UNIQUE_CARRIER` 17 · `ORIGIN` 372 · `DEST` 373 · estados 53 · `TAIL_NUM` 6349. Origem e destino são tratáveis como categóricas no LightGBM; `TAIL_NUM` é demasiado alta para o baseline.

**Amostras** (`scripts/make_samples.py`, seed 42):

- **CI:** 1200 voos (50 por mês, com pelo menos 5 de cada classe por mês): 783 / 237 / 180. As classes raras estão sobrerrepresentadas de propósito, para os testes terem sempre exemplos das três.
- **Desenvolvimento:** 132 758 voos (1 %), com as mesmas proporções do total (79,2 / 13,9 / 6,9 %).
