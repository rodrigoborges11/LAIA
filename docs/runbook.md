# Runbook

Procedimentos à mão nas VMs. Tudo o resto corre nos workflows.

## Postgres da VM1 para a VM2 (monitorização)

A API na VM2 grava previsões e labels no schema `monitoring` do Postgres do
MLflow (decisão 1). A VM2 entra com o role `monitoring_writer`, que só lê e
insere nesse schema; o utilizador do MLflow nunca sai da VM1.

**Estado (9 Dez): feito.** O que ficou na VM1:

- Firewall: serviço `laia-pg-firewall.service` (systemd, ativo e enabled), que
  põe `iptables -I DOCKER-USER -i enX0 -p tcp --dport 5432 ! -s 10.17.0.240 -j DROP`
  depois de o Docker arrancar, também após reboot. O Docker passa ao lado do
  `ufw`, por isso a regra vai na `DOCKER-USER`; o `-i enX0` é obrigatório, sem
  ele a regra cortava também o MLflow, que fala com o Postgres pela bridge.
  Não se usou `iptables-persistent` porque no Ubuntu desinstala o `ufw`.
- O MLflow da VM1 corre de `~/mlflow-server/docker-compose.yml` (não do
  compose do repo): o Postgres tem `ports: "10.17.0.236:5432:5432"`; backup em
  `docker-compose.yml.bak-20261209`.
- `scripts/setup_monitoring_db.sh` corrido a partir de `~/laia-setup` (cópia
  de `src/` e `scripts/`): tabelas, view e role `monitoring_writer`. A
  password está em `~/laia-setup/monitoring_password` (só o `admin` lê).
- Testado: a VM2 entra como `monitoring_writer`; de fora (VPN) a 5432 não liga.
- ⚠️ O `monitoring_password` é a password do role: não o copiar para fora da
  VM1 nem para pastas sem `umask 077`; se se perder ou vazar, gerar outra e
  correr de novo o script (faz `ALTER ROLE`) e atualizar o secret.

Para refazer noutra máquina:

```bash
# 1. Firewall antes de publicar a porta (ver o serviço acima)
# 2. Publicar a 5432 no IP da VM e recriar só o Postgres (não a meio de um treino)
docker compose up -d postgres
# 3. Tabelas, view e role; imprime o MONITORING_DSN
umask 077; openssl rand -hex 24 > monitoring_password
MONITORING_PASSWORD=$(cat monitoring_password) scripts/setup_monitoring_db.sh
```

Secret `MONITORING_DSN` = `postgresql+psycopg://monitoring_writer:<password>@10.17.0.236:5432/mlflow`
(o `+psycopg` é obrigatório: a imagem só tem o psycopg 3). Com ele, o próximo
`deploy.yml` passa o DSN à API e o `rolling_f1.yml` começa a escrever o F1.

### Testes manuais com Postgres

Os testes de `tests/monitoring/test_schema.py` precisam de um Postgres e, no
CI, ficam nos saltados (o runner do GitHub não chega às VMs). Antes de mexer
no `schema.py`, correr no portátil num Postgres descartável (nunca contra a
VM1 nem com o compose do MLflow: os testes criam e mexem nas tabelas, e um
`down -v` desse compose apaga a base de dados do MLflow):

```bash
docker run --rm -d --name pg-test -p 127.0.0.1:5433:5432 \
  -e POSTGRES_PASSWORD=test postgres:16-alpine
MONITORING_DSN=postgresql+psycopg://postgres:test@localhost:5433/postgres \
  uv run pytest tests/monitoring/test_schema.py -v
docker stop pg-test   # o --rm apaga o contentor e os dados
```

Depois de uma alteração ao schema (ou à escrita na API), confirmar na VM2 que
a API grava de facto: ver a última linha, mandar um `/classify` com
`request_id` (sem ele não se grava) e ver outra vez; o valor tem de mudar.

```bash
ssh admin@10.17.0.240
last() { docker exec laia-serving python -c "
import os, sqlalchemy as sa
e = sa.create_engine(os.environ['MONITORING_DSN'])
with e.connect() as c:
    print(c.execute(sa.text('SELECT max(created_at) FROM monitoring.predictions')).scalar())"; }
last
curl -s localhost:8080/classify -H 'Content-Type: application/json' -d '{
  "request_id": "runbook-check-'$(date +%s)'", "mode": "sandbox",
  "instances": [{"FL_DATE": "2024-01-08", "OP_UNIQUE_CARRIER": "AA",
    "ORIGIN": "JFK", "DEST": "LAX", "CRS_DEP_TIME": 900}]}'
sleep 2; last
```

O pedido vai como `sandbox`, por isso não entra no F1 nem no drift (só leem
`live`).

Estado a 9 Dez: 7 passam; o `test_predictions_columns` falha porque espera
`request_id` do tipo `uuid` e o schema usa `String(64)` (texto), que é o que
a API grava. O #40 do Duarte alinha o teste com o schema.

## Monitorização na VM2

Corre sozinha no merge (`monitoring.yml`). Grafana em `http://10.17.0.240:3000`
(admin / secret `GRAFANA_ADMIN_PASSWORD`; cópia em `~/grafana_admin_password` na VM2). Prometheus e Alertmanager só em
localhost: `ssh -L 9090:localhost:9090 -L 9093:localhost:9093 admin@10.17.0.240`.

## Referência do drift

`configs/drift_reference.json` é o perfil dos dados de treino (2022–2023)
contra o qual o `drift.py` compara o tráfego live. Quando o modelo em produção
passar a ser treinado com mais meses (ex.: o `dvc_ingest.yml` acrescenta 2024),
regenerar e fazer PR:

```bash
uv run dvc pull data/processed/flights.parquet.dvc
uv run python -m monitoring.drift reference --data data/processed/flights.parquet
```

## Rollback (decisão 12: sempre à mão)

Quando: o modelo ou a imagem em produção estão piores do que os anteriores
(alerta `PerformanceDegradation`/`SubgroupDegradation` logo a seguir a uma
promoção, 5xx depois de um deploy). Se o problema é drift dos dados, voltar
atrás não ajuda: o modelo anterior viu os mesmos dados antigos.

1. Actions → **Rollback** → Run workflow:
   - `image_tag` vazio: volta à imagem que estava antes da última promoção
     (`:previous-production`)
   - ou o SHA do commit de uma run do **Build** (cada uma publica
     `laia-serving:<sha>`; na VM1 `docker image ls ghcr.io/rodrigoborges11/laia-serving`
     mostra as que lá estão)
   - `model_version` só para imagens antigas sem `registered_version.txt`
2. O workflow faz, sem mais nada:
   - re-tag da imagem para `:production` (a que sai fica `:previous-production`)
   - alias `@production` na versão do modelo que está dentro da imagem
   - `deploy.yml` na VM2
   - verifica que a VM2 serve essa versão (`/health` com `Pipeline` e
     `registered_version.txt`); o resumo da run tem quem, de onde, para onde
     e a hora de início e de fim
3. Rollback do rollback: correr outra vez com `image_tag` vazio.

Não corre ao mesmo tempo que um Build ou um Promote (`concurrency: model-release`).

Teste real (9 Dez, objetivo < 5 min):

| Run | De → para | Tempo (do clique à verificação na VM2) |
|---|---|---|
| `48333752213` | imagem de produção → `23fb03e` (modelo v4) | 63 s |
| `48334070262` | sem argumentos → `:previous-production` (a imagem de antes) | 77 s |

Em ambas a API ficou `Pipeline` com o modelo v4 e o `MONITORING_DSN`.

## Alertas por email

Os alertas disparam sempre (Grafana, Prometheus, Alertmanager). Para irem
por email, três secrets do repo; o próximo `monitoring.yml` lê-os:

- `SMTP_USERNAME`: o endereço que envia (ex.: um Gmail)
- `SMTP_PASSWORD`: no Gmail, uma "app password" (Conta Google → Segurança →
  verificação em dois passos ligada → Palavras-passe de apps), não a password
  da conta
- `ALERT_EMAILS`: os destinatários, separados por vírgula
- opcional `SMTP_SMARTHOST` (por omissão `smtp.gmail.com:587`)

Depois: Actions → Monitoring → Run workflow.
