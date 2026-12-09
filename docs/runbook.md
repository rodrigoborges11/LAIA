# Runbook

Procedimentos à mão nas VMs. Tudo o resto corre nos workflows.

## Postgres da VM1 para a VM2 (monitorização)

A API na VM2 grava previsões e labels no schema `monitoring` do Postgres do
MLflow (decisão 1). A VM2 entra com o role `monitoring_writer`, que só lê e
insere nesse schema; o utilizador do MLflow nunca sai da VM1.

Uma vez, na VM1, na pasta do repo:

```bash
# 1. Firewall ANTES de publicar a porta. O Docker passa ao lado do ufw, por
#    isso a regra vai na chain DOCKER-USER. O -i é obrigatório: sem ele a
#    regra também corta o MLflow, que fala com o Postgres pela bridge do Docker
IFACE=$(ip -o -4 addr show | awk '/10\.17\.0\.236/ {print $2}')
sudo iptables -I DOCKER-USER -i "$IFACE" -p tcp --dport 5432 ! -s 10.17.0.240 -j DROP
sudo apt install -y iptables-persistent && sudo netfilter-persistent save   # sobrevive a reboots

# 2. Publicar a 5432 no IP da VM1 (recria só o Postgres; não correr a meio de um treino)
echo "POSTGRES_BIND=10.17.0.236" >> docker/mlflow/.env
docker compose -f docker/mlflow/docker-compose.yml up -d postgres

# 3. Tabelas, view e role monitoring_writer; imprime o MONITORING_DSN
MONITORING_PASSWORD=$(openssl rand -hex 24)
echo "$MONITORING_PASSWORD"   # guardar: vai para o secret
MONITORING_PASSWORD=$MONITORING_PASSWORD scripts/setup_monitoring_db.sh
```

Depois:

- GitHub → Settings → Secrets → Actions → `MONITORING_DSN` =
  `postgresql+psycopg://monitoring_writer:<password>@10.17.0.236:5432/mlflow`
  (o `+psycopg` é obrigatório: a imagem só tem o psycopg 3)
- Verificar da VM2: `docker run --rm postgres:16-alpine pg_isready -h 10.17.0.236`
  dá `accepting connections`; do teu portátil (VPN), o mesmo comando não liga
- O próximo `deploy.yml` passa o DSN à API; o `rolling_f1.yml` começa a
  escrever o F1 rolling de hora a hora

## Monitorização na VM2

Corre sozinha no merge (`monitoring.yml`). Grafana em `http://10.17.0.240:3000`
(admin / secret `GRAFANA_ADMIN_PASSWORD`). Prometheus e Alertmanager só em
localhost: `ssh -L 9090:localhost:9090 -L 9093:localhost:9093 admin@10.17.0.240`.

## Rollback

Por escrever (tarefa de terça 8).
