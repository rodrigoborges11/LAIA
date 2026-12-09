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

## Monitorização na VM2

Corre sozinha no merge (`monitoring.yml`). Grafana em `http://10.17.0.240:3000`
(admin / secret `GRAFANA_ADMIN_PASSWORD`; cópia em `~/grafana_admin_password` na VM2). Prometheus e Alertmanager só em
localhost: `ssh -L 9090:localhost:9090 -L 9093:localhost:9093 admin@10.17.0.240`.

## Rollback

Por escrever (tarefa de terça 8).
