# common - monitoring of the team app

Prometheus (metrics + alerts), Loki (logs), Alloy (ships container logs to Loki) and
Grafana (dashboards) for the one forecast app (`src/common/api.py`). They start with the
app: `docker compose -f docker/common/docker-compose.yml up -d` (see `docker/common/README.md`).

| Open | What |
|---|---|
| http://127.0.0.1:3000 | Grafana. Home: **Store Sales API** - champion version, requests, latency, drift, jobs, logs. Viewers need no login. |
| http://127.0.0.1:9090/targets | is the app up |
| http://127.0.0.1:9090/alerts | the 9 alert rules |

```
app ── /metrics (pull, every 5 s) ──► Prometheus ── alert rules
app, worker, redis ── stdout ─► Alloy ─► Loki ─┴──► Grafana
```

## What is measured

| | Where | What |
|---|---|---|
| Logs + request metrics | `src/common/observability.py` | JSON log lines with a request id, `X-Request-ID` header, `GET /metrics` (request count, latency) |
| App metrics | `src/common/api.py` | `store_sales_model_version` (which champion), `store_sales_predicted_sales`, `store_sales_drift_psi`, `store_sales_forecast_loaded_timestamp_seconds`, `store_sales_reload_total`, `store_sales_jobs` |
| Dashboard | `grafana/dashboards/store-sales-api.json` | 16 panels (home page) |
| Alerts | `alerts.yml` | `ApiDown` (3 min: startup downloads the model), `HighLatency`, `HighServerErrorRate`, `ForecastStale`, `DataDrift`, `ReloadFailed`, `RedisUnreachable`, `JobBacklog`, `JobsFailing` |
| Log search | Loki | `{service="api"}`, `{service="worker"}`, `{service="api", level="ERROR"}` |

## Files

| File | Role |
|---|---|
| `prometheus.yml` | scrape the app (`api:8010`, job `store-sales-api`) and itself, load `alerts.yml` |
| `alerts.yml` | the alert rules |
| `config.alloy` | logs of containers labelled `store-sales.logs: "true"` → Loki, labels `service`, `project`, `container`, `level` |
| `grafana/provisioning/` | data sources (uids `prometheus`, `loki`) and the dashboard folder |
| `grafana/dashboards/store-sales-api.json` | the dashboard |

Check the Prometheus config after a change, then restart it:

```bash
docker compose -f docker/common/docker-compose.yml exec prometheus \
  promtool check config /etc/monitoring/common/prometheus.yml
docker compose -f docker/common/docker-compose.yml restart prometheus
```

## Networks (least privilege)

| Network | Who | Why |
|---|---|---|
| `app` | api, redis, worker | the job queue |
| `metrics` | api, Prometheus | Prometheus pulls `/metrics` |
| `monitoring` | Prometheus, Grafana, Loki, Alloy | dashboards, logs |

Prometheus cannot reach Redis or the worker; the api cannot reach Grafana, Loki or Alloy.
Alloy reads logs through the Docker socket, not over the network. Every port is bound to 127.0.0.1.
