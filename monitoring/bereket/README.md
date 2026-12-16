# bereket - monitoring

Metrics, logs, dashboards and alerts for my forecast API (`src/bereket/api.py`).
Everything runs with one command from `docker/bereket/docker-compose.yml`:

```bash
cp docker/bereket/.env.example docker/bereket/.env     # set GRAFANA_ADMIN_PASSWORD
docker compose -f docker/bereket/docker-compose.yml up -d --build
```

| Open | What |
|---|---|
| http://127.0.0.1:3000 | Grafana - home dashboard "Store Sales forecast API (bereket)", no login needed to view |
| http://127.0.0.1:9090/alerts | Prometheus - the 6 alert rules and their state |
| http://127.0.0.1:8010/docs | the API itself |

```
api ── /metrics (pull, every 5 s) ──► Prometheus ── alert rules
 │                                        │
 └─ JSON logs on stdout ─► Alloy ─► Loki ─┴──► Grafana dashboard
```

**Networks** (least privilege - each container reaches only what it needs):

| Network | Containers | Why |
|---|---|---|
| `bereket-app-net` | api, redis, worker, prometheus | job queue; Prometheus must scrape the api |
| `bereket-monitoring-net` | prometheus, grafana, loki, alloy | dashboards, logs |

The api, redis and the worker cannot reach Grafana / Loki / Alloy and they cannot reach them - checked by
calling across the networks (name resolution fails). Alloy reads the logs through the
Docker socket, not over the network.

## Files

| File | Role |
|---|---|
| `prometheus.yml` | scrape the api every 5 s (and Prometheus itself) |
| `alerts.yml` | ApiDown, HighLatency, HighServerErrorRate, ForecastStale, DataDrift, RetrainFailed, RedisUnreachable, JobBacklog, JobsFailing |
| `config.alloy` | Grafana Alloy (Promtail's successor): container logs → Loki, `level` as a label |
| `grafana/provisioning/` | data sources (Prometheus, Loki) and the dashboard folder, loaded at startup |
| `grafana/dashboards/bereket-api.json` | the dashboard (15 panels) |

## What is monitored and why

| Question | Panel / alert | Source |
|---|---|---|
| Is the service available? | API up · `ApiDown` | Prometheus `up` |
| How much load? | Requests / s by endpoint and status | `http_requests_total` |
| Are responses delayed? | p95 latency, p50/p95/p99 over time · `HighLatency` (p95 > 250 ms) | `http_request_duration_seconds` |
| Software errors? | 5xx error rate · `HighServerErrorRate` (> 5 %) · log lines by level | metrics + Loki |
| Contract compliance | Requests outside the forecast (unknown family/store, date outside 08-16..08-31) | `bereket_not_found_total` |
| What does the model serve? | Served forecasts: sales distribution | `bereket_predicted_sales` histogram |
| Is the forecast up to date? | Forecast age · `ForecastStale` (> 16 days) | `bereket_forecast_loaded_timestamp_seconds` |
| Data / prediction drift | Max drift, Drift (PSI) over time · `DataDrift` (PSI > 0.25) | `bereket_drift_psi` |
| What happened to one request? | API logs (JSON: request id, path, status, duration) | Loki |
| Background jobs | Jobs by state (waiting / running / finished / failed) · `JobBacklog` (> 20 waiting 5 min), `JobsFailing`, `RedisUnreachable` | `bereket_jobs{state}` |
| What does the worker do? | Worker logs | Loki `{service="worker"}` |

**Drift** = Population Stability Index of the forecast window against the last 16 days
of real data (deciles of the reference, log1p scale): `sales` compares the served
forecast with recent actual sales (prediction drift), `onpromotion` compares this
window's promotions with recent ones (input data drift). < 0.1 stable, > 0.25 large.
Current values: sales 0.0016, onpromotion 0.0077 - stable.
Concept drift (the sales-feature relationship changing) needs the real sales of the
forecast days; the Kaggle test window has none, so it can only be measured on the
validation window (RMSLE in `pipelines/bereket/metrics.json`).

## Checked (2026-12-16)

- All 5 containers start; the api is `healthy`; Prometheus targets `up`; 6 rules loaded.
- Network isolation: api → grafana/loki and grafana/loki → api are blocked; prometheus → api and grafana → prometheus/loki work.
- Steady traffic: ~17 req/s, p50 1.7 ms, p95 2.5 ms; 404s counted by reason.
- Loki receives the api's JSON logs (`{service="api"}`); every dashboard panel returns data.
- `docker compose stop api` → `ApiDown` pending, then firing after 30 s → inactive after restart.

Security: every port is bound to 127.0.0.1; the Grafana admin password lives only in the
git-ignored `docker/bereket/.env`; the api runs as a non-root user and logs no secrets.
