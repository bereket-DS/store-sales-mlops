# bereket - monitoring

Metrics, logs, dashboards and alerts for my forecast API (`src/bereket/api.py`).
They run on the **shared** monitoring stack (`docker/common/`, see
[monitoring/common/README.md](../common/README.md)); this folder holds only what is mine:

```bash
cp docker/common/.env.example docker/common/.env            # set GRAFANA_ADMIN_PASSWORD
docker compose -f docker/common/docker-compose.yml up -d     # the shared stack, first
docker compose -f docker/bereket/docker-compose.yml up -d --build
```

| Open | What |
|---|---|
| http://127.0.0.1:3000 | Grafana: folder "bereket" → "Store Sales forecast API (bereket)"; home: the shared API overview |
| http://127.0.0.1:9090/alerts | Prometheus: the shared alerts + my 6 |
| http://127.0.0.1:8010/docs | the API itself |

```
api ── /metrics (pull, every 5 s) ──► Prometheus ── alert rules        (shared stack)
 │                                        │
 └─ JSON logs on stdout ─► Alloy ─► Loki ─┴──► Grafana dashboard       (shared stack)
```

## Files

| File | Role |
|---|---|
| `targets.yml` | tells the shared Prometheus to scrape `bereket-api:8010` (`job="bereket-api"`, `member="bereket"`) |
| `alerts.yml` | my own rules: ForecastStale, DataDrift, RetrainFailed, RedisUnreachable, JobBacklog, JobsFailing |
| `grafana/dashboards/bereket-api.json` | my dashboard (15 panels), loaded into the Grafana folder "bereket" |

Shared (`monitoring/common/`, `src/common/observability.py`): ApiDown, HighLatency,
HighServerErrorRate for every API; the JSON log format, request ids and `/metrics`; the
data sources; the log shipping (my containers carry the label `store-sales.member: bereket`).

**Networks:** my api, redis and worker share `bereket-app-net`. Only the api also joins the
shared `store-sales-scrape` network (as `bereket-api`), so Prometheus can scrape it.
Prometheus and the other members' services cannot reach my redis or worker, and my
services cannot reach Grafana, Loki or Alloy.

## What is monitored and why

| Question | Panel / alert | Source |
|---|---|---|
| Is the service available? | API up · `ApiDown` (shared) | Prometheus `up` |
| How much load? | Requests / s by endpoint and status | `http_requests_total` |
| Are responses delayed? | p95 latency, p50/p95/p99 over time · `HighLatency` (shared, p95 > 250 ms) | `http_request_duration_seconds` |
| Software errors? | 5xx error rate · `HighServerErrorRate` (shared, > 5 %) · log lines by level | metrics + Loki |
| Contract compliance | Requests outside the forecast (unknown family/store, date outside 08-16..08-31) | `bereket_not_found_total` |
| What does the model serve? | Served forecasts: sales distribution | `bereket_predicted_sales` histogram |
| Is the forecast up to date? | Forecast age · `ForecastStale` (> 16 days) | `bereket_forecast_loaded_timestamp_seconds` |
| Data / prediction drift | Max drift, Drift (PSI) over time · `DataDrift` (PSI > 0.25) | `bereket_drift_psi` |
| What happened to one request? | API logs (JSON: request id, path, status, duration) | Loki `{member="bereket", service="api"}` |
| Background jobs | Jobs by state (waiting / running / finished / failed) · `JobBacklog` (> 20 waiting 5 min), `JobsFailing`, `RedisUnreachable` | `bereket_jobs{state}` |
| What does the worker do? | Worker logs | Loki `{member="bereket", service="worker"}` |

**Drift** = Population Stability Index of the forecast window against the last 16 days
of real data (deciles of the reference, log1p scale): `sales` compares the served
forecast with recent actual sales (prediction drift), `onpromotion` compares this
window's promotions with recent ones (input data drift). < 0.1 stable, > 0.25 large.
Current values: sales 0.0016, onpromotion 0.0077 - stable.
Concept drift (the sales-feature relationship changing) needs the real sales of the
forecast days; the Kaggle test window has none, so it can only be measured on the
validation window (RMSLE in `pipelines/bereket/metrics.json`).

## Checked

2026-12-16, with its own stack: all containers start; p50 1.7 ms, p95 2.5 ms at ~17 req/s;
every dashboard panel returns data.

2026-12-19, on the shared stack: target `up` with `job="bereket-api"`, `member="bereket"`;
my 6 rules + the 3 shared ones load; Loki has the api, worker and redis logs under
`member="bereket"`; a 404 is found by its request id; isolation as above; stopping the api
fires the shared `ApiDown{job="bereket-api"}` after 30 s, and it clears after restart.

Security: every port is bound to 127.0.0.1; the Grafana admin password lives only in the
git-ignored `docker/common/.env`; the api runs as a non-root user and logs no secrets.
