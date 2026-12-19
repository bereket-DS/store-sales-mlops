# Shared logging and monitoring - for every member

One monitoring stack for the whole team: Prometheus (metrics + alerts), Loki (logs),
Alloy (ships container logs to Loki) and Grafana (dashboards). Each member's service
plugs into it from the member's **own folders**. Nobody edits a shared file to join.

```bash
cp docker/common/.env.example docker/common/.env              # set GRAFANA_ADMIN_PASSWORD
docker compose -f docker/common/docker-compose.yml up -d       # start it first: it creates the network
docker compose -f docker/<member>/docker-compose.yml up -d     # then your service(s)
```

| Open | What |
|---|---|
| http://127.0.0.1:3000 | Grafana. Home: **Store Sales - API overview** (pick a member at the top); one folder per member for their own dashboards. Viewers need no login. |
| http://127.0.0.1:9090/targets | every member's API and whether it is up |
| http://127.0.0.1:9090/alerts | the shared alerts + every member's own |

```
member's API ── /metrics (pull, every 5 s) ──► Prometheus ── alert rules
member's containers ── stdout ─► Alloy ─► Loki ─┴──► Grafana
```

## What every member gets

| | Where | What |
|---|---|---|
| Logs + metrics in your API | `src/common/observability.py` | JSON log lines with a request id, `X-Request-ID` header, `GET /metrics` (request count, latency) |
| Standard dashboard | `grafana/dashboards/api-overview.json` | up / down of every API, requests/s, p95 latency, 5xx rate, latency p50/p95/p99, log lines by level, logs, for the member chosen at the top |
| Standard alerts | `alerts.yml` | `ApiDown` (30 s), `HighLatency` (p95 > 250 ms for 2 min), `HighServerErrorRate` (> 5 % 5xx for 2 min), one alert per service |
| Log search | Loki | `{member="fanuel"}`, `{member="bereket", service="worker"}`, `{member="tehreem", level="ERROR"}` |

## How to join (in your own folders only)

**1. Your API: logs and metrics.** Use the shared module (it gives the metric names
the shared alerts and dashboard expect):

```python
import logging
from fastapi import FastAPI
from src.common.observability import instrument, setup_logging

setup_logging(service="fanuel-api", logger="fanuel")   # JSON lines on stdout for "fanuel.*" loggers
log = logging.getLogger("fanuel.api")
app = FastAPI(title="...")
instrument(app, log)                                    # /metrics + request id + one log line per request

log.info("model loaded", extra={"event": "model_loaded"})   # your own log lines
```

Log to stdout; Alloy collects it. There's no need to push to Loki from the code. Add your own
metrics with `prometheus_client`, prefixed with your name (`fanuel_prediction_value`).
Copy `src/common/observability.py` into your image (see `docker/bereket/Dockerfile`).

**2. Your compose file** (`docker/<member>/docker-compose.yml`): put the API on the shared
network with a unique name, and label every container whose logs you want:

```yaml
services:
  api:
    # ... your build, ports, volumes ...
    labels:
      store-sales.member: fanuel          # Alloy ships this container's logs to Loki
    networks:
      default: {}
      scrape:
        aliases: [fanuel-api]             # the name Prometheus scrapes

networks:
  scrape:
    name: store-sales-scrape
    external: true                        # created by docker/common/docker-compose.yml
```

Remove Prometheus / Grafana / Loki from your own compose file. They would take the same
ports (3000, 9090) as the shared ones.

**3. Tell Prometheus what to scrape.** Create `monitoring/<member>/targets.yml`:

```yaml
- targets: ["fanuel-api:8000"]            # alias:port from step 2
  labels:
    job: fanuel-api                       # one name per service; alerts and dashboards use it
    member: fanuel                        # the API overview dashboard and shared alerts use it
```

Prometheus reads it again by itself; your API appears at http://127.0.0.1:9090/targets
within a minute.

**Optional:**

- `monitoring/<member>/alerts.yml` (or `alerts-*.yml`): your own alert rules, e.g. on your
  model's metrics. Check them, then restart Prometheus:
  ```bash
  docker compose -f docker/common/docker-compose.yml exec prometheus \
    promtool check config /etc/monitoring/common/prometheus.yml
  docker compose -f docker/common/docker-compose.yml restart prometheus
  ```
- `monitoring/<member>/grafana/dashboards/*.json`: your own dashboards, shown in Grafana
  in a folder with your name (restart Grafana the first time). Use the data source uids
  `prometheus` and `loki`. Until the folder exists, Grafana logs one harmless
  "Cannot read directory" line for it at startup.
- Batch jobs (training, drift reports) without an API: just add the
  `store-sales.member` label to the container, and its logs appear in Loki.

## Files

| File | Role |
|---|---|
| `docker/common/docker-compose.yml` | the stack; mounts `monitoring/` read-only so it sees every member's files |
| `prometheus.yml` | scrape `monitoring/<member>/targets*.yml`, load `alerts.yml` + `monitoring/<member>/alerts*.yml` |
| `alerts.yml` | the 3 alerts for every API |
| `config.alloy` | logs of containers labelled `store-sales.member` → Loki, labels `member`, `service`, `container`, `level` |
| `grafana/provisioning/` | data sources (uids `prometheus`, `loki`) and one dashboard folder per member |
| `grafana/dashboards/api-overview.json` | the standard dashboard (home page) |
| `src/common/observability.py` | the Python side: `setup_logging()`, `instrument()` |

## Networks (least privilege)

| Network | Who | Why |
|---|---|---|
| `store-sales-scrape` | Prometheus + every member's API | Prometheus pulls `/metrics` |
| `store-sales-monitoring-net` | Prometheus, Grafana, Loki, Alloy | dashboards, logs |
| each member's own (e.g. `bereket-app-net`) | that member's API, queue, workers ... | private to the member |

Member services cannot reach Grafana, Loki or Alloy. Prometheus cannot reach a member's
Redis or workers. APIs on `store-sales-scrape` can reach each other's API port, which
Prometheus needs. Alloy reads logs through the Docker socket, not over the network. Every
port is bound to 127.0.0.1.

## Checked (2026-12-19)

- Shared stack + bereket's services start. Prometheus target `bereket-api:8010` is `up` with
  `job="bereket-api"`, `member="bereket"`. 9 rules load (3 shared + 6 bereket).
- Loki receives the api, worker and redis logs with `member="bereket"` and the compose
  service name. A 404 request is found by its `X-Request-ID`.
- Grafana provisions "Store Sales (common) / API overview" (home, member picker) and
  "bereket / Store Sales forecast API (bereket)".
- Isolation: a container on `store-sales-scrape` reaches Prometheus and `bereket-api:8010`,
  but not bereket's redis or worker, Grafana, Loki or Alloy. bereket's api cannot reach Grafana,
  Loki or Alloy.
- `docker compose stop api` → shared `ApiDown{job="bereket-api"}` pending, firing after 30 s,
  gone after restart.
