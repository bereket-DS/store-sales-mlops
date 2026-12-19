# bereket - docker

| File | What |
|---|---|
| `Dockerfile` | image of the forecast API (`src/bereket/api.py`): python:3.12-slim, non-root user, health check |
| `Dockerfile.dockerignore` | sends only the API code to the build (the context is the repo root) |
| `docker-compose.yml` | API + Redis + RQ worker; plugs into the shared monitoring stack (`docker/common/`, see `monitoring/common/README.md`) |
| `requirements-api.txt` | libraries of the API image only (FastAPI, pandas, Prometheus client) |
| `requirements.txt` | everything `src/bereket` needs to train (LightGBM, statsmodels, MLflow, DVC ...) |
| `.env.example` | copy to `.env` (git-ignored); optional `FORECAST_CSV` (the Grafana password is in `docker/common/.env`) |

```bash
# the forecast must exist first: dvc repro pipelines/bereket/dvc.yaml
cp docker/common/.env.example docker/common/.env                  # then edit the Grafana password
docker compose -f docker/common/docker-compose.yml up -d          # shared monitoring, first
docker compose -f docker/bereket/docker-compose.yml up -d --build
curl -s -X POST 127.0.0.1:8010/predict -H 'Content-Type: application/json' \
     -d '{"store_nbr": 44, "family": "GROCERY I", "date": "2017-08-20"}'
docker compose -f docker/bereket/docker-compose.yml logs -f api   # JSON logs
docker compose -f docker/bereket/docker-compose.yml down          # stop
```

**Long jobs (Redis + worker):** `POST /jobs/export` answers at once with a job id; the
`worker` container (same image, command `rq worker`) takes the job from Redis and writes
the CSV to the shared `jobs-data` volume; `GET /jobs/{id}` shows queued / started /
finished / failed, then `GET /jobs/{id}/download` returns the file. Queued jobs survive an
API restart (Redis saves to disk). More workers: `docker compose -f docker/bereket/docker-compose.yml up -d --scale worker=3`.

```bash
curl -s -X POST 127.0.0.1:8010/jobs/export -H 'Content-Type: application/json' -d '{"stores": [44, 45]}'
curl -s 127.0.0.1:8010/jobs/<job_id>                 # status + summary
curl -s -O -J 127.0.0.1:8010/jobs/<job_id>/download  # the CSV
```

Networks: `bereket-app-net` (api, redis, worker) is mine. The api also joins the shared
`store-sales-scrape` network as `bereket-api`, so the shared Prometheus can scrape it. It
cannot reach Grafana, Loki or Alloy, and nothing outside reaches my redis or worker. Every
container has the label `store-sales.member: bereket`, so the shared Alloy ships its logs to Loki.
Containers find each other by service name (`redis://redis:6379`).

The image holds only code and libraries. The forecast (`reports/bereket/`), `test.csv`
and the drift reference (`data/processed/bereket/train.parquet`) are mounted
read-only, so a new forecast needs only `docker compose restart api`, not a new image.
