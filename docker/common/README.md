# common - docker: the team's one app

One compose project runs the whole solution: the forecast app, its job queue and the
monitoring. The app serves whichever model is the **champion** in the DagsHub registry,
so nothing here belongs to one member.

| File | What |
|---|---|
| `Dockerfile` | image of the team app (`src/common/api.py`) and its worker (`src/common/jobs.py`): python:3.12-slim, non-root user, health check |
| `Dockerfile.dockerignore` | sends only `src/common/` and the requirements to the build (the context is the repo root) |
| `requirements-app.txt` | the app's libraries + what the champion model needs at run time (LightGBM, MLflow, pandas ...) |
| `docker-compose.yml` | api, redis, worker, prometheus, loki, alloy, grafana |
| `.env.example` | copy to `.env` (git-ignored): Grafana password, DagsHub MLflow token, optional ports |

```bash
cp docker/common/.env.example docker/common/.env      # fill in the Grafana password + your DagsHub token
docker compose -f docker/common/docker-compose.yml up -d --build
docker compose -f docker/common/docker-compose.yml logs -f api   # wait for "forecast loaded" (~2-3 min)
curl -s 127.0.0.1:8010/health                                    # which champion is served
curl -s -X POST 127.0.0.1:8010/predict -H 'Content-Type: application/json' \
     -d '{"store_nbr": 44, "family": "GROCERY I", "date": "2017-08-20"}'
docker compose -f docker/common/docker-compose.yml down          # stop (data volumes are kept)
```

## How a model gets here

```
each member: own experiments -> python -m src.common.registry ... --upload   (new version)
anyone:      python -m src.common.promote --apply                            (lowest rmsle_val = champion)
the app:     curl -X POST 127.0.0.1:8010/reload                             (downloads the new champion)
```

The image never contains a model. At startup (and on `POST /reload`) the app downloads
`models:/store-sales-forecaster@champion` with the owner's code packed inside it, runs it once
on `data/raw/test.csv` and answers every request from memory. A model whose code needs a
library the image does not have (e.g. statsmodels) must add it to `requirements-app.txt`
in the same PR that registers it.

**Long jobs (Redis + worker):** `POST /jobs/export` answers at once with a job id; the
`worker` container (same image, command `rq worker`) takes the job from Redis and writes
the CSV to the `jobs-data` volume; `GET /jobs/{id}` shows queued / started / finished /
failed, then `GET /jobs/{id}/download` returns the file. The worker reads the forecast the
app saved (`forecast-data` volume), so it never downloads the model itself.

```bash
curl -s -X POST 127.0.0.1:8010/jobs/export -H 'Content-Type: application/json' -d '{"stores": [44, 45]}'
curl -s 127.0.0.1:8010/jobs/<job_id>                 # status + summary (incl. the model version)
curl -s -O -J 127.0.0.1:8010/jobs/<job_id>/download  # the CSV
```

The api only mounts the shared raw data (`data/raw/test.csv`, `data/raw/train.csv` for the
drift check), read-only. Monitoring: see [`monitoring/common/README.md`](../../monitoring/common/README.md).
