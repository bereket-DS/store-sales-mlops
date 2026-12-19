"""Background jobs for the team app, run by an RQ worker - not by the API process.

The API only puts a job in the Redis queue and answers at once (202 + job id);
a separate worker process takes the job from Redis, runs it and stores the
result. Jobs survive an API restart, and more workers can be added to go faster.

    client ─POST /jobs/export─► api ─enqueue─► Redis ◄─takes jobs─ worker
           ◄─202 {job_id}──────┘                                  │
    client ─GET /jobs/{id}──► api ─reads status/result from Redis ◄┘

Start a worker (docker/common/docker-compose.yml does this in the `worker` service):

    rq worker --url redis://localhost:6379/0 forecast-jobs

The worker never downloads the model: it reads the forecast the app saved in
FORECAST_DIR (forecast.csv + forecast.json), so an export is exactly what the app serves.
Settings (environment): TEST_CSV, FORECAST_DIR as in api.py, plus
    JOBS_DIR  where finished exports are written (default reports/common/jobs)
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

QUEUE_NAME = "forecast-jobs"
log = logging.getLogger("store_sales.jobs")


def jobs_dir() -> Path:
    from src.common.api import repo_path
    return repo_path(os.getenv("JOBS_DIR", "reports/common/jobs"))


def export_forecast(stores: list[int] | None = None, families: list[str] | None = None) -> dict:
    """Write the forecast of the chosen stores/families (all if None) to a CSV file.

    Returns a small summary; the file is reached through GET /jobs/{id}/download.
    """
    from rq import get_current_job

    from src.common.api import Forecast, Settings, setup_logging

    setup_logging()
    job = get_current_job()
    job_id = job.id if job else f"local-{int(time.time())}"
    start = time.perf_counter()
    settings = Settings.from_env()
    if not settings.forecast_csv.exists():
        raise RuntimeError(f"no forecast saved at {settings.forecast_csv} - is the app running?")
    forecast = Forecast.load(settings.forecast_csv, settings.test_csv)
    table = forecast.table.reset_index()

    if stores:
        table = table[table["store_nbr"].isin(stores)]
    if families:
        table = table[table["family"].isin([f.upper() for f in families])]
    if table.empty:
        raise ValueError("no forecast rows match these stores / families")

    out_dir = jobs_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{job_id}.csv"
    table = table.sort_values(["date", "store_nbr", "family"])
    table[["date", "store_nbr", "family", "onpromotion", "sales"]].to_csv(path, index=False)

    model = forecast.model or {}
    summary = {
        "file": path.name,
        "rows": len(table),
        "stores": int(table["store_nbr"].nunique()),
        "families": int(table["family"].nunique()),
        "first_date": str(table["date"].min()),
        "last_date": str(table["date"].max()),
        "total_sales": round(float(table["sales"].sum()), 1),
        "model": {k: model.get(k) for k in ("name", "version", "author")} if model else None,
        "seconds": round(time.perf_counter() - start, 3),
    }
    log.info("export done: %s", summary, extra={"event": "job_done", "request_id": job_id})
    return summary
