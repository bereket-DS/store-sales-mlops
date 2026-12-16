"""Serve my best forecast (the 6-model blend, Kaggle 0.38426) as a REST API.

Batch prediction + online serving: the DVC pipeline (pipelines/bereket/dvc.yaml)
computes the forecast for the Kaggle test window 2017-08-16 .. 08-31. This app
loads it once at startup (lifespan) and answers every request from memory, so a
request takes about a millisecond and never runs a model.

    uvicorn src.bereket.api:app --port 8010 --no-access-log   # docs: http://127.0.0.1:8010/docs

Endpoints
    GET  /health                          is the service up, which forecast is loaded
    POST /predict                         forecast for one (store, family, date)
    POST /predict/batch                   forecast for many at once
    GET  /forecast/{store_nbr}/{family}   the 16-day forecast of one series
    POST /retrain                         rerun the pipeline as a background task (in-process)
    GET  /retrain/status                  idle / running / done / failed
    POST /jobs/export                     queue a forecast export in Redis; a worker runs it
    GET  /jobs/{job_id}                   queued / started / finished / failed (+ summary)
    GET  /jobs/{job_id}/download          the finished export as CSV
    GET  /metrics                         Prometheus metrics (requests, latency, predictions)

Two ways to run long work without delaying the response:
    BackgroundTasks (/retrain)   runs inside the API process after the response is sent -
                                 simple, but lost if the API restarts
    Redis + RQ worker (/jobs)    the job waits in Redis, a separate worker process runs it -
                                 survives API restarts, add workers to go faster

Settings come from environment variables, so Docker / Kubernetes can change them
without touching the code:
    FORECAST_CSV    id,sales file from the pipeline   (default reports/bereket/submission.csv)
    TEST_CSV        Kaggle test.csv: id -> date, store, family   (default data/raw/test.csv)
    ENABLE_RETRAIN  1 = allow POST /retrain           (default 0: a full rerun takes ~3 h)
    RETRAIN_CMD     command POST /retrain runs        (default: dvc repro pipelines/bereket/dvc.yaml)
    REDIS_URL       e.g. redis://redis:6379/0 - enables /jobs (unset: /jobs answers 503)
    JOBS_DIR        where the worker writes exports    (default reports/bereket/jobs)
    REFERENCE_PARQUET  past sales for the drift check (default data/processed/bereket/train.parquet;
                    if it is missing the API still runs, without drift metrics)

Drift check (at startup and after each retrain): Population Stability Index (PSI)
of the forecast window against the last 16 days of real sales, on log1p scale -
    bereket_drift_psi{feature="sales"}        forecast vs recent actual sales (prediction drift)
    bereket_drift_psi{feature="onpromotion"}  promotions in the forecast window vs recent (data drift)
PSI < 0.1 stable, 0.1 - 0.25 moderate shift, > 0.25 large shift (Prometheus alert).

Logs are one JSON object per line on stdout (request id, path, status, duration),
ready for Loki; passwords and tokens are never logged.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, FastAPI, HTTPException, Request
from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("bereket.api")


# ---------------------------------------------------------------- logging

class JsonFormatter(logging.Formatter):
    """One JSON object per log line - easy to search in Loki / Grafana."""

    EXTRA = ("request_id", "method", "path", "status", "duration_ms", "event")

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": dt.datetime.fromtimestamp(record.created, dt.timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "service": "bereket-api",
            "message": record.getMessage(),
        }
        entry.update({k: getattr(record, k) for k in self.EXTRA if hasattr(record, k)})
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("bereket")
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    root.propagate = False


# ---------------------------------------------------------------- metrics

PREDICTED_SALES = Histogram(
    "bereket_predicted_sales", "Distribution of the served sales forecasts (watch it for drift)",
    buckets=(0, 1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
)
PREDICTIONS = Counter("bereket_predictions_total", "Forecasts served", ["endpoint"])
NOT_FOUND = Counter("bereket_not_found_total", "Requests outside the forecast", ["reason"])
FORECAST_ROWS = Gauge("bereket_forecast_rows", "Rows in the loaded forecast")
FORECAST_LOADED = Gauge("bereket_forecast_loaded_timestamp_seconds", "When the forecast was loaded")
RETRAIN_RUNS = Counter("bereket_retrain_total", "Background retraining runs", ["result"])
DRIFT_PSI = Gauge("bereket_drift_psi", "PSI of the forecast window vs the last 16 days of real data", ["feature"])
JOBS_ENQUEUED = Counter("bereket_jobs_enqueued_total", "Jobs put in the Redis queue", ["job"])
JOBS = Gauge("bereket_jobs", "Jobs in Redis by state (-1 = Redis unreachable)", ["state"])


# ---------------------------------------------------------------- settings and data

def repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


@dataclass
class Settings:
    forecast_csv: Path
    test_csv: Path
    enable_retrain: bool
    retrain_cmd: str
    reference_parquet: Path
    redis_url: str | None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            forecast_csv=repo_path(os.getenv("FORECAST_CSV", "reports/bereket/submission.csv")),
            test_csv=repo_path(os.getenv("TEST_CSV", "data/raw/test.csv")),
            enable_retrain=os.getenv("ENABLE_RETRAIN", "0") == "1",
            retrain_cmd=os.getenv("RETRAIN_CMD", "dvc repro pipelines/bereket/dvc.yaml"),
            reference_parquet=repo_path(os.getenv("REFERENCE_PARQUET", "data/processed/bereket/train.parquet")),
            redis_url=os.getenv("REDIS_URL") or None,
        )


@dataclass
class Forecast:
    """The forecast table, indexed by (store_nbr, family, date).

    Lookups are precomputed at load time: one small table per series, the set
    of families and the list of dates - so a request is a dictionary lookup.
    """

    table: pd.DataFrame
    source: str
    md5: str
    loaded_at: str
    by_series: dict = field(init=False, repr=False)
    families: frozenset = field(init=False, repr=False)
    dates: list = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.by_series = {key: rows.droplevel([0, 1]) for key, rows in self.table.groupby(level=[0, 1])}
        self.families = frozenset(family for _, family in self.by_series)
        self.dates = sorted(set(self.table.index.get_level_values("date")))

    @classmethod
    def load(cls, forecast_csv: Path, test_csv: Path) -> "Forecast":
        pred = pd.read_csv(forecast_csv)
        keys = pd.read_csv(test_csv, usecols=["id", "date", "store_nbr", "family", "onpromotion"])
        if set(pred.columns) != {"id", "sales"}:
            raise ValueError(f"{forecast_csv}: expected columns id,sales, got {list(pred.columns)}")
        table = keys.merge(pred, on="id", how="left", validate="one_to_one")
        if table["sales"].isna().any() or len(pred) != len(keys):
            raise ValueError(f"{forecast_csv}: ids do not match {test_csv.name} "
                             f"({len(pred)} forecasts for {len(keys)} test rows)")
        table["date"] = pd.to_datetime(table["date"]).dt.date
        table = table.set_index(["store_nbr", "family", "date"]).sort_index()
        md5 = hashlib.md5(forecast_csv.read_bytes()).hexdigest()
        return cls(table, str(forecast_csv.relative_to(REPO_ROOT) if forecast_csv.is_relative_to(REPO_ROOT)
                              else forecast_csv), md5, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))

    def info(self) -> dict:
        dates = self.dates
        return {"source": self.source, "md5": self.md5, "rows": len(self.table),
                "series": len(self.by_series),
                "first_date": dates[0].isoformat(), "last_date": dates[-1].isoformat(),
                "loaded_at": self.loaded_at}

    def series(self, store_nbr: int, family: str) -> pd.DataFrame:
        family = family.upper()
        if family not in self.families:
            NOT_FOUND.labels("family").inc()
            raise HTTPException(404, f"unknown family {family!r}")
        rows = self.by_series.get((store_nbr, family))
        if rows is None:
            NOT_FOUND.labels("store").inc()
            raise HTTPException(404, f"no forecast for store {store_nbr}")
        return rows

    def one(self, store_nbr: int, family: str, date: dt.date) -> tuple[float, int]:
        rows = self.series(store_nbr, family)
        if date not in rows.index:
            NOT_FOUND.labels("date").inc()
            dates = self.dates
            raise HTTPException(404, f"no forecast for {date}: the forecast covers {dates[0]} .. {dates[-1]}")
        row = rows.loc[date]
        return float(row["sales"]), int(row["onpromotion"])


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index of `current` against `reference`, on log1p scale.

    Bins = deciles of the reference; each bin adds (cur% - ref%) * ln(cur% / ref%).
    0 = same distribution; < 0.1 stable, 0.1 - 0.25 moderate, > 0.25 large shift.
    """
    ref = np.log1p(np.clip(np.asarray(reference, dtype=float), 0, None))
    cur = np.log1p(np.clip(np.asarray(current, dtype=float), 0, None))
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:  # constant reference: one bin, nothing to compare
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / ref.size, 1e-4, None)
    c = np.clip(np.histogram(cur, edges)[0] / cur.size, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def compute_drift(forecast: Forecast, reference_parquet: Path) -> dict[str, float] | None:
    """PSI of the forecast window against the last 16 days of the reference data."""
    if not reference_parquet.exists():
        log.warning("no reference data at %s - drift metrics disabled", reference_parquet,
                    extra={"event": "drift_disabled"})
        return None
    ref = pd.read_parquet(reference_parquet, columns=["date", "sales", "onpromotion"])
    ref = ref[ref["date"] > ref["date"].max() - pd.Timedelta(days=len(forecast.dates))]
    return {"sales": round(psi(ref["sales"], forecast.table["sales"]), 5),
            "onpromotion": round(psi(ref["onpromotion"], forecast.table["onpromotion"]), 5)}


@dataclass
class RetrainState:
    status: str = "idle"           # idle | running | done | failed
    started_at: str | None = None
    finished_at: str | None = None
    detail: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def public(self) -> dict:
        return {"status": self.status, "started_at": self.started_at,
                "finished_at": self.finished_at, "detail": self.detail}


# ---------------------------------------------------------------- request / response models

class PredictRequest(BaseModel):
    store_nbr: int = Field(ge=1, le=54, description="Store number, 1 .. 54")
    family: str = Field(min_length=1, description="Product family, e.g. GROCERY I (case does not matter)")
    date: dt.date = Field(description="A day in the forecast window 2017-08-16 .. 2017-08-31")

    model_config = ConfigDict(json_schema_extra={
        "examples": [{"store_nbr": 44, "family": "GROCERY I", "date": "2017-08-20"}]})


class Prediction(BaseModel):
    store_nbr: int
    family: str
    date: dt.date
    sales: float = Field(description="Forecast unit sales")
    onpromotion: int = Field(description="Items of the family on promotion that day (known in advance)")


class BatchRequest(BaseModel):
    items: list[PredictRequest] = Field(min_length=1, max_length=1000)


class ExportRequest(BaseModel):
    stores: list[int] | None = Field(None, min_length=1, max_length=54, description="Store numbers; null = all")
    families: list[str] | None = Field(None, min_length=1, max_length=33, description="Families; null = all")

    model_config = ConfigDict(json_schema_extra={"examples": [{"stores": [44, 45], "families": None}]})


# ---------------------------------------------------------------- app

def load_forecast(app: FastAPI) -> None:
    settings: Settings = app.state.settings
    forecast = Forecast.load(settings.forecast_csv, settings.test_csv)
    app.state.forecast = forecast
    app.state.drift = compute_drift(forecast, settings.reference_parquet)
    FORECAST_ROWS.set(len(forecast.table))
    FORECAST_LOADED.set(time.time())
    for feature, value in (app.state.drift or {}).items():
        DRIFT_PSI.labels(feature).set(value)
    log.info("forecast loaded: %s, drift PSI: %s", json.dumps(forecast.info()), app.state.drift,
             extra={"event": "forecast_loaded"})


def connect_queue(redis_url: str | None):
    """The Redis job queue, or None when REDIS_URL is not set."""
    if not redis_url:
        return None
    from redis import Redis
    from rq import Queue

    from src.bereket.jobs import QUEUE_NAME
    return Queue(QUEUE_NAME, connection=Redis.from_url(redis_url, socket_timeout=2, socket_connect_timeout=2))


def queue_length(state: str = "waiting") -> float:
    """Jobs in one state, read from Redis when Prometheus scrapes /metrics."""
    queue = getattr(app.state, "queue", None)
    if queue is None:
        return float("nan")
    try:
        if state == "waiting":
            return float(queue.count)
        registry = {"running": queue.started_job_registry, "finished": queue.finished_job_registry,
                    "failed": queue.failed_job_registry}[state]
        return float(registry.count)
    except Exception:   # Redis down: report -1 instead of failing the whole /metrics scrape
        return -1.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    # startup: runs once, before the first request - load the forecast into memory
    setup_logging()
    app.state.settings = Settings.from_env()
    app.state.retrain = RetrainState()
    app.state.queue = connect_queue(app.state.settings.redis_url)
    load_forecast(app)
    yield
    # shutdown: runs once, after the last request
    log.info("shutting down", extra={"event": "shutdown"})


app = FastAPI(
    title="Store Sales forecast - bereket",
    description="Daily unit-sales forecast per store and product family for 2017-08-16 .. 08-31 "
                "(LightGBM x5 + ETS blend, Kaggle RMSLE 0.38426).",
    version="1.0.0",
    lifespan=lifespan,
)
# The default latency buckets start at 0.1 s - far too coarse for ~2 ms requests.
LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5)
Instrumentator(excluded_handlers=["/metrics"]).instrument(
    app, latency_lowr_buckets=LATENCY_BUCKETS).expose(app, include_in_schema=False)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Give every request an id and log one JSON line with its status and duration."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    if request.url.path != "/metrics":   # Prometheus scrapes every few seconds - don't flood the logs
        log.info("%s %s %s", request.method, request.url.path, response.status_code,
                 extra={"event": "request", "request_id": request_id, "method": request.method,
                        "path": request.url.path, "status": response.status_code,
                        "duration_ms": duration_ms})
    return response


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"service": app.title, "docs": "/docs", "health": "/health"}


@app.get("/health", tags=["service"])
def health(request: Request) -> dict:
    waiting = queue_length()
    jobs = ("not configured" if request.app.state.queue is None
            else "redis unreachable" if waiting < 0 else f"{int(waiting)} waiting")
    return {"status": "ok", "forecast": request.app.state.forecast.info(),
            "drift_psi": request.app.state.drift, "retrain": request.app.state.retrain.status,
            "jobs": jobs}


forecast_router = APIRouter(tags=["forecast"])


@forecast_router.post("/predict", response_model=Prediction)
def predict(body: PredictRequest, request: Request) -> Prediction:
    sales, promo = request.app.state.forecast.one(body.store_nbr, body.family, body.date)
    PREDICTIONS.labels("predict").inc()
    PREDICTED_SALES.observe(sales)
    return Prediction(store_nbr=body.store_nbr, family=body.family.upper(), date=body.date,
                      sales=sales, onpromotion=promo)


@forecast_router.post("/predict/batch", response_model=list[Prediction])
def predict_batch(body: BatchRequest, request: Request) -> list[Prediction]:
    out = []
    for item in body.items:
        sales, promo = request.app.state.forecast.one(item.store_nbr, item.family, item.date)
        PREDICTED_SALES.observe(sales)
        out.append(Prediction(store_nbr=item.store_nbr, family=item.family.upper(), date=item.date,
                              sales=sales, onpromotion=promo))
    PREDICTIONS.labels("batch").inc(len(out))
    return out


@forecast_router.get("/forecast/{store_nbr}/{family:path}", response_model=list[Prediction])
def forecast_series(store_nbr: int, family: str, request: Request) -> list[Prediction]:
    """All 16 days of one series. `family:path` lets names like BREAD/BAKERY through."""
    rows = request.app.state.forecast.series(store_nbr, family)
    PREDICTIONS.labels("forecast").inc(len(rows))
    for sales in rows["sales"]:
        PREDICTED_SALES.observe(float(sales))
    return [Prediction(store_nbr=store_nbr, family=family.upper(), date=date,
                       sales=float(r["sales"]), onpromotion=int(r["onpromotion"]))
            for date, r in rows.iterrows()]


app.include_router(forecast_router)


# ---------------------------------------------------------------- retraining (background task)

def run_retrain(app: FastAPI) -> None:
    """Runs after the response was sent, in a worker thread: the API keeps answering meanwhile."""
    state: RetrainState = app.state.retrain
    cmd = app.state.settings.retrain_cmd
    log.info("retrain started: %s", cmd, extra={"event": "retrain_started"})
    try:
        proc = subprocess.run(shlex.split(cmd), cwd=REPO_ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"exit code {proc.returncode}: {proc.stderr.strip()[-500:]}")
        load_forecast(app)   # serve the new forecast from now on
        state.status, state.detail = "done", "new forecast loaded"
        RETRAIN_RUNS.labels("done").inc()
        log.info("retrain done", extra={"event": "retrain_done"})
    except Exception as exc:  # keep serving the old forecast
        state.status, state.detail = "failed", str(exc)
        RETRAIN_RUNS.labels("failed").inc()
        log.exception("retrain failed", extra={"event": "retrain_failed"})
    finally:
        state.finished_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        state.lock.release()


@app.post("/retrain", status_code=202, tags=["service"])
def retrain(background_tasks: BackgroundTasks, request: Request) -> dict:
    """Start retraining and answer at once (202 Accepted); poll /retrain/status."""
    if not request.app.state.settings.enable_retrain:
        raise HTTPException(403, "retraining is disabled - start the API with ENABLE_RETRAIN=1")
    state: RetrainState = request.app.state.retrain
    if not state.lock.acquire(blocking=False):
        raise HTTPException(409, "retraining is already running")
    state.status, state.detail = "running", ""
    state.started_at, state.finished_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), None
    background_tasks.add_task(run_retrain, request.app)
    return {"status": "started", "check": "/retrain/status"}


@app.get("/retrain/status", tags=["service"])
def retrain_status(request: Request) -> dict:
    return request.app.state.retrain.public()


# ---------------------------------------------------------------- jobs (Redis queue + RQ worker)

JOB_ID = re.compile(r"[0-9a-f-]{8,64}")
for _state in ("waiting", "running", "finished", "failed"):
    JOBS.labels(_state).set_function(lambda state=_state: queue_length(state))


def get_queue(request: Request):
    queue = request.app.state.queue
    if queue is None:
        raise HTTPException(503, "job queue not configured - start the API with REDIS_URL")
    return queue


def get_job(request: Request, job_id: str):
    from rq.exceptions import NoSuchJobError
    from rq.job import Job

    queue = get_queue(request)
    if not JOB_ID.fullmatch(job_id):
        raise HTTPException(404, "unknown job")
    try:
        return Job.fetch(job_id, connection=queue.connection)
    except NoSuchJobError:
        raise HTTPException(404, "unknown job (results are kept for 1 hour)") from None


def iso(value) -> str | None:
    return value.isoformat(timespec="seconds") if value else None


@app.post("/jobs/export", status_code=202, tags=["jobs"])
def export_job(body: ExportRequest, request: Request) -> dict:
    """Queue a forecast export and answer at once; a worker builds the CSV."""
    from src.bereket.jobs import export_forecast

    forecast = request.app.state.forecast
    unknown = sorted({f.upper() for f in body.families or []} - forecast.families)
    if unknown:
        raise HTTPException(404, f"unknown families: {unknown}")
    if body.stores and any(not 1 <= s <= 54 for s in body.stores):
        raise HTTPException(422, "store numbers are 1 .. 54")
    queue = get_queue(request)
    try:
        job = queue.enqueue(export_forecast, body.stores, body.families,
                            job_timeout=600, result_ttl=3600, failure_ttl=3600)
    except Exception as exc:   # Redis unreachable
        log.exception("enqueue failed", extra={"event": "job_enqueue_failed"})
        raise HTTPException(503, "job queue unavailable") from exc
    JOBS_ENQUEUED.labels("export").inc()
    log.info("job queued: %s", job.id, extra={"event": "job_queued", "request_id": job.id})
    return {"job_id": job.id, "status": "queued", "check": f"/jobs/{job.id}"}


@app.get("/jobs/{job_id}", tags=["jobs"])
def job_status(job_id: str, request: Request) -> dict:
    job = get_job(request, job_id)
    status = job.get_status()
    status = getattr(status, "value", status)
    out = {"job_id": job.id, "status": status, "enqueued_at": iso(job.enqueued_at),
           "started_at": iso(job.started_at), "ended_at": iso(job.ended_at)}
    if status == "finished":
        out["result"] = job.return_value()
        out["download"] = f"/jobs/{job.id}/download"
    elif status == "failed":
        result = job.latest_result()
        out["error"] = (result.exc_string or "").strip().splitlines()[-1] if result else "unknown error"
    return out


@app.get("/jobs/{job_id}/download", tags=["jobs"])
def job_download(job_id: str, request: Request):
    from fastapi.responses import FileResponse

    from src.bereket.jobs import jobs_dir

    job = get_job(request, job_id)
    if getattr(job.get_status(), "value", job.get_status()) != "finished":
        raise HTTPException(409, "job not finished yet")
    path = (jobs_dir() / f"{job.id}.csv").resolve()
    if path.parent != jobs_dir().resolve() or not path.exists():
        raise HTTPException(404, "export file not found")
    return FileResponse(path, media_type="text/csv", filename=f"forecast-export-{job.id}.csv")
