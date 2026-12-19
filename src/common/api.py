"""The team's forecast app: serves the champion model from DagsHub as a REST API.

One app for the whole team. Each member runs their own experiments and saves
their best model to the DagsHub registry (src/common/registry.py);
src/common/promote.py marks the best one as the champion. At startup this app
downloads the champion, runs it once on the Kaggle test window 2017-08-16 .. 08-31
and answers every request from memory - a request takes about a millisecond
and never runs a model.

    uvicorn src.common.api:app --port 8010 --no-access-log     # docs: http://127.0.0.1:8010/docs
    docker compose -f docker/common/docker-compose.yml up -d    # app + Redis + worker + monitoring

Endpoints
    GET  /health                          is the service up, which model is served
    POST /predict                         forecast for one (store, family, date)
    POST /predict/batch                   forecast for many at once
    GET  /forecast/{store_nbr}/{family}   the 16-day forecast of one series
    POST /reload                          download the current champion again (background task)
    GET  /reload/status                   idle / running / done / failed
    POST /jobs/export                     queue a forecast export in Redis; a worker runs it
    GET  /jobs/{job_id}                   queued / started / finished / failed (+ summary)
    GET  /jobs/{job_id}/download          the finished export as CSV
    GET  /metrics                         Prometheus metrics (requests, latency, predictions)

A new champion: someone saves a better model, runs `python -m src.common.promote --apply`,
then POST /reload (or a restart) serves it. No new image, no code change.

Two ways to run long work without delaying the response:
    BackgroundTasks (/reload)    runs inside the API process after the response is sent
    Redis + RQ worker (/jobs)    the job waits in Redis, a separate worker process runs it -
                                 survives API restarts, add workers to go faster

Settings (environment variables):
    MODEL_URI       champion (default) = models:/store-sales-forecaster@champion;
                    any MLflow model URI or local model folder also works (e.g. for a test)
    MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD   DagsHub (.env)
    TEST_CSV        the rows to forecast                (default data/raw/test.csv)
    REFERENCE_CSV   past sales for the drift check      (default data/raw/train.csv;
                    missing = the app runs without drift metrics)
    FORECAST_DIR    where the app saves the served forecast for the worker (default reports/common)
    REDIS_URL       e.g. redis://redis:6379/0 - enables /jobs (unset: /jobs answers 503)
    JOBS_DIR        where the worker writes exports     (default reports/common/jobs)

Drift check (at startup and after each reload): Population Stability Index (PSI)
of the forecast window against the last 16 days of real sales, on log1p scale -
    store_sales_drift_psi{feature="sales"}        forecast vs recent actual sales (prediction drift)
    store_sales_drift_psi{feature="onpromotion"}  promotions in the forecast window vs recent (data drift)
PSI < 0.1 stable, 0.1 - 0.25 moderate shift, > 0.25 large shift (Prometheus alert).

Logs are one JSON object per line on stdout (request id, path, status, duration),
ready for Loki; passwords and tokens are never logged. Logging, /metrics and the
request id come from src/common/observability.py.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, FastAPI, HTTPException, Request
from prometheus_client import Counter, Gauge, Histogram
from pydantic import BaseModel, ConfigDict, Field

from src.common import observability

REPO_ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("store_sales.api")


def setup_logging() -> None:
    """JSON lines on stdout for every "store_sales.*" logger (app, worker, registry)."""
    observability.setup_logging(service="store-sales-api", logger="store_sales")


# ---------------------------------------------------------------- metrics

PREDICTED_SALES = Histogram(
    "store_sales_predicted_sales", "Distribution of the served sales forecasts (watch it for drift)",
    buckets=(0, 1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
)
PREDICTIONS = Counter("store_sales_predictions_total", "Forecasts served", ["endpoint"])
NOT_FOUND = Counter("store_sales_not_found_total", "Requests outside the forecast", ["reason"])
FORECAST_ROWS = Gauge("store_sales_forecast_rows", "Rows in the loaded forecast")
FORECAST_LOADED = Gauge("store_sales_forecast_loaded_timestamp_seconds", "When the forecast was loaded")
MODEL_VERSION = Gauge("store_sales_model_version", "Registry version of the served model (0 = not from the registry)")
RELOADS = Counter("store_sales_reload_total", "Background model reloads", ["result"])
DRIFT_PSI = Gauge("store_sales_drift_psi", "PSI of the forecast window vs the last 16 days of real data", ["feature"])
JOBS_ENQUEUED = Counter("store_sales_jobs_enqueued_total", "Jobs put in the Redis queue", ["job"])
JOBS = Gauge("store_sales_jobs", "Jobs in Redis by state (-1 = Redis unreachable)", ["state"])


# ---------------------------------------------------------------- settings and data

def repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


@dataclass
class Settings:
    model_uri: str
    test_csv: Path
    reference_csv: Path
    forecast_dir: Path
    redis_url: str | None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_uri=os.getenv("MODEL_URI") or "champion",
            test_csv=repo_path(os.getenv("TEST_CSV", "data/raw/test.csv")),
            reference_csv=repo_path(os.getenv("REFERENCE_CSV", "data/raw/train.csv")),
            forecast_dir=repo_path(os.getenv("FORECAST_DIR", "reports/common")),
            redis_url=os.getenv("REDIS_URL") or None,
        )

    @property
    def forecast_csv(self) -> Path:
        """The served forecast (id,sales), saved by the app for the worker."""
        return self.forecast_dir / "forecast.csv"


def load_model(uri: str):
    """(pyfunc model, info dict). "champion" = the team registry's champion; else an MLflow
    model URI (models:/..., runs:/...) or a local model folder."""
    from src.common import registry

    if uri == "champion":
        return registry.load_champion()
    if uri.startswith(("models:/", "runs:/")):
        registry.connect()
        return registry.load_model(uri), {"uri": uri}
    return registry.load_model(str(repo_path(uri))), {"uri": uri}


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
    model: dict | None = None      # registry info when the forecast came from a model
    by_series: dict = field(init=False, repr=False)
    families: frozenset = field(init=False, repr=False)
    dates: list = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.by_series = {key: rows.droplevel([0, 1]) for key, rows in self.table.groupby(level=[0, 1])}
        self.families = frozenset(family for _, family in self.by_series)
        self.dates = sorted(set(self.table.index.get_level_values("date")))

    @classmethod
    def from_model(cls, model_uri: str, test_csv: Path) -> "Forecast":
        """Run a model that keeps the team contract (src/common/contract.py) once on all of test.csv."""
        from src.common.contract import INPUT_COLUMNS, check_output

        model, info = load_model(model_uri)
        rows = pd.read_csv(test_csv, usecols=INPUT_COLUMNS)
        start = time.perf_counter()
        pred = model.predict(rows)
        check_output(pred, rows["id"].to_numpy(), f"{model_uri} output")
        log.info("model %s predicted %d rows in %.1f s", info.get("uri"), len(rows),
                 time.perf_counter() - start, extra={"event": "model_predicted"})
        forecast = cls.from_predictions(pred, test_csv, info.get("uri", model_uri),
                                        hashlib.md5(pred.to_csv(index=False).encode()).hexdigest())
        forecast.model = info
        return forecast

    @classmethod
    def load(cls, forecast_csv: Path, test_csv: Path) -> "Forecast":
        """From a saved id,sales file (the worker reads what the app saved)."""
        forecast = cls.from_predictions(pd.read_csv(forecast_csv), test_csv, str(forecast_csv),
                                        hashlib.md5(forecast_csv.read_bytes()).hexdigest())
        info = forecast_csv.with_suffix(".json")
        if info.exists():
            forecast.model = json.loads(info.read_text()).get("model")
        return forecast

    @classmethod
    def from_predictions(cls, pred: pd.DataFrame, test_csv: Path, source: str, md5: str) -> "Forecast":
        keys = pd.read_csv(test_csv, usecols=["id", "date", "store_nbr", "family", "onpromotion"])
        if set(pred.columns) != {"id", "sales"}:
            raise ValueError(f"{source}: expected columns id,sales, got {list(pred.columns)}")
        table = keys.merge(pred, on="id", how="left", validate="one_to_one")
        if table["sales"].isna().any() or len(pred) != len(keys):
            raise ValueError(f"{source}: ids do not match {test_csv.name} "
                             f"({len(pred)} forecasts for {len(keys)} test rows)")
        table["date"] = pd.to_datetime(table["date"]).dt.date
        table = table.set_index(["store_nbr", "family", "date"]).sort_index()
        return cls(table, source, md5, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))

    def save(self, path: Path) -> None:
        """Save as id,sales (+ the model info next to it) for the worker; never half-written."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        self.table[["id", "sales"]].sort_values("id").to_csv(tmp, index=False)
        tmp.replace(path)
        path.with_suffix(".json").write_text(json.dumps(
            {"source": self.source, "md5": self.md5, "loaded_at": self.loaded_at, "model": self.model}))

    def info(self) -> dict:
        dates = self.dates
        return {"source": self.source, "md5": self.md5, "rows": len(self.table),
                "series": len(self.by_series),
                "first_date": dates[0].isoformat(), "last_date": dates[-1].isoformat(),
                "loaded_at": self.loaded_at, "model": self.model}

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


def compute_drift(forecast: Forecast, reference_csv: Path) -> dict[str, float] | None:
    """PSI of the forecast window against the last 16 days of the shared raw sales."""
    if not reference_csv.exists():
        log.warning("no reference data at %s - drift metrics disabled", reference_csv,
                    extra={"event": "drift_disabled"})
        return None
    ref = pd.read_csv(reference_csv, usecols=["date", "sales", "onpromotion"], parse_dates=["date"])
    ref = ref[ref["date"] > ref["date"].max() - pd.Timedelta(days=len(forecast.dates))]
    return {"sales": round(psi(ref["sales"], forecast.table["sales"]), 5),
            "onpromotion": round(psi(ref["onpromotion"], forecast.table["onpromotion"]), 5)}


@dataclass
class ReloadState:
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
    """Download the model, forecast all of test.csv, then switch to it (the old one serves until then)."""
    settings: Settings = app.state.settings
    forecast = Forecast.from_model(settings.model_uri, settings.test_csv)
    forecast.save(settings.forecast_csv)
    drift = compute_drift(forecast, settings.reference_csv)
    app.state.forecast, app.state.drift = forecast, drift
    FORECAST_ROWS.set(len(forecast.table))
    FORECAST_LOADED.set(time.time())
    MODEL_VERSION.set(float((forecast.model or {}).get("version") or 0))
    for feature, value in (drift or {}).items():
        DRIFT_PSI.labels(feature).set(value)
    log.info("forecast loaded: %s, drift PSI: %s", json.dumps(forecast.info()), drift,
             extra={"event": "forecast_loaded"})


def connect_queue(redis_url: str | None):
    """The Redis job queue, or None when REDIS_URL is not set."""
    if not redis_url:
        return None
    from redis import Redis
    from rq import Queue

    from src.common.jobs import QUEUE_NAME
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
    # startup: runs once, before the first request - download the champion, forecast, keep it in memory
    setup_logging()
    app.state.settings = Settings.from_env()
    app.state.reload = ReloadState()
    app.state.queue = connect_queue(app.state.settings.redis_url)
    load_forecast(app)
    yield
    # shutdown: runs once, after the last request
    log.info("shutting down", extra={"event": "shutdown"})


app = FastAPI(
    title="Store Sales forecast",
    description="Daily unit-sales forecast per store and product family for 2017-08-16 .. 08-31, "
                "from the team's champion model in the DagsHub registry (GET /health shows which).",
    version="2.0.0",
    lifespan=lifespan,
)
# Shared: GET /metrics (request count + latency) and a request id + JSON log line per request.
observability.instrument(app, log)


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"service": app.title, "docs": "/docs", "health": "/health"}


@app.get("/health", tags=["service"])
def health(request: Request) -> dict:
    waiting = queue_length()
    jobs = ("not configured" if request.app.state.queue is None
            else "redis unreachable" if waiting < 0 else f"{int(waiting)} waiting")
    return {"status": "ok", "forecast": request.app.state.forecast.info(),
            "drift_psi": request.app.state.drift, "reload": request.app.state.reload.status,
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


# ---------------------------------------------------------------- reload (background task)

def run_reload(app: FastAPI) -> None:
    """Runs after the response was sent, in a worker thread: the API keeps answering meanwhile."""
    state: ReloadState = app.state.reload
    log.info("reload started: %s", app.state.settings.model_uri, extra={"event": "reload_started"})
    try:
        load_forecast(app)   # serve the new model's forecast from now on
        model = app.state.forecast.model or {}
        state.status = "done"
        state.detail = f"serving {model.get('uri')} (version {model.get('version')}, author {model.get('author')})"
        RELOADS.labels("done").inc()
        log.info("reload done: %s", state.detail, extra={"event": "reload_done"})
    except Exception as exc:  # keep serving the old forecast
        state.status, state.detail = "failed", str(exc)
        RELOADS.labels("failed").inc()
        log.exception("reload failed", extra={"event": "reload_failed"})
    finally:
        state.finished_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        state.lock.release()


@app.post("/reload", status_code=202, tags=["service"])
def reload(background_tasks: BackgroundTasks, request: Request) -> dict:
    """Download the current champion again and serve it (takes a minute or two).

    Use it after `python -m src.common.promote --apply` moved the champion."""
    state: ReloadState = request.app.state.reload
    if not state.lock.acquire(blocking=False):
        raise HTTPException(409, "a reload is already running")
    state.status, state.detail = "running", ""
    state.started_at, state.finished_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), None
    background_tasks.add_task(run_reload, request.app)
    return {"status": "started", "check": "/reload/status"}


@app.get("/reload/status", tags=["service"])
def reload_status(request: Request) -> dict:
    return request.app.state.reload.public()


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
    from src.common.jobs import export_forecast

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

    from src.common.jobs import jobs_dir

    job = get_job(request, job_id)
    if getattr(job.get_status(), "value", job.get_status()) != "finished":
        raise HTTPException(409, "job not finished yet")
    path = (jobs_dir() / f"{job.id}.csv").resolve()
    if path.parent != jobs_dir().resolve() or not path.exists():
        raise HTTPException(404, "export file not found")
    return FileResponse(path, media_type="text/csv", filename=f"forecast-export-{job.id}.csv")
