"""Shared logging and metrics for the team app (and any other FastAPI service).

Two calls give any API the logs and metrics the shared monitoring stack
(docker/common/, monitoring/common/) expects:

    import logging
    from fastapi import FastAPI
    from src.common.observability import instrument, setup_logging

    log = logging.getLogger("store_sales.api")
    app = FastAPI(title="...")
    instrument(app, log)                      # GET /metrics + one JSON log line per request

    # at startup (module level, or in the lifespan):
    setup_logging(service="store-sales-api", logger="store_sales")

What you get
    /metrics     http_requests_total{handler, method, status} and
                 http_request_duration_seconds - the names the shared alerts and the
                 "Store Sales API" dashboard use. Add your own metrics with prometheus_client.
    logs         one JSON object per line on stdout:
                 {"time", "level", "logger", "service", "message", + request fields}
                 Alloy ships them to Loki; Grafana filters by level and request id.
    X-Request-ID every response carries one (the caller's, or a new one), and the same id
                 is in the log line - so one request can be followed from client to logs.

Log extra fields with `extra=`, e.g. log.info("model loaded", extra={"event": "model_loaded"}).
Never log passwords or tokens.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import sys
import time
import uuid

from fastapi import FastAPI, Request
from prometheus_client import CollectorRegistry
from prometheus_fastapi_instrumentator import Instrumentator

# Fields copied from `extra=` into the JSON line when present.
EXTRA_FIELDS = ("request_id", "method", "path", "status", "duration_ms", "event")

# The instrumentator's default buckets start at 0.1 s: too coarse for APIs that answer in ~ms.
LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)


class JsonFormatter(logging.Formatter):
    """One JSON object per log line - easy to search in Loki / Grafana."""

    def __init__(self, service: str) -> None:
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": dt.datetime.fromtimestamp(record.created, dt.timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "service": self.service,
            "message": record.getMessage(),
        }
        entry.update({k: getattr(record, k) for k in EXTRA_FIELDS if hasattr(record, k)})
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def setup_logging(service: str, logger: str, level: int = logging.INFO) -> logging.Logger:
    """Send `logger` and its children (e.g. "store_sales" -> "store_sales.api") to stdout as JSON.

    Safe to call more than once: the handler is replaced, not added again.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(service))
    root = logging.getLogger(logger)
    root.handlers[:] = [handler]
    root.setLevel(level)
    root.propagate = False
    return root


def instrument(app: FastAPI, log: logging.Logger, latency_buckets=LATENCY_BUCKETS,
               registry: CollectorRegistry | None = None) -> None:
    """Add GET /metrics and a middleware that gives every request an id and logs it.

    Call once, right after creating the app (before it starts). `registry`: leave it
    out in a service (the default registry also holds your own prometheus_client
    metrics); tests that build several apps in one process pass a fresh one each.
    """
    Instrumentator(excluded_handlers=["/metrics"], registry=registry).instrument(
        app, latency_lowr_buckets=latency_buckets).expose(app, include_in_schema=False)

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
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
