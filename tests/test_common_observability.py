"""Tests for src/common/observability.py on a tiny app, as any member would use it."""

import json
import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

from src.common.observability import instrument, setup_logging


def make_app() -> FastAPI:
    app = FastAPI()
    # a fresh registry per app: the bereket API's tests run in the same process
    instrument(app, logging.getLogger("member.api"), registry=CollectorRegistry())

    @app.get("/hello")
    def hello() -> dict:
        return {"ok": True}

    return app


def test_metrics_endpoint_has_the_shared_metric_names():
    client = TestClient(make_app())
    client.get("/hello")
    text = client.get("/metrics").text
    lines = [line for line in text.splitlines() if line.startswith("http_requests_total{")]
    assert any('handler="/hello"' in line and 'status="2xx"' in line for line in lines)
    assert "http_request_duration_seconds_bucket" in text
    assert 'le="0.001"' in text            # fine latency buckets, not the 0.1 s default


def test_request_id_is_kept_or_created():
    client = TestClient(make_app())
    assert client.get("/hello", headers={"X-Request-ID": "abc123"}).headers["X-Request-ID"] == "abc123"
    assert len(client.get("/hello").headers["X-Request-ID"]) == 16


def test_one_json_log_line_per_request(capsys):
    setup_logging(service="member-api", logger="member")
    client = TestClient(make_app())
    client.get("/hello", headers={"X-Request-ID": "abc123"})
    client.get("/metrics")                   # scrapes are not logged
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(lines) == 1
    entry = lines[0]
    assert entry["service"] == "member-api"
    assert entry["logger"] == "member.api"
    assert entry["level"] == "INFO"
    assert (entry["request_id"], entry["path"], entry["status"]) == ("abc123", "/hello", 200)
    assert entry["duration_ms"] >= 0


def test_errors_are_logged_with_the_traceback(capsys):
    log = setup_logging(service="member-api", logger="member")
    try:
        1 / 0
    except ZeroDivisionError:
        log.exception("failed", extra={"event": "boom"})
    entry = json.loads(capsys.readouterr().out)
    assert entry["level"] == "ERROR" and entry["event"] == "boom"
    assert "ZeroDivisionError" in entry["error"]


def test_setup_logging_twice_does_not_duplicate_lines(capsys):
    setup_logging(service="member-api", logger="member")
    log = setup_logging(service="member-api", logger="member")
    log.info("once")
    assert len(capsys.readouterr().out.splitlines()) == 1
