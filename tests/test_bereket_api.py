"""Tests for src/bereket/api.py on a tiny fake forecast (2 series x 2 days)."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.bereket.api import app, psi


@pytest.fixture
def client(tmp_path, monkeypatch):
    test = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "date": ["2017-08-16", "2017-08-16", "2017-08-17", "2017-08-17"],
        "store_nbr": [1, 1, 1, 1],
        "family": ["GROCERY I", "BREAD/BAKERY", "GROCERY I", "BREAD/BAKERY"],
        "onpromotion": [5, 0, 7, 0],
    })
    test.to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": [1, 2, 3, 4], "sales": [100.5, 20.0, 110.0, 0.0]}).to_csv(
        tmp_path / "forecast.csv", index=False)
    monkeypatch.setenv("TEST_CSV", str(tmp_path / "test.csv"))
    monkeypatch.setenv("FORECAST_CSV", str(tmp_path / "forecast.csv"))
    monkeypatch.setenv("ENABLE_RETRAIN", "0")
    monkeypatch.delenv("REDIS_URL", raising=False)
    pd.DataFrame({  # past sales for the drift check: same level as the forecast
        "date": pd.to_datetime(["2017-08-14", "2017-08-14", "2017-08-15", "2017-08-15"]),
        "sales": [105.0, 18.0, 98.0, 0.0], "onpromotion": [6, 0, 5, 0],
    }).to_parquet(tmp_path / "reference.parquet")
    monkeypatch.setenv("REFERENCE_PARQUET", str(tmp_path / "reference.parquet"))
    with TestClient(app) as c:   # "with" runs the lifespan: the forecast is loaded
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["forecast"]["rows"] == 4
    assert body["forecast"]["series"] == 2
    assert (body["forecast"]["first_date"], body["forecast"]["last_date"]) == ("2017-08-16", "2017-08-17")


def test_predict(client):
    r = client.post("/predict", json={"store_nbr": 1, "family": "grocery i", "date": "2017-08-17"})
    assert r.status_code == 200
    assert r.json() == {"store_nbr": 1, "family": "GROCERY I", "date": "2017-08-17",
                        "sales": 110.0, "onpromotion": 7}
    assert "X-Request-ID" in r.headers


def test_predict_batch(client):
    items = [{"store_nbr": 1, "family": "BREAD/BAKERY", "date": d} for d in ("2017-08-16", "2017-08-17")]
    r = client.post("/predict/batch", json={"items": items})
    assert [p["sales"] for p in r.json()] == [20.0, 0.0]


def test_forecast_series_with_slash_in_family(client):
    r = client.get("/forecast/1/BREAD/BAKERY")
    assert r.status_code == 200
    assert [p["date"] for p in r.json()] == ["2017-08-16", "2017-08-17"]


@pytest.mark.parametrize("payload, status", [
    ({"store_nbr": 1, "family": "GROCERY I", "date": "2017-09-01"}, 404),   # outside the window
    ({"store_nbr": 1, "family": "TOYS", "date": "2017-08-16"}, 404),        # unknown family
    ({"store_nbr": 2, "family": "GROCERY I", "date": "2017-08-16"}, 404),   # store not in forecast
    ({"store_nbr": 99, "family": "GROCERY I", "date": "2017-08-16"}, 422),  # invalid store number
    ({"store_nbr": 1, "family": "GROCERY I", "date": "not-a-date"}, 422),   # invalid date
])
def test_predict_errors(client, payload, status):
    assert client.post("/predict", json=payload).status_code == status


def test_metrics(client):
    client.post("/predict", json={"store_nbr": 1, "family": "GROCERY I", "date": "2017-08-16"})
    text = client.get("/metrics").text
    assert "bereket_predicted_sales_bucket" in text
    assert "http_requests_total" in text
    assert "bereket_forecast_rows 4.0" in text


def test_psi():
    rng = np.random.default_rng(0)
    ref = rng.lognormal(3, 1, 5000)
    assert psi(ref, ref) == 0.0
    assert psi(ref, rng.lognormal(3, 1, 5000)) < 0.1      # same distribution, new sample
    assert psi(ref, ref * 5) > 0.25                       # sales 5x higher = large shift
    assert psi(np.zeros(100), np.ones(100)) == 0.0        # constant reference: no bins


def test_drift_in_health_and_metrics(client):
    drift = client.get("/health").json()["drift_psi"]
    assert set(drift) == {"sales", "onpromotion"}
    assert all(isinstance(v, float) and v >= 0 for v in drift.values())   # 4 rows: too few to judge the size
    assert 'bereket_drift_psi{feature="sales"}' in client.get("/metrics").text


def test_no_reference_means_no_drift(client, tmp_path, monkeypatch):
    monkeypatch.setenv("REFERENCE_PARQUET", str(tmp_path / "missing.parquet"))
    with TestClient(app) as c:
        assert c.get("/health").json()["drift_psi"] is None


def test_retrain_disabled(client):
    assert client.post("/retrain").status_code == 403


def test_retrain_runs_in_background(client, monkeypatch):
    settings = client.app.state.settings
    monkeypatch.setattr(settings, "enable_retrain", True)
    monkeypatch.setattr(settings, "retrain_cmd", "true")       # a command that succeeds at once
    assert client.post("/retrain").status_code == 202
    status = client.get("/retrain/status").json()
    assert status["status"] == "done"
    assert status["finished_at"] is not None


def test_retrain_failure_keeps_old_forecast(client, monkeypatch):
    settings = client.app.state.settings
    monkeypatch.setattr(settings, "enable_retrain", True)
    monkeypatch.setattr(settings, "retrain_cmd", "false")      # a command that fails
    client.post("/retrain")
    assert client.get("/retrain/status").json()["status"] == "failed"
    r = client.post("/predict", json={"store_nbr": 1, "family": "GROCERY I", "date": "2017-08-16"})
    assert r.json()["sales"] == 100.5


def test_mismatched_forecast_fails_at_startup(tmp_path, monkeypatch):
    pd.DataFrame({"id": [1], "date": ["2017-08-16"], "store_nbr": [1], "family": ["GROCERY I"],
                  "onpromotion": [0]}).to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": [2], "sales": [1.0]}).to_csv(tmp_path / "forecast.csv", index=False)
    monkeypatch.setenv("TEST_CSV", str(tmp_path / "test.csv"))
    monkeypatch.setenv("FORECAST_CSV", str(tmp_path / "forecast.csv"))
    with pytest.raises(ValueError, match="ids do not match"):
        with TestClient(app):
            pass


# ---------------------------------------------------------------- jobs (Redis queue)

@pytest.fixture
def jobs_client(client, tmp_path, monkeypatch):
    """The API with an in-memory Redis; is_async=False runs each job at once, like a worker would."""
    from fakeredis import FakeRedis
    from rq import Queue

    monkeypatch.setenv("JOBS_DIR", str(tmp_path / "jobs"))
    client.app.state.queue = Queue("forecast-jobs", connection=FakeRedis(), is_async=False)
    return client


def test_jobs_need_redis(client):
    assert client.post("/jobs/export", json={}).status_code == 503
    assert client.get("/health").json()["jobs"] == "not configured"


def test_export_job(jobs_client):
    r = jobs_client.post("/jobs/export", json={"stores": [1], "families": ["grocery i"]})
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    status = jobs_client.get(f"/jobs/{job_id}").json()
    assert status["status"] == "finished"
    assert status["result"]["rows"] == 2 and status["result"]["total_sales"] == 210.5
    csv = jobs_client.get(status["download"])
    assert csv.status_code == 200 and csv.headers["content-type"].startswith("text/csv")
    assert csv.text.splitlines()[0] == "date,store_nbr,family,onpromotion,sales"
    assert len(csv.text.splitlines()) == 3


def test_export_all(jobs_client):
    job_id = jobs_client.post("/jobs/export", json={}).json()["job_id"]
    assert jobs_client.get(f"/jobs/{job_id}").json()["result"]["rows"] == 4


def test_failed_job_reports_error(jobs_client):
    job_id = jobs_client.post("/jobs/export", json={"stores": [2]}).json()["job_id"]   # store 2 has no rows
    status = jobs_client.get(f"/jobs/{job_id}").json()
    assert status["status"] == "failed"
    assert "no forecast rows" in status["error"]
    assert jobs_client.get(f"/jobs/{job_id}/download").status_code == 409


@pytest.mark.parametrize("payload, code", [
    ({"families": ["TOYS"]}, 404),
    ({"stores": [99]}, 422),
    ({"stores": []}, 422),
])
def test_export_validation(jobs_client, payload, code):
    assert jobs_client.post("/jobs/export", json=payload).status_code == code


def test_unknown_job(jobs_client):
    assert jobs_client.get("/jobs/0123456789abcdef").status_code == 404
    assert jobs_client.get("/jobs/..%2F..%2Fetc%2Fpasswd").status_code == 404


def test_queue_metrics(jobs_client):
    jobs_client.post("/jobs/export", json={})
    text = jobs_client.get("/metrics").text
    assert 'bereket_jobs_enqueued_total{job="export"}' in text
    assert 'bereket_jobs{state="waiting"} 0.0' in text
    assert 'bereket_jobs{state="finished"} 1.0' in text
    assert jobs_client.get("/health").json()["jobs"] == "0 waiting"
