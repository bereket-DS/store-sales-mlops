"""Tests for the team app (src/common/api.py) with a fake champion model (2 series x 2 days)."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.common.api as api
from src.common.api import app, psi
from src.common.contract import ContractError

CHAMPION = {"name": "store-sales-forecaster", "version": "2", "author": "bereket",
            "rmsle_val": "0.39056", "uri": "models:/store-sales-forecaster@champion"}
SALES = {1: 100.5, 2: 20.0, 3: 110.0, 4: 0.0}
REAL_LOAD_MODEL = api.load_model      # kept before the fixtures replace it


class FakeModel:
    """Keeps the team contract: test rows in, id + sales out."""

    def __init__(self, sales=SALES, columns=("id", "sales")):
        self.sales, self.columns = sales, list(columns)

    def predict(self, rows):
        out = pd.DataFrame({"id": rows["id"].to_numpy(), "sales": rows["id"].map(self.sales).to_numpy()})
        return out.set_axis(self.columns, axis=1)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Environment for the app; returns the list of models load_model() will hand out, in order."""
    pd.DataFrame({
        "id": [1, 2, 3, 4],
        "date": ["2017-08-16", "2017-08-16", "2017-08-17", "2017-08-17"],
        "store_nbr": [1, 1, 1, 1],
        "family": ["GROCERY I", "BREAD/BAKERY", "GROCERY I", "BREAD/BAKERY"],
        "onpromotion": [5, 0, 7, 0],
    }).to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({  # past sales for the drift check: same level as the forecast
        "id": [0, 0, 0, 0], "date": ["2017-08-14", "2017-08-14", "2017-08-15", "2017-08-15"],
        "store_nbr": [1] * 4, "family": ["GROCERY I", "BREAD/BAKERY"] * 2,
        "sales": [105.0, 18.0, 98.0, 0.0], "onpromotion": [6, 0, 5, 0],
    }).to_csv(tmp_path / "train.csv", index=False)
    monkeypatch.setenv("TEST_CSV", str(tmp_path / "test.csv"))
    monkeypatch.setenv("REFERENCE_CSV", str(tmp_path / "train.csv"))
    monkeypatch.setenv("FORECAST_DIR", str(tmp_path / "forecast"))
    monkeypatch.delenv("MODEL_URI", raising=False)          # default: the champion
    monkeypatch.delenv("REDIS_URL", raising=False)
    models, asked = [FakeModel()], []

    def fake_load(uri):
        asked.append(uri)
        model = models.pop(0) if len(models) > 1 else models[0]
        if isinstance(model, Exception):
            raise model
        return model, CHAMPION

    monkeypatch.setattr(api, "load_model", fake_load)
    return {"models": models, "asked": asked, "dir": tmp_path}


@pytest.fixture
def client(setup):
    with TestClient(app) as c:   # "with" runs the lifespan: the champion is loaded
        yield c


def test_health_shows_the_champion(client, setup):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["reload"] == "idle"
    assert setup["asked"] == ["champion"]
    forecast = body["forecast"]
    assert forecast["model"] == CHAMPION and forecast["source"] == CHAMPION["uri"]
    assert forecast["rows"] == 4 and forecast["series"] == 2
    assert (forecast["first_date"], forecast["last_date"]) == ("2017-08-16", "2017-08-17")


def test_predict(client):
    r = client.post("/predict", json={"store_nbr": 1, "family": "grocery i", "date": "2017-08-17"})
    assert r.status_code == 200
    assert r.json() == {"store_nbr": 1, "family": "GROCERY I", "date": "2017-08-17",
                        "sales": 110.0, "onpromotion": 7}
    assert "X-Request-ID" in r.headers

    r = client.post("/predict", json={"store_nbr": 1, "family": "GROCERY I", "date": "2017-08-16"})
    assert r.json()["sales"] == 100.5


def test_predict_batch(client):
    r = client.post("/predict/batch", json={"items": [
        {"store_nbr": 1, "family": "GROCERY I", "date": "2017-08-16"},
        {"store_nbr": 1, "family": "BREAD/BAKERY", "date": "2017-08-17"},
    ]})
    assert [p["sales"] for p in r.json()] == [100.5, 0.0]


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
    assert "store_sales_predicted_sales_bucket" in text
    assert "http_requests_total" in text
    assert "store_sales_forecast_rows 4.0" in text
    assert "store_sales_model_version 2.0" in text


def test_forecast_is_saved_for_the_worker(client, setup):
    saved = pd.read_csv(setup["dir"] / "forecast" / "forecast.csv")
    assert saved["id"].tolist() == [1, 2, 3, 4] and saved["sales"].tolist() == list(SALES.values())
    info = json.loads((setup["dir"] / "forecast" / "forecast.json").read_text())
    assert info["model"]["version"] == "2"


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
    assert 'store_sales_drift_psi{feature="sales"}' in client.get("/metrics").text


def test_no_reference_means_no_drift(setup, monkeypatch):
    monkeypatch.setenv("REFERENCE_CSV", str(setup["dir"] / "missing.csv"))
    with TestClient(app) as c:
        assert c.get("/health").json()["drift_psi"] is None


def test_reload_serves_the_new_champion(client, setup):
    setup["models"][:] = [FakeModel({**SALES, 1: 200.0})]
    assert client.post("/reload").status_code == 202
    status = client.get("/reload/status").json()
    assert status["status"] == "done" and "version 2" in status["detail"]
    r = client.post("/predict", json={"store_nbr": 1, "family": "GROCERY I", "date": "2017-08-16"})
    assert r.json()["sales"] == 200.0
    assert 'store_sales_reload_total{result="done"} 1.0' in client.get("/metrics").text


def test_failed_reload_keeps_the_old_forecast(client, setup):
    setup["models"][:] = [RuntimeError("DagsHub unreachable")]
    client.post("/reload")
    status = client.get("/reload/status").json()
    assert status["status"] == "failed" and "DagsHub unreachable" in status["detail"]
    r = client.post("/predict", json={"store_nbr": 1, "family": "GROCERY I", "date": "2017-08-16"})
    assert r.json()["sales"] == 100.5


@pytest.mark.parametrize("model, message", [
    (FakeModel(columns=("id", "pred")), "columns must be exactly"),
    (FakeModel({1: 1.0, 2: -5.0, 3: 1.0, 4: 1.0}), "negative"),
])
def test_model_that_breaks_the_contract_fails_at_startup(setup, model, message):
    setup["models"][:] = [model]
    with pytest.raises(ContractError, match=message):
        with TestClient(app):
            pass


def test_model_uri_can_be_a_local_folder(setup, monkeypatch):
    from src.common import registry

    monkeypatch.setattr(api, "load_model", REAL_LOAD_MODEL)   # the real routing, a fake download
    loaded = []
    monkeypatch.setattr(registry, "load_model", lambda uri: loaded.append(uri) or FakeModel())
    monkeypatch.setenv("MODEL_URI", "models/bereket/blend")
    with TestClient(app) as c:
        assert loaded == [str(api.REPO_ROOT / "models" / "bereket" / "blend")]
        assert c.get("/health").json()["forecast"]["model"] == {"uri": "models/bereket/blend"}
        assert "store_sales_model_version 0.0" in c.get("/metrics").text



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
    assert status["result"]["model"] == {"name": "store-sales-forecaster", "version": "2", "author": "bereket"}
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
    assert 'store_sales_jobs_enqueued_total{job="export"}' in text
    assert 'store_sales_jobs{state="waiting"} 0.0' in text
    assert 'store_sales_jobs{state="finished"} 1.0' in text
    assert jobs_client.get("/health").json()["jobs"] == "0 waiting"
