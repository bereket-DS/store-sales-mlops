"""Fanuel's LightGBM as ONE MLflow pyfunc model that keeps the team contract.

    Input   DataFrame with the columns of Kaggle test.csv:
            id, date, store_nbr, family, onpromotion   (date as 'YYYY-MM-DD')
    Output  DataFrame id, sales - one row per input row, same order, sales >= 0

Inside: the same features as pipeline.py run_submission() builds for the test
rows - the last known rolling stats per store/family, oil price by date,
holidays, calendar, onpromotion from the input - then the booster.

Every row is predicted from its own values plus the stored tables, so a few
rows get the same numbers as the whole test set (the contract checks this).

The model folder (written by package_model.py):

    fanuel/booster.txt            the trained LightGBM booster (text, no pickle)
    fanuel/latest_stats.parquet   last rolling stats per store/family
    fanuel/oil_daily.parquet      one oil price per calendar day (gaps filled by date)
    fanuel/stores.parquet         stores.csv (city, state for local holidays)
    fanuel/holidays.parquet       holidays_events.csv
    fanuel/categories.json        store_nbr and family categories of the training data

Needs only pandas, numpy, lightgbm, pyarrow and mlflow - the libraries of the team
app image (docker/common/requirements-app.txt). No scikit-learn, seaborn or joblib.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from src.fanuel.feature_engineering import build_features

INPUT_COLUMNS = ["id", "date", "store_nbr", "family", "onpromotion"]
SERIES = ["store_nbr", "family"]


class FanuelForecaster:
    """The trained model and its tables; predict() takes test rows, returns id, sales."""

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        self.booster = lgb.Booster(model_file=str(folder / "booster.txt"))
        self.stats = pd.read_parquet(folder / "latest_stats.parquet")
        self.oil = pd.read_parquet(folder / "oil_daily.parquet")
        self.stores = pd.read_parquet(folder / "stores.parquet")
        self.holidays = pd.read_parquet(folder / "holidays.parquet")
        cats = json.loads((folder / "categories.json").read_text())
        self.cats = (pd.CategoricalDtype(cats["store_nbr"]), pd.CategoricalDtype(cats["family"]))

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in INPUT_COLUMNS if c not in rows.columns]
        if missing:
            raise ValueError(f"missing columns: {', '.join(missing)}")
        df = pd.DataFrame({
            "id": rows["id"].to_numpy(),
            "date": pd.to_datetime(rows["date"]).dt.normalize().astype(self.oil["date"].dtype).to_numpy(),
            "store_nbr": rows["store_nbr"].astype("int64").to_numpy(),
            "family": rows["family"].astype(str).to_numpy(),
            "onpromotion": rows["onpromotion"].astype("int64").to_numpy(),
        })
        # oil by DATE (not by row order), then the last known stats of each series,
        # exactly like run_submission(): a series it never saw gets 0
        df = df.merge(self.oil, on="date", how="left")
        df = df.merge(self.stats, on=SERIES, how="left").fillna(0)
        X, _ = build_features(df, self.stores, self.holidays, train_categories=self.cats)
        sales = np.clip(np.expm1(self.booster.predict(X)), 0, None)
        return pd.DataFrame({"id": rows["id"].to_numpy(), "sales": sales})


class FanuelModel(mlflow.pyfunc.PythonModel):
    """MLflow wrapper: the app calls model.predict(test_rows)."""

    def load_context(self, context):
        self.forecaster = FanuelForecaster(context.artifacts["fanuel"])

    def predict(self, context, model_input, params=None):
        return self.forecaster.predict(model_input)
