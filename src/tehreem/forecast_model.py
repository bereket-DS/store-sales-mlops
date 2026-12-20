"""Tehreem's LightGBM as ONE MLflow pyfunc model that keeps the team contract.

    Input   DataFrame with the columns of Kaggle test.csv:
            id, date, store_nbr, family, onpromotion   (date as 'YYYY-MM-DD')
    Output  DataFrame id, sales - one row per input row, same order, sales >= 0

Every feature of a forecast day (lags, rolling means, weekday mean, stores, oil,
holidays, calendar) is known before the 16 days start, because all lags are 16
days or more. package_model.py builds them once with features.py and stores them
here; predict() looks each row up, takes onpromotion from the input, runs the
booster and applies the same zero rule as train.py predict_sales().

So a few rows get the same numbers as the whole test set (the contract checks this),
and a request can ask "what if this family is on promotion?".

The model folder (written by package_model.py):

    tehreem/booster.txt          the trained booster (models/tehreem/submission_model.txt)
    tehreem/future.parquet       all features of every store/family/day of the forecast window
    tehreem/inactive.parquet     store/family series with no sales in the last zero_history_days
    tehreem/meta.json            feature list, category columns, forecast window

Needs only pandas, numpy, lightgbm, pyarrow and mlflow - the libraries of the team
app image (docker/common/requirements-app.txt).
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

INPUT_COLUMNS = ['id', 'date', 'store_nbr', 'family', 'onpromotion']
ROW_KEY = ['key_date', 'key_store', 'key_family']   # plain copies of date, store_nbr, family


class TehreemForecaster:
    """The booster and the stored forecast-window features; predict() takes test rows."""

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        meta = json.loads((folder / 'meta.json').read_text())
        self.features = meta['features']
        self.window = (pd.Timestamp(meta['window_start']), pd.Timestamp(meta['window_end']))
        self.booster = lgb.Booster(model_file=str(folder / 'booster.txt'))
        self.future = pd.read_parquet(folder / 'future.parquet')
        for column in meta['categoricals']:     # parquet keeps integer categories as plain numbers
            self.future[column] = self.future[column].astype('category')
        self.index = pd.MultiIndex.from_frame(self.future[ROW_KEY])
        inactive = pd.read_parquet(folder / 'inactive.parquet')
        self.inactive = pd.MultiIndex.from_frame(inactive[['key_store', 'key_family']])

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in INPUT_COLUMNS if c not in rows.columns]
        if missing:
            raise ValueError(f'missing columns: {", ".join(missing)}')
        dates = pd.to_datetime(rows['date']).dt.normalize()
        start, end = self.window
        outside = ~dates.between(start, end)
        if outside.any():
            raise ValueError(f'{int(outside.sum())} rows have a date outside the forecast window '
                             f'{start.date()} .. {end.date()}')
        stores = rows['store_nbr'].astype('int64').to_numpy()
        families = rows['family'].astype(str).to_numpy()
        wanted = pd.MultiIndex.from_arrays([dates.astype(self.future['key_date'].dtype).to_numpy(),
                                            stores, families], names=ROW_KEY)
        positions = self.index.get_indexer(wanted)
        if (positions < 0).any():
            raise ValueError(f'{int((positions < 0).sum())} rows have an unknown store/family')

        X = self.future.iloc[positions][self.features].reset_index(drop=True)
        X['onpromotion'] = rows['onpromotion'].to_numpy().astype(X['onpromotion'].dtype)
        sales = np.maximum(0, np.expm1(self.booster.predict(X)))
        # the zero rule of predict_sales(): no sales in the last zero_history_days -> 0
        sales[pd.MultiIndex.from_arrays([stores, families]).isin(self.inactive)] = 0
        return pd.DataFrame({'id': rows['id'].to_numpy(), 'sales': sales})


class TehreemModel(mlflow.pyfunc.PythonModel):
    """MLflow wrapper: the app calls model.predict(test_rows)."""

    def load_context(self, context):
        self.forecaster = TehreemForecaster(context.artifacts['tehreem'])

    def predict(self, context, model_input, params=None):
        return self.forecaster.predict(model_input)
