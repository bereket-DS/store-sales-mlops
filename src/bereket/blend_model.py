"""My 6-model blend (Kaggle 0.38426) as ONE MLflow pyfunc model.

This is the team's model contract (see the "one app" proposal): any app can
load the model and call predict() without knowing how it works inside.

    Input   DataFrame with the columns of Kaggle test.csv:
            id, date, store_nbr, family, onpromotion
            date as 'YYYY-MM-DD'; every date inside the 16 forecast days
            after the history ends (the Kaggle test window 2017-08-16 .. 08-31)
    Output  DataFrame id, sales - one row per input row, same order, sales >= 0

    model = mlflow.pyfunc.load_model("models/bereket/blend")
    model.predict(pd.read_csv("data/raw/test.csv"))

Inside, the same steps as pipelines/bereket: 5 LightGBM members (one booster
per horizon bucket 1-4, 5-8, 9-12, 13-16 days) and ETS, the zero rule, then a
weighted mean in log space. src/bereket/package_blend.py trains the members
and writes the model folder:

    blend/meta.json             members, weights, horizons, feature lists
    blend/history.parquet       prepared sales rows up to the last known day
    blend/future.parquet        prepared rows of the forecast window (stores,
                                oil, holidays - all known in advance)
    blend/lgbm/<member>/L<n>.txt.gz  the trained boosters (gzipped text)
    blend/ets.parquet           the ETS forecast (ETS reads past sales only,
                                so it does not depend on the input rows)
    blend/zeros.parquet         series with no sales in the last 56 days -> 0

The input's onpromotion replaces the stored one for the same date, store and
family, so a request can ask "what if this family is on promotion?". Every
other row of the window keeps its known promotion, so a few rows get the same
numbers as the whole test set.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from src.bereket.features import build_features
from src.common.contract import INPUT_COLUMNS as CONTRACT_COLUMNS

ROW_KEY = ["date", "store_nbr", "family"]
SERIES = ["store_nbr", "family"]


def validate_rows(rows: pd.DataFrame, window: tuple[pd.Timestamp, pd.Timestamp],
                  known_series: pd.DataFrame) -> pd.DataFrame:
    """Check the input against the contract; return a clean copy.

    Raises ValueError with a message an API can show as-is.
    """
    if not isinstance(rows, pd.DataFrame):
        raise ValueError("input must be a DataFrame with columns " + ", ".join(CONTRACT_COLUMNS))
    missing = [c for c in CONTRACT_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    if rows.empty:
        raise ValueError("no rows to predict")
    if rows[CONTRACT_COLUMNS].isna().any().any():
        raise ValueError("input has empty values")

    out = pd.DataFrame({
        "id": rows["id"].astype("int64").to_numpy(),
        "date": pd.to_datetime(rows["date"]).dt.normalize().to_numpy(),
        "store_nbr": rows["store_nbr"].astype("int64").to_numpy(),
        "family": rows["family"].astype(str).to_numpy(),
        "onpromotion": rows["onpromotion"].astype("int64").to_numpy(),
    })
    start, end = window
    outside = ~out["date"].between(start, end)
    if outside.any():
        raise ValueError(f"{int(outside.sum())} rows have a date outside the forecast window "
                         f"{start.date()} .. {end.date()}")
    if (out["onpromotion"] < 0).any():
        raise ValueError("onpromotion must be >= 0")
    unknown = out[SERIES].merge(known_series.assign(_known=True), on=SERIES, how="left")["_known"].isna()
    if unknown.any():
        first = out.loc[unknown.to_numpy()].iloc[0]
        raise ValueError(f"{int(unknown.sum())} rows have an unknown store/family, "
                         f"e.g. store {first['store_nbr']} / {first['family']}")
    if out.duplicated(ROW_KEY).any():
        raise ValueError("the same date/store/family appears more than once")
    return out


def bucket_masks(days_ahead: np.ndarray, horizons: list[int]) -> list[tuple[int, np.ndarray]]:
    """[(L, mask)]: the booster for bucket L predicts days lower < h <= L."""
    out, lower = [], 0
    for L in horizons:
        out.append((L, (days_ahead > lower) & (days_ahead <= L)))
        lower = L
    return out


def load_booster(folder: Path):
    """A booster saved as L<n>.txt.gz (package_blend.py) or as plain L<n>.txt."""
    import lightgbm as lgb

    gz = folder.with_suffix(".txt.gz")
    if gz.exists():
        data = gz.read_bytes()
        # A download from DagsHub may arrive already unpacked under the same name:
        # the server sends .gz files as Content-Encoding: gzip and the client decodes them.
        text = gzip.decompress(data).decode() if data[:2] == b"\x1f\x8b" else data.decode()
        return lgb.Booster(model_str=text)
    return lgb.Booster(model_file=str(folder.with_suffix(".txt")))


def blend_log(preds: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Weighted mean in log1p space, weights divided by their sum (as blend_preds.py)."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return np.expm1(sum(wi * np.log1p(np.clip(p, 0.0, None)) for wi, p in zip(w, preds)))


class BlendForecaster:
    """Loads the model folder once; predict() answers any rows of the window."""

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        self.meta = json.loads((folder / "meta.json").read_text())
        self.history_end = pd.Timestamp(self.meta["history_end"])
        self.horizons = self.meta["horizons"]
        self.window = (self.history_end + pd.Timedelta(days=1),
                       self.history_end + pd.Timedelta(days=self.horizons[-1]))
        self.history = pd.read_parquet(folder / "history.parquet")
        self.future = pd.read_parquet(folder / "future.parquet")
        self.future_key = self.future[ROW_KEY].assign(
            store_nbr=self.future["store_nbr"].astype("int64"), family=self.future["family"].astype(str))
        self.known_series = self.future_key[SERIES].drop_duplicates()
        self.ets = self._keyed(pd.read_parquet(folder / "ets.parquet"))
        self.zeros = pd.read_parquet(folder / "zeros.parquet").astype({"store_nbr": "int64", "family": "str"})
        self.boosters = {
            m["name"]: {int(L): load_booster(folder / "lgbm" / m["name"] / f"L{L}")
                        for L in m["features"]}
            for m in self.meta["members"] if m["model"] == "lgbm"
        }

    @staticmethod
    def _keyed(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.astype({"store_nbr": "int64", "family": "str"})

    def _frame(self, rows: pd.DataFrame) -> pd.DataFrame:
        """history + the whole window, with the input's promotions put in."""
        future = self.future.copy()
        asked = self.future_key.merge(rows[[*ROW_KEY, "onpromotion"]], on=ROW_KEY, how="left")["onpromotion"]
        future["onpromotion"] = asked.fillna(future["onpromotion"]).astype(future["onpromotion"].dtype).to_numpy()
        df = pd.concat([self.history, future], ignore_index=True)
        df["family"] = df["family"].astype("category")
        return df

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = validate_rows(rows, self.window, self.known_series)
        days_ahead = (rows["date"] - self.history_end).dt.days.to_numpy()
        df = self._frame(rows)

        members = self.meta["members"]
        preds = {m["name"]: np.full(len(rows), np.nan) for m in members}
        for L, mask in bucket_masks(days_ahead, self.horizons):
            if not mask.any():
                continue                      # no input row in this bucket: skip its features
            frame, _ = build_features(df.copy(), min_lag=L)
            frame = frame.loc[frame["date"] > self.history_end]
            keyed = frame[ROW_KEY].assign(store_nbr=frame["store_nbr"].astype("int64"),
                                          family=frame["family"].astype(str))
            pos = rows[ROW_KEY].merge(keyed.assign(_pos=np.arange(len(frame))), on=ROW_KEY, how="left")["_pos"]
            X = frame.iloc[pos.to_numpy()[mask]]
            for m in members:
                if m["model"] == "lgbm":
                    booster = self.boosters[m["name"]][L]
                    preds[m["name"]][mask] = np.expm1(booster.predict(X[m["features"][str(L)]]))

        ets = rows[ROW_KEY].merge(self.ets, on=ROW_KEY, how="left")["pred"].to_numpy()
        is_zero = rows[SERIES].merge(self.zeros.assign(_z=True), on=SERIES, how="left")["_z"].notna().to_numpy()
        out = []
        for m in members:
            p = ets.copy() if m["model"] == "ets" else preds[m["name"]]
            if np.isnan(p).any():
                raise RuntimeError(f"member {m['name']}: some rows got no prediction")
            p = np.clip(p, 0.0, None)          # the zero rule, as train.apply_zero_rule
            p[is_zero] = 0.0
            out.append(p)
        sales = blend_log(out, [m["weight"] for m in members])
        return pd.DataFrame({"id": rows["id"].to_numpy(), "sales": sales})

    def info(self) -> dict:
        return {"model": self.meta["name"], "history_end": self.meta["history_end"],
                "window": [d.date().isoformat() for d in self.window],
                "members": {m["name"]: round(m["weight"], 4) for m in self.meta["members"]},
                "rmsle_val": self.meta.get("rmsle_val")}


class BlendModel(mlflow.pyfunc.PythonModel):
    """The MLflow wrapper: artifact "blend" is the model folder above."""

    def load_context(self, context):
        self.forecaster = BlendForecaster(context.artifacts["blend"])

    def predict(self, context, model_input, params=None):
        return self.forecaster.predict(model_input)
