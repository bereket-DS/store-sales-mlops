"""The model contract: one input and one output for every member's model.

Any model that passes check_model() can be served by the team's one app,
whoever built it and however it works inside.

    Input   DataFrame with the columns of Kaggle test.csv:
            id, date, store_nbr, family, onpromotion   (date as 'YYYY-MM-DD')
    Output  DataFrame with exactly the columns id, sales:
            one row per input row, in the same order, sales >= 0, no missing values

Each member puts their own feature code INSIDE their model (an MLflow
pyfunc), so the app only ever sends test rows. Example: src/bereket/blend_model.py.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

INPUT_COLUMNS = ["id", "date", "store_nbr", "family", "onpromotion"]
OUTPUT_COLUMNS = ["id", "sales"]


class ContractError(ValueError):
    """The model does not keep the contract; the message says what is wrong."""


def check_output(out, ids: np.ndarray, what: str = "output") -> np.ndarray:
    """Check one predict() result against the input ids; return the sales."""
    if not isinstance(out, pd.DataFrame):
        raise ContractError(f"{what}: predict() must return a DataFrame, got {type(out).__name__}")
    if list(out.columns) != OUTPUT_COLUMNS:
        raise ContractError(f"{what}: columns must be exactly {OUTPUT_COLUMNS}, got {list(out.columns)}")
    if len(out) != len(ids):
        raise ContractError(f"{what}: {len(out)} rows for {len(ids)} input rows")
    if not np.array_equal(out["id"].to_numpy(), ids):
        raise ContractError(f"{what}: ids must be the input ids, in the input order")
    sales = pd.to_numeric(out["sales"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(sales).all():
        raise ContractError(f"{what}: sales has missing or infinite values")
    if (sales < 0).any():
        raise ContractError(f"{what}: sales has negative values")
    return sales


def check_model(model, test: pd.DataFrame, sample_rows: int = 500, seed: int = 0) -> dict:
    """Predict all of `test` and a random part of it; raise ContractError on any problem.

    The part must get the same numbers as the full run: the app may ask for a
    single store or a few days, and the answer must not depend on that.
    """
    missing = [c for c in INPUT_COLUMNS if c not in test.columns]
    if missing:
        raise ContractError(f"test rows are missing columns {missing}")
    ids = test["id"].to_numpy()

    start = time.perf_counter()
    sales = check_output(model.predict(test[INPUT_COLUMNS]), ids, "full test")
    seconds = time.perf_counter() - start

    part = test.sample(min(sample_rows, len(test)), random_state=seed)
    part_sales = check_output(model.predict(part[INPUT_COLUMNS]), part["id"].to_numpy(), "part of test")
    full_sales = pd.Series(sales, index=ids).reindex(part["id"]).to_numpy()
    if not np.allclose(part_sales, full_sales, rtol=1e-6, atol=1e-9):
        worst = float(np.max(np.abs(part_sales - full_sales)))
        raise ContractError(f"{len(part)} rows predicted alone differ from the full run (max {worst:.4g})")
    return {"rows": len(test), "predict_seconds": round(seconds, 1), "part_rows": len(part),
            "mean_sales": round(float(sales.mean()), 3)}
