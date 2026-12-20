"""Train the final model (the same steps as pipeline.py run_submission) and save it
as ONE MLflow pyfunc model that keeps the team contract (src/common/contract.py).

    python -m src.fanuel.package_model                 # writes models/fanuel/best (git-ignored)
    python -m src.fanuel.package_model --trees 100     # quick try

Then the shared tool checks the contract and registers it:

    python -m src.common.registry models/fanuel/best --author fanuel --rmsle-val <score> --experiment store-sales-fanuel           # check only
    python -m src.common.registry models/fanuel/best --author fanuel --rmsle-val <score> --experiment store-sales-fanuel --upload  # to DagsHub
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from src.fanuel.data_loader import _REPO_ROOT, TARGET, load_data
from src.fanuel.feature_engineering import add_safe_rolling_features, build_features
from src.fanuel.forecast_model import INPUT_COLUMNS, SERIES, FanuelForecaster, FanuelModel

STAT_COLS = ["recent_mean_4w", "recent_mean_8w", "recent_mean_12w", "recent_mean_dow",
             "log_roll_mean_28", "log_roll_mean_56", "zero_frac_56", "transactions_lag_16"]
# the code the model carries: forecast_model + what it imports (not pipeline.py: it needs seaborn)
CODE_FILES = ["src/__init__.py", "src/common/__init__.py", "src/common/evaluate.py",
              "src/fanuel/__init__.py", "src/fanuel/data_loader.py",
              "src/fanuel/feature_engineering.py", "src/fanuel/forecast_model.py"]


def reference_predictions(model, latest_stats, test, stores, holidays, oil, cats) -> np.ndarray:
    """run_submission()'s own test path, unchanged - to check the saved model gives the same numbers."""
    raw_test = test[["id", "date", "store_nbr", "family", "onpromotion"]].copy()
    raw_test = raw_test.merge(oil.rename(columns={"dcoilwtico": "oil_price"}), on="date", how="left")
    raw_test["oil_price"] = raw_test["oil_price"].ffill().bfill()
    test_target = raw_test.merge(latest_stats, on=["store_nbr", "family"], how="left").fillna(0)
    X_test, _ = build_features(test_target, stores, holidays, train_categories=cats)
    return np.clip(np.expm1(model.predict(X_test)), 0, None)


def oil_by_date(oil: pd.DataFrame, last_day: pd.Timestamp) -> pd.DataFrame:
    """One oil price per calendar day: a missing day takes the last known price.

    Filled by DATE, not by row order: the contract also predicts a few shuffled
    rows, and they must get the same oil price as in the full run.
    """
    s = oil.set_index("date")["dcoilwtico"].sort_index()
    days = pd.date_range(s.index.min(), max(s.index.max(), last_day), freq="D")
    s = s.reindex(days).ffill().bfill()
    out = s.rename("oil_price").rename_axis("date").reset_index()
    out["date"] = out["date"].astype(oil["date"].dtype)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / "models" / "fanuel" / "best")
    parser.add_argument("--trees", type=int, default=1200, help="run_submission uses 1200")
    args = parser.parse_args()
    t0 = time.time()

    # 1. train - the same steps as run_submission()
    train, test, stores, holidays, oil, transactions = load_data()
    train_rolled = add_safe_rolling_features(train, oil, transactions)
    X, cats = build_features(train_rolled, stores, holidays)
    y = np.log1p(train_rolled[TARGET])
    print(f"Training {args.trees} trees on {len(X):,} rows ...")
    model = lgb.LGBMRegressor(n_estimators=args.trees, learning_rate=0.1, num_leaves=68,
                              min_child_samples=50, random_state=42, verbose=-1)
    model.fit(X, y, categorical_feature=["store_nbr", "family"])
    latest_stats = train_rolled.groupby(SERIES).agg(**{c: (c, "last") for c in STAT_COLS}).reset_index()
    reference = reference_predictions(model, latest_stats, test, stores, holidays, oil, cats)

    # 2. save the model folder: booster + the tables predict() needs + the code
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        tmp = Path(tmp)
        pack = tmp / "fanuel"
        pack.mkdir()
        model.booster_.save_model(str(pack / "booster.txt"))
        latest_stats.to_parquet(pack / "latest_stats.parquet", index=False)
        oil_by_date(oil, test["date"].max()).to_parquet(pack / "oil_daily.parquet", index=False)
        stores.to_parquet(pack / "stores.parquet", index=False)
        holidays.to_parquet(pack / "holidays.parquet", index=False)
        (pack / "categories.json").write_text(json.dumps(
            {"store_nbr": [int(c) for c in cats[0].categories], "family": [str(c) for c in cats[1].categories]}))

        code = tmp / "code"
        for rel in CODE_FILES:
            (code / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_REPO_ROOT / rel, code / rel)

        example = pd.read_csv(_REPO_ROOT / "data" / "raw" / "test.csv", usecols=INPUT_COLUMNS, nrows=5)
        signature = mlflow.models.infer_signature(example, FanuelForecaster(pack).predict(example))
        if args.out.exists():
            shutil.rmtree(args.out)
        import pyarrow
        mlflow.pyfunc.save_model(
            path=str(args.out), python_model=FanuelModel(), artifacts={"fanuel": str(pack)},
            code_paths=[str(code / "src")], signature=signature, input_example=example,
            pip_requirements=[f"mlflow=={mlflow.__version__}", f"lightgbm=={lgb.__version__}",
                              f"pandas=={pd.__version__}", f"numpy=={np.__version__}",
                              f"pyarrow=={pyarrow.__version__}"])

    # 3. reload the saved model the way the app does, and compare
    rows = pd.read_csv(_REPO_ROOT / "data" / "raw" / "test.csv", usecols=INPUT_COLUMNS)
    pred = mlflow.pyfunc.load_model(str(args.out)).predict(rows)
    diff = float(np.abs(pred["sales"].to_numpy() - reference).max())
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file()) / 1e6
    print(f"Saved {args.out} ({size:.1f} MB) in {time.time() - t0:.0f}s")
    print(f"Reloaded model vs run_submission path: max difference {diff:.3g} on {len(pred):,} rows")
    print("Next: python -m src.common.registry models/fanuel/best --author fanuel "
          "--rmsle-val <score> --experiment store-sales-fanuel")


if __name__ == "__main__":
    main()
