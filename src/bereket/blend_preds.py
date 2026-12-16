"""Blend predictions saved by `train.py --save-preds`, in log space.

Each argument is PATH:WEIGHT. Weights are relative (divided by their sum).
- Validation / backtest files: prints the blend's RMSLE per window + mean
  (--metrics FILE also writes them as JSON, for `dvc metrics show`).
- Submit files (`--submit`): writes reports/bereket/submission_<name>.csv
  (or the --out path).

Best Kaggle result so far (0.38426, backtest 0.37872): 3 LightGBM seeds,
a "short" LightGBM (no long lags) and a "long" one (no short lags) in equal
shares (seeds averaged first) = 80%, plus 20% ETS:

    python -m src.bereket.blend_preds --name lagwin \
        seed42.parquet:1 seed7.parquet:1 seed2026.parquet:1 \
        short.parquet:3 long.parquet:3 ets.parquet:2.25

See the train.py docstring for the commands that make those files.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.bereket.train import REPORTS_DIR, write_submission
from src.common.evaluate import rmsle

log = logging.getLogger("bereket.blend_preds")
KEY = ["window", "part", "date", "store_nbr", "family"]


def path_weight(arg: str) -> tuple[Path, float]:
    path, _, weight = arg.rpartition(":")
    return Path(path), float(weight)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("preds", nargs="+", type=path_weight, metavar="PATH:WEIGHT")
    parser.add_argument("--name", default="blend_preds", help="submission file suffix")
    parser.add_argument("--out", type=Path, help="submit: CSV path (default reports/bereket/submission_<name>.csv)")
    parser.add_argument("--metrics", type=Path, help="scored files: also write the RMSLEs to this JSON file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

    weights = np.array([w for _, w in args.preds])
    if (weights < 0).any() or weights.sum() <= 0:
        raise SystemExit("weights must be >= 0 and not all 0")
    weights = weights / weights.sum()

    frames = [pd.read_parquet(p).set_index(KEY).sort_index() for p, _ in args.preds]
    base = frames[0]
    for (p, _), w, f in zip(args.preds, weights, frames):
        if not f.index.equals(base.index):
            raise SystemExit(f"{p}: rows differ from {args.preds[0][0]} (same mode and windows?)")
        log.info("%-40s weight %.4f", p.name, w)
    log_pred = sum(w * np.log1p(np.clip(f["pred"].to_numpy(), 0, None)) for w, f in zip(weights, frames))
    pred = np.expm1(log_pred)

    target = (base.index.get_level_values("part") == "target")
    sales = base["sales"].to_numpy()
    if np.isnan(sales[target]).all():  # submit mode: test window has no sales
        test = base.loc[target].reset_index()
        path = write_submission(test, pred[target], args.out or REPORTS_DIR / f"submission_{args.name}.csv")
        log.info("submission written: %s", path)
        return

    windows = base.index.get_level_values("window")
    inner = base.index.get_level_values("part") == "inner"
    names = sorted(set(windows[target]))
    scores = [rmsle(sales[target & (windows == w)], pred[target & (windows == w)]) for w in names]
    log.info("RMSLE per window: %s", ", ".join(f"{s:.5f}" for s in scores))
    log.info("mean RMSLE over %d windows: %.5f", len(scores), np.mean(scores))
    if args.metrics:
        metrics = {f"rmsle_{w}": round(s, 5) for w, s in zip(names, scores)}
        metrics["rmsle_mean"] = round(float(np.mean(scores)), 5)
        metrics["rmsle_inner"] = round(rmsle(sales[inner], pred[inner]), 5)
        metrics["weights"] = {p.stem: round(float(w), 4) for (p, _), w in zip(args.preds, weights)}
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(metrics, indent=2) + "\n")
        log.info("metrics written: %s", args.metrics)


if __name__ == "__main__":
    main()
