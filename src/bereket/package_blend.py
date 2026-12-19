"""Package my 6-model blend as one MLflow pyfunc model (src/bereket/blend_model.py).

The DVC pipeline only keeps predictions, not the trained models. This script
trains the same members again - same settings (pipelines/bereket/params.yaml),
same submit window (fit up to 2017-08-15, predict 08-16 .. 08-31) - keeps the
trained boosters, and saves a model folder that predicts from raw test rows.

    python -m src.bereket.package_blend                     # all 6 members, about 1 h
    python -m src.bereket.package_blend --num-boost-round 30 --members seed42,ets   # smoke test, minutes
    python -m src.bereket.package_blend --repack            # no training: re-save the model folder
                                                           # with the current code, boosters gzipped

Then it loads the saved model back with mlflow.pyfunc.load_model, predicts all
of data/raw/test.csv, and checks:
  1. equal to this run's members blended directly (the wrapper adds no error)
  2. a random subset gives the same numbers as the full test set
  3. how close it is to reports/bereket/submission.csv (the pipeline, Kaggle 0.38426)
The results go to reports/bereket/blend_model_check.json.

Nothing is logged or registered on DagsHub here.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.bereket import train as tr
from src.bereket.blend_model import CONTRACT_COLUMNS, ROW_KEY, BlendForecaster, BlendModel, blend_log
from src.bereket.features import build_features, load_prepared
from src.common.evaluate import HORIZON_DAYS, rmsle

REPO_ROOT = tr.REPO_ROOT
PARAMS = REPO_ROOT / "pipelines" / "bereket" / "params.yaml"
HISTORY_DAYS = 600          # kept for prediction: lag 364 + the longest window, with room to spare
CODE_FILES = ["src/__init__.py", "src/common/__init__.py", "src/common/evaluate.py", "src/common/contract.py",
              "src/bereket/__init__.py", "src/bereket/features.py", "src/bereket/blend_model.py"]

CHECK = REPO_ROOT / "reports" / "bereket" / "blend_model_check.json"

log = logging.getLogger("bereket.package_blend")


def member_args(train_cfg: dict, member: dict, num_boost_round: int | None) -> argparse.Namespace:
    """The options train.py gets from dvc.yaml for one member (other options at train.py defaults)."""
    return argparse.Namespace(
        model=member["model"],
        train_start=pd.Timestamp(train_cfg["train_start"]),
        horizons=[int(h) for h in str(train_cfg["horizons"]).split(",")],
        learning_rate=float(train_cfg["learning_rate"]),
        num_boost_round=num_boost_round or int(train_cfg["num_boost_round"]),
        num_leaves=tr.LGBM_PARAMS["num_leaves"], early_stopping=100, no_refit=False,
        lgbm=[("seed", int(member["seed"]))], zero_days=56,
        ets_days=728, ets_trend="add",
    )


@contextmanager
def keep_models(name: str):
    """Collect the final model of every MODELS[name] call made inside run_window."""
    original, kept = tr.MODELS[name], []

    def wrapper(*args):
        out = original(*args)
        kept.append(out[4])
        return out

    tr.MODELS[name] = wrapper
    try:
        yield kept
    finally:
        tr.MODELS[name] = original


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    return {"rmsle_between": round(float(rmsle(a, b)), 8),
            "max_abs_diff": round(float(np.max(np.abs(a - b))), 6)}


def save_booster(booster, path: Path) -> None:
    """gzip text: about 2.6x smaller than the plain .txt, read back by blend_model.load_booster."""
    with gzip.open(path, "wt", compresslevel=6) as f:
        f.write(booster.model_to_string())


def train_members(args, cfg: dict, members: dict, raw: pd.DataFrame, blend_dir: Path) -> tuple[dict, list]:
    """Train every member on the submit window, write its part of the model folder."""
    horizons = [int(h) for h in str(cfg["train"]["horizons"]).split(",")]
    frames = [(L, *build_features(raw.copy(), min_lag=L)) for L in horizons]
    (blend_dir / "lgbm").mkdir(parents=True)
    meta_members, member_preds, res = [], {}, None
    for name, member in members.items():
        margs = member_args(cfg["train"], member, args.num_boost_round)
        drop = member["drop"]
        mframes = [(L, df, [f for f in feats if not (drop and re.fullmatch(drop, f))])
                   for L, df, feats in frames]
        if member["model"] == "ets":
            mframes = mframes[-1:]          # ETS ignores features: one window run is enough
        log.info("member %s: training (%s)", name, member)
        with keep_models(member["model"]) as kept:
            res = tr.run_window(mframes, margs, HORIZON_DAYS)
        entry = {"name": name, "model": member["model"], "weight": float(member["weight"]),
                 "seed": int(member["seed"]), "drop": drop, "features": {}}
        if member["model"] == "lgbm":
            (blend_dir / "lgbm" / name).mkdir()
            for (L, _, feats), booster in zip(mframes, kept, strict=True):
                save_booster(booster, blend_dir / "lgbm" / name / f"L{L}.txt.gz")
                entry["features"][str(L)] = feats
        else:
            ets = res["target"][ROW_KEY].assign(pred=res["pred"])
            ets.to_parquet(blend_dir / "ets.parquet", index=False)
        target_ids = res["target"]["id"].astype("int64").to_numpy()
        member_preds[name] = pd.Series(res["pred"], index=target_ids)
        pipeline = pd.read_parquet(args.processed_dir / "preds" / "submit" / f"{name}.parquet")
        pipeline = pipeline.loc[pipeline["part"] == "target"]
        pipeline = pipeline.set_index(pipeline["id"].astype("int64"))["pred"]
        entry["vs_pipeline"] = compare(member_preds[name].to_numpy(), pipeline.reindex(target_ids).to_numpy())
        log.info("member %s vs pipeline preds: %s", name, entry["vs_pipeline"])
        meta_members.append(entry)

    train_rows = res["train"]           # the same rows for every member
    history_end = train_rows["date"].max()
    tr.zero_series(train_rows, 56).to_parquet(blend_dir / "zeros.parquet", index=False)
    cut = history_end - pd.Timedelta(days=HISTORY_DAYS - 1)
    raw.loc[raw["date"].between(cut, history_end)].to_parquet(blend_dir / "history.parquet", index=False)
    raw.loc[raw["date"] > history_end].to_parquet(blend_dir / "future.parquet", index=False)
    meta = {"name": "store-sales-bereket-blend", "history_end": history_end.date().isoformat(),
            "horizons": horizons, "history_days": HISTORY_DAYS, "members": meta_members,
            "contract": {"input": CONTRACT_COLUMNS, "output": ["id", "sales"]}}
    (blend_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    if "ets" in members and not (blend_dir / "ets.parquet").exists():
        raise AssertionError("ets member did not write its forecast")
    if "ets" not in members:
        pd.DataFrame(columns=[*ROW_KEY, "pred"]).to_parquet(blend_dir / "ets.parquet", index=False)
    return member_preds, meta_members


def save_pyfunc(blend_dir: Path, out: Path, test: pd.DataFrame, tmp: Path) -> None:
    """The model folder + my code as one MLflow pyfunc model at `out` (replaced)."""
    import lightgbm
    import mlflow
    import pyarrow
    from mlflow.models import infer_signature

    code_dir = tmp / "code"
    for rel in CODE_FILES:
        (code_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, code_dir / rel)
    example = test.head(5)[CONTRACT_COLUMNS]
    signature = infer_signature(example, BlendForecaster(blend_dir).predict(example))
    if out.exists():
        shutil.rmtree(out)        # this script's own output folder
    mlflow.pyfunc.save_model(
        path=str(out), python_model=BlendModel(), artifacts={"blend": str(blend_dir)},
        code_paths=[str(code_dir / "src")], signature=signature, input_example=example,
        pip_requirements=[f"mlflow=={mlflow.__version__}", f"lightgbm=={lightgbm.__version__}",
                          f"pandas=={pd.__version__}", f"numpy=={np.__version__}",
                          f"pyarrow=={pyarrow.__version__}"],
    )
    log.info("model saved: %s", out)


def predict_saved(out: Path, test: pd.DataFrame) -> tuple[np.ndarray, float, object]:
    import mlflow

    model = mlflow.pyfunc.load_model(str(out))
    t0 = time.perf_counter()
    pred = model.predict(test[CONTRACT_COLUMNS])
    seconds = time.perf_counter() - t0
    if not (pred["id"].to_numpy() == test["id"].to_numpy()).all():
        raise AssertionError("output ids are not in input order")
    return pred["sales"].to_numpy(), seconds, model


def final_check(out: Path, test: pd.DataFrame, reference: dict[str, np.ndarray], keep: dict) -> None:
    """Reload the saved model, predict all of test.csv, compare, write blend_model_check.json."""
    ids = test["id"].to_numpy()
    sales, seconds, model = predict_saved(out, test)
    sample = test.sample(500, random_state=0)
    part = model.predict(sample[CONTRACT_COLUMNS])
    full = pd.Series(sales, index=ids).reindex(part["id"]).to_numpy()
    submission = pd.read_csv(REPO_ROOT / "reports" / "bereket" / "submission.csv").set_index("id")["sales"]
    size_mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    check = {**keep, "predict_seconds_full_test": round(seconds, 1), "model_size_mb": round(size_mb, 1),
             **{key: compare(sales, ref) for key, ref in reference.items()},
             "subset_vs_full": compare(part["sales"].to_numpy(), full),
             "vs_pipeline_submission": compare(sales, submission.reindex(ids).to_numpy())}
    CHECK.write_text(json.dumps(check, indent=2))
    log.info("check: %s", json.dumps(check, indent=2))


def repack(args, test: pd.DataFrame) -> None:
    """Re-save an existing model folder with the current code and gzipped boosters - no training.

    The new folder must predict exactly what the old one did."""
    previous = json.loads(CHECK.read_text())
    old_sales, _, _ = predict_saved(args.out, test)
    with tempfile.TemporaryDirectory() as tmp:
        blend_dir = Path(tmp) / "blend"
        shutil.copytree(args.out / "artifacts" / "blend", blend_dir)
        for txt in sorted(blend_dir.glob("lgbm/*/L*.txt")):
            import lightgbm as lgb
            save_booster(lgb.Booster(model_file=str(txt)), txt.with_suffix(".txt.gz"))
            txt.unlink()
            log.info("gzipped %s", txt.relative_to(blend_dir))
        save_pyfunc(blend_dir, args.out, test, Path(tmp))
    keep = {k: previous[k] for k in ("members", "num_boost_round_override", "vs_direct_blend",
                                      "members_vs_pipeline") if k in previous}
    final_check(args.out, test, {"vs_previous_model": old_sales}, {**keep, "repacked": True})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "models" / "bereket" / "blend")
    parser.add_argument("--members", type=lambda s: s.split(","), help="subset of params.yaml members")
    parser.add_argument("--num-boost-round", type=int, help="override (smoke test only)")
    parser.add_argument("--processed-dir", type=Path, default=REPO_ROOT / "data" / "processed" / "bereket")
    parser.add_argument("--repack", action="store_true",
                        help="no training: re-save --out with the current code, boosters gzipped")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    start = time.perf_counter()
    test = pd.read_csv(REPO_ROOT / "data" / "raw" / "test.csv")       # dates stay strings
    if args.repack:
        repack(args, test)
        return

    cfg = yaml.safe_load(PARAMS.read_text())
    members = {k: v for k, v in cfg["members"].items() if not args.members or k in args.members}
    if args.members and set(args.members) - set(members):
        raise SystemExit(f"unknown members: {set(args.members) - set(members)}")
    raw = load_prepared(args.processed_dir)
    with tempfile.TemporaryDirectory() as tmp:
        blend_dir = Path(tmp) / "blend"
        member_preds, meta_members = train_members(args, cfg, members, raw, blend_dir)
        save_pyfunc(blend_dir, args.out, test, Path(tmp))
    # direct blend of this run's members = what the saved model must reproduce
    ids = test["id"].to_numpy()
    direct = blend_log([member_preds[n].reindex(ids).to_numpy() for n in members],
                       [m["weight"] for m in members.values()])
    keep = {"members": list(members), "num_boost_round_override": args.num_boost_round,
            "members_vs_pipeline": {m["name"]: m["vs_pipeline"] for m in meta_members}}
    final_check(args.out, test, {"vs_direct_blend": direct}, keep)
    log.info("done in %.1f min", (time.perf_counter() - start) / 60)


if __name__ == "__main__":
    main()
