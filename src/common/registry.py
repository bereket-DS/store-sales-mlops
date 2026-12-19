"""Save a member's best model to DagsHub, find the champion, load it - the same way for all.

Save (each member, after their own experiments):

    from src.common.registry import save_best
    save_best("models/<me>/best", author="<me>", rmsle_val=0.40860,
              experiment="store-sales-<me>", upload=True)

  model_dir = a folder written by mlflow.pyfunc.save_model() whose model keeps
  the contract (src/common/contract.py). rmsle_val = the member's score on the
  frozen validation window 2017-07-31 .. 08-15 with src/common/evaluate.py,
  for the same recipe as the saved model.

  save_best() checks the contract first, then logs one run in the member's
  experiment and registers the folder as a new version of ONE team model,
  store-sales-forecaster, with the version tags author and rmsle_val.
  Without upload=True it only checks and prints (dry run).

Champion: python -m src.common.promote (marks the lowest rmsle_val).
App:      load_champion() downloads the champion and returns it, ready for predict()
          (src/common/api.py does this at startup and on POST /reload).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path

import pandas as pd

from src.common.contract import check_model

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTERED_MODEL = "store-sales-forecaster"     # the team's one model name
CHAMPION = "champion"                           # alias (or version tag, see promote.py)
MEMBERS = ("bereket", "fanuel", "tehreem")
TEST_CSV = REPO_ROOT / "data" / "raw" / "test.csv"

log = logging.getLogger("store_sales.registry")


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def connect() -> None:
    """Read MLFLOW_TRACKING_* from .env (if not already set) and check they are there."""
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
    except ImportError:
        pass
    missing = [k for k in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")
               if not os.getenv(k)]
    if missing:
        raise SystemExit(f"missing in .env: {', '.join(missing)} (DagsHub MLflow settings)")


def save_best(model_dir: str | Path, *, author: str, rmsle_val: float, experiment: str,
              name: str = REGISTERED_MODEL, tags: dict | None = None, params: dict | None = None,
              upload: bool = False):
    """Check the model, then (upload=True) log it and register a new version.

    Returns the new ModelVersion, or None on a dry run.
    """
    import mlflow

    model_dir = Path(model_dir)
    if author not in MEMBERS:
        raise ValueError(f"author must be one of {MEMBERS}, got {author!r}")
    if not 0 < float(rmsle_val) < 5:
        raise ValueError(f"rmsle_val {rmsle_val} does not look like an RMSLE")
    if not (model_dir / "MLmodel").exists():
        raise ValueError(f"{model_dir} is not a saved MLflow model (no MLmodel file)")

    log.info("checking the contract on %s ...", TEST_CSV.relative_to(REPO_ROOT))
    check = check_model(mlflow.pyfunc.load_model(str(model_dir)), pd.read_csv(TEST_CSV))
    size_mb = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()) / 1e6
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    log.info("contract OK: %s", check)
    log.info("would register %s as a new version of %s (author %s, rmsle_val %.5f, %.0f MB)",
             model_dir, name, author, rmsle_val, size_mb)
    if dirty:
        log.warning("uncommitted changes: the git_sha tag will not match the code - commit first")
    if not upload:
        log.info("dry run - nothing uploaded (upload=True to send it to DagsHub)")
        return None

    connect()
    from mlflow import MlflowClient

    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"{author}-best") as run:
        mlflow.set_tags({"author": author, "git_sha": _git("rev-parse", "HEAD"),
                         "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
                         "contract": "id,date,store_nbr,family,onpromotion -> id,sales", **(tags or {})})
        if params:
            mlflow.log_params(params)
        mlflow.log_metric("rmsle_val", float(rmsle_val))
        mlflow.log_dict(check, "contract_check.json")
        mlflow.log_artifacts(str(model_dir), artifact_path="model")
    version = mlflow.register_model(f"runs:/{run.info.run_id}/model", name)
    client = MlflowClient()
    client.set_model_version_tag(name, version.version, "author", author)
    client.set_model_version_tag(name, version.version, "rmsle_val", f"{float(rmsle_val):.5f}")
    log.info("registered %s version %s (run %s)", name, version.version, run.info.run_id)
    return version


def pick_champion(versions) -> object | None:
    """The version with the lowest rmsle_val tag (newest wins a tie); None if no version has one."""
    scored = []
    for v in versions:
        try:
            scored.append((float(v.tags["rmsle_val"]), -int(v.version), v))
        except (KeyError, TypeError, ValueError):
            continue
    return min(scored, key=lambda s: s[:2])[2] if scored else None


def use_packed_code(model_dir: str | Path) -> None:
    """Let Python find the member code packed inside a model, next to the app's own `src`.

    A member's pyfunc model carries its code in <model>/code/src/<member>/... MLflow puts
    <model>/code on sys.path, but the app's own `src` package (src/common) is already
    imported, and Python then looks for src.<member> only in the app's src folder. Adding
    the model's code/src to the package path fixes that. The app's own files win where
    both have one (src/common/evaluate.py), so shared code always comes from the app.
    """
    import src

    packed = Path(model_dir) / "code" / "src"
    if packed.is_dir() and str(packed) not in src.__path__:
        src.__path__.append(str(packed))


def load_model(uri: str):
    """Load a pyfunc model from a local folder or an MLflow URI (models:/..., runs:/...)."""
    import mlflow

    remote = uri.startswith(("models:/", "runs:/")) or "://" in uri
    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri)) if remote else Path(uri)
    use_packed_code(local)
    return mlflow.pyfunc.load_model(str(local))


def champion_uri(name: str = REGISTERED_MODEL) -> tuple[str, object]:
    """(model URI, ModelVersion) of the current champion: the alias, else the version tag."""
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    try:
        return f"models:/{name}@{CHAMPION}", client.get_model_version_by_alias(name, CHAMPION)
    except MlflowException:
        tagged = [v for v in client.search_model_versions(f"name='{name}'")
                  if v.tags.get(CHAMPION) == "true"]
        if not tagged:
            raise LookupError(f"{name} has no champion yet - run python -m src.common.promote --apply")
        v = max(tagged, key=lambda v: int(v.version))
        return f"models:/{name}/{v.version}", v


def load_champion(name: str = REGISTERED_MODEL):
    """Download the champion; returns (pyfunc model, info dict for /health)."""
    connect()
    uri, v = champion_uri(name)
    log.info("loading champion %s (version %s, author %s, rmsle_val %s)", uri, v.version,
             v.tags.get("author"), v.tags.get("rmsle_val"))
    info = {"name": name, "version": v.version, "author": v.tags.get("author"),
            "rmsle_val": v.tags.get("rmsle_val"), "uri": uri}
    return load_model(uri), info


def main() -> None:
    """python -m src.common.registry MODEL_DIR --author X --rmsle-val Y --experiment Z [--upload]"""
    import argparse

    parser = argparse.ArgumentParser(description="Check a saved model and register it (dry run by default)")
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--author", required=True, choices=MEMBERS)
    parser.add_argument("--rmsle-val", type=float, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    tags = dict(t.split("=", 1) for t in args.tag)
    version = save_best(args.model_dir, author=args.author, rmsle_val=args.rmsle_val,
                        experiment=args.experiment, tags=tags, upload=args.upload)
    if version is not None:
        print(json.dumps({"name": version.name, "version": version.version}))


if __name__ == "__main__":
    main()
