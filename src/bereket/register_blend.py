"""Save my packaged blend (models/bereket/blend) as my best model - the shared way.

    python -m src.bereket.register_blend            # dry run: contract check + what would be uploaded
    python -m src.bereket.register_blend --upload   # send it to DagsHub

Run src/bereket/package_blend.py first. This calls the same function every
member uses (src/common/registry.save_best): contract check, one run in my
experiment, a new version of the team model with the tags author + rmsle_val.

rmsle_val = the validation score of the same recipe one window earlier
(pipelines/bereket/metrics.json): the packaged model is fitted up to 08-15,
so it cannot be scored on the validation window itself.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.bereket.train import EXPERIMENT, REPO_ROOT, raw_data_md5
from src.common.registry import REGISTERED_MODEL, save_best

METRICS = REPO_ROOT / "pipelines" / "bereket" / "metrics.json"
CHECK = REPO_ROOT / "reports" / "bereket" / "blend_model_check.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models" / "bereket" / "blend")
    parser.add_argument("--name", default=REGISTERED_MODEL, help="registered model name")
    parser.add_argument("--upload", action="store_true", help="really upload (default: dry run)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

    meta = json.loads((args.model_dir / "artifacts" / "blend" / "meta.json").read_text())
    check = json.loads(CHECK.read_text())
    # vs_direct_blend: the saved model reads 600 days of history, training read all of it, so
    # rolling sums round a little differently - a few rows move by ~0.001 sales. More is a bug.
    if (check["vs_direct_blend"]["rmsle_between"] > 1e-4 or check["subset_vs_full"]["max_abs_diff"] != 0
            or check.get("vs_previous_model", {}).get("max_abs_diff", 0) != 0):
        raise SystemExit(f"{CHECK.name}: the package check did not pass - run package_blend.py again")
    if check["num_boost_round_override"] or set(check["members"]) != {m["name"] for m in meta["members"]}:
        raise SystemExit(f"{CHECK.name} is from a smoke test or another model - not uploading that")
    score = json.loads(METRICS.read_text())["rmsle_mean"]
    logging.getLogger("bereket.register_blend").info("vs pipeline submission.csv: %s",
                                                     check["vs_pipeline_submission"])

    save_best(
        args.model_dir, author="bereket", rmsle_val=score, experiment=EXPERIMENT, name=args.name,
        tags={"model": "blend", "mode": "submit",
              "rmsle_val_source": "pipelines/bereket/metrics.json (same recipe, validation window)"},
        params={"history_end": meta["history_end"], "horizons": ",".join(map(str, meta["horizons"])),
                "history_days": meta["history_days"], "raw_data_md5": raw_data_md5(),
                **{f"w_{m['name']}": m["weight"] for m in meta["members"]}},
        upload=args.upload,
    )


if __name__ == "__main__":
    main()
