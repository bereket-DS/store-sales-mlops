# bereket - pipeline

One command rebuilds my best Kaggle submission (**0.38426**) from the raw data,
and scores the same blend on the validation window.

```bash
source .venv/bin/activate
pip install -r docker/bereket/requirements.txt
dvc pull data/raw.dvc                          # raw Kaggle CSVs from DagsHub
dvc repro pipelines/bereket/dvc.yaml           # ~2-2.5 h the first time
dvc metrics show                               # validation RMSLE of the blend
```

## Stages

```
data/raw ── prepare ─┬─ validate@<member> x6 ── blend_validate ── pipelines/bereket/metrics.json
                     └─ submit@<member>   x6 ── blend_submit   ── reports/bereket/submission.csv
```

| stage | what it does | output |
|---|---|---|
| `prepare` | joins the raw CSVs (stores, oil, holidays, transactions) | `data/processed/bereket/{train,test}.parquet` |
| `validate@<member>` | one model on the validation window 2017-07-31 .. 08-15 (tuned on 07-15 .. 07-30) | `data/processed/bereket/preds/valid/<member>.parquet` |
| `blend_validate` | weighted blend in log space, scored with RMSLE | `pipelines/bereket/metrics.json` |
| `submit@<member>` | the same model one window later: refit up to 08-15, predict the test window 08-16 .. 08-31 | `data/processed/bereket/preds/submit/<member>.{parquet,csv}` |
| `blend_submit` | the same blend on the test window | `reports/bereket/submission.csv` (upload to Kaggle) |

The six members (`params.yaml`): LightGBM with seeds 42 / 7 / 2026, a "short"
LightGBM (no long lags), a "long" one (no short lags), and ETS. The LightGBMs
are horizon models (one per 4 forecast days), learning rate 0.02, data from 2014.
Weights: LightGBM 80 %, ETS 20 %.

## Changing something

All settings are in `params.yaml`. Change a value, then `dvc repro` reruns
only the stages that use it:

```bash
dvc params diff          # what changed since the last commit
dvc repro pipelines/bereket/dvc.yaml
dvc metrics diff         # new score vs the last commit
```

- Change a weight → only the two blend stages rerun (seconds).
- Change one member (e.g. its seed) → only that member's two runs + the blends.
- Change `train` settings or the code → everything reruns.

## Notes

- Model runs use `--no-mlflow`: a pipeline run logs nothing to DagsHub.
  For an MLflow run use `train.py` directly (commands at the top of `src/bereket/train.py`).
- `metrics.json` is committed to git (`cache: false`), so the score is visible on
  GitHub and `dvc metrics diff` can compare commits. Everything else is in the DVC cache.
- The 4-window backtest (`train.py --backtest 4`, mean 0.37872 for this blend)
  is not part of the pipeline: it would take ~8 h.
