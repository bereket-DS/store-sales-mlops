# bereket - docker

| File | What |
|---|---|
| `requirements.txt` | everything `src/bereket` needs to run my experiments and package my model (LightGBM, statsmodels, MLflow, DVC ...) |

Serving is not here: the team's one app (`src/common/api.py`) serves whichever model is the
champion in the DagsHub registry. Its image, compose file and monitoring are shared:
see [`docker/common/README.md`](../common/README.md).
