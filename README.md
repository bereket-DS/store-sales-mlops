# Store Sales - Time Series Forecasting (MLOps practical)

Three-member project on the Kaggle competition
[Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting):
daily sales for 33 product families across 54 Ecuadorian stores, scored with
**RMSLE** over a 16-day horizon (2017-08-16 .. 2017-08-31).

Members: **Bereket**, **Fanuel**, **Tehreem**.

---

## What is shared, and what is not

**Shared - one solution, built from everyone's experiments:**

1. `data/raw/` - the competition data, tracked once with DVC. Everyone pulls
   identical bytes; nobody re-downloads from Kaggle.
2. `src/common/evaluate.py` - the frozen evaluation contract (split + RMSLE).
3. **The model contract and registry** - every member's best model takes test rows and
   returns `id, sales` (`src/common/contract.py`), and is saved the same way to ONE
   DagsHub model, `store-sales-forecaster` (`src/common/registry.py`). The version with
   the lowest validation RMSLE is the champion (`src/common/promote.py`).
4. **One app** - `src/common/api.py` serves the champion (plus a Redis job queue,
   `src/common/jobs.py`), with one monitoring stack: `docker/common/`, `monitoring/common/`,
   `src/common/observability.py`. See [docker/common/README.md](docker/common/README.md).

**Not shared - each member's experiments.** Each member writes their own data
preparation, features, model and DVC pipeline in their own folders, however they like,
and wraps their best model so it keeps the contract (example: `src/bereket/blend_model.py`).

```
each member: own experiments -> best model -> python -m src.common.registry ... --upload
anyone:      python -m src.common.promote --apply      (lowest rmsle_val = champion)
the app:     POST /reload                              (serves the new champion)
```

```
data/raw/                   <- shared. DVC-tracked once.
src/common/                 <- shared. evaluate, contract, registry, promote, the app, observability.
docker/common/              <- shared. the app image + one compose file (app, queue, monitoring).
monitoring/common/          <- shared. Prometheus, alerts, Grafana dashboard, Alloy.

src/<member>/               <- your experiments + your model wrapper
pipelines/<member>/         <- your dvc.yaml + params.yaml
docker/<member>/            <- your training environment (requirements.txt, an optional Dockerfile)
monitoring/<member>/        <- your drift reports or other analysis
data/processed/<member>/     models/<member>/     reports/<member>/
notebooks/<member>/
```

The empty folders are tracked with `.gitkeep`, so the layout is in the repo
from the first clone and nobody has to guess where things go.

## The one rule that matters

`src/common/evaluate.py` fixes the metric and the split:

```
train  <= 2017-07-30
valid     2017-07-31 .. 2017-08-15   (16 days, mirrors the real test window)
test      2017-08-16 .. 2017-08-31
```

Three different data pipelines only produce **comparable** scores while the
RMSLE function and the validation window are identical for everyone. Import
them, do not reimplement them:

```python
from src.common.evaluate import rmsle, split_train_valid, check_lags

train, valid = split_train_valid(prepared)     # your prepared data
score = rmsle(valid["sales"], predictions)
```

All three members are CODEOWNERS of that file, so GitHub asks all three to
review any PR that touches it. GitHub does not *enforce* that approval (see
[Branch protection](#branch-protection-on-main)) - it is a team agreement:
**do not merge a change to `src/common/` until all three have agreed.** Treat
it as frozen after week one. `pytest` covers it.

`check_lags()` is there because a lag shorter than 16 days is the easiest way
to cheat yourself on this competition: it uses data that will not exist at
prediction time, so validation looks great and the leaderboard does not.

---

## Setup

### Once, by one member

```bash
git clone https://github.com/<ORG>/<REPO>.git && cd <REPO>

dvc init
bash scripts/setup_dvc_remote.sh <DAGSHUB_OWNER> <REPO>

bash scripts/download_data.sh
dvc add data/raw
git add data/raw.dvc data/.gitignore .dvc && git commit -m "track raw competition data"
dvc push && git push
```

On DagsHub: **Create -> New Repository -> Connect a repository**, point it at
the GitHub repo. The green **Remote** button shows the exact snippets for
your repo.

> Make the repo **public**. DagsHub's free plan limits collaborators on
> private projects, which is awkward for three people, and the competition
> data is public anyway. Check the course does not require otherwise.

### Once, by each member

```bash
git clone https://github.com/<ORG>/<REPO>.git && cd <REPO>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# then install whatever YOUR approach needs: lightgbm, statsmodels, torch, ...

cp .env.example .env     # then fill in YOUR OWN DagsHub username + token

# The remote URL is already in .dvc/config (committed, same for everyone).
# Add only your own credentials - they go to .dvc/config.local (gitignored):
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <your-dagshub-username>
dvc remote modify origin --local password <your-dagshub-token>

dvc pull        # identical raw data, no Kaggle account needed
dvc install     # git hook: auto `dvc checkout` when you switch branches
pytest          # the shared contract should be green before you start
```

`dvc install` is worth it. Switching branches changes `dvc.lock` but not the
files on disk; forget `dvc checkout` once and you train on stale data.

Use **your own** DagsHub token, never a teammate's - it is how DagsHub knows
who pushed data and logged runs. The repo owner must first add you as a
collaborator on DagsHub (Settings -> Collaborators, write access).

> `scripts/setup_dvc_remote.sh` was written for DagsHub's S3-style remote;
> this repo uses the HTTPS remote, so use the three `dvc remote modify`
> commands above instead.

### Fill in

- `.github/CODEOWNERS` - the three GitHub handles
- `.env.example` - `<DAGSHUB_OWNER>`, `<REPO>`

---

## Daily workflow

```bash
git checkout main && git pull
git checkout -b exp/<you>/<what-you-are-trying>

# work in your own folders
dvc repro pipelines/<you>/dvc.yaml
dvc push

git add -A && git commit -m "exp: ..., RMSLE 0.4xx"
git push -u origin exp/<you>/<what>
gh pr create --base main      # or open the PR on GitHub
# merge it yourself when ready: "Create a merge commit"
```

Everyone works at their own pace - nobody waits for anybody. `main` simply
collects each experiment as its PR is merged. Before starting a new branch,
`git checkout main && git pull` to pick up whatever the others merged so far.
Because everyone stays in their own folders, a branch being behind `main` is
harmless.

### Branch protection on `main`

| Setting | Value | Why |
|---|---|---|
| Pull request required | yes | every change to `main` is a PR - one PR per experiment, a clear record |
| Required approvals | **0** | work is independent; merge your own PR without waiting |
| Force push to `main` | blocked | nobody can rewrite shared history |
| Delete `main` | blocked | no accidents |
| Applies to admins | yes | same rules for everyone |
| Squash merge | disabled (repo setting) | keeps each commit's author |

So `git push` straight to `main` is rejected - push your branch and open a PR.
Reviews are welcome but optional: comment on a teammate's PR if you spot
something (a lag < 16 days, not using the shared `rmsle`, a token in the code).

### Rules

1. **Only touch your own folders.** Changes to `src/common/`, `docker/common/`
   and `monitoring/common/` are merged only after all three agree (team
   agreement - not enforced by GitHub).
2. **One `dvc.yaml` per member**, in your own `pipelines/<you>/`. Separate
   files mean separate `dvc.lock` files, which is why three people can commit
   to `main` without merge conflicts. Never put one at the repo root.
3. **Branch per experiment**, 1-4 days, then merge - including experiments
   that made things worse. A recorded failure is report material.
4. **Never squash-merge.** It collapses your commits into one authored by
   whoever merged, which erases individual attribution. It is already
   turned off in Settings -> General -> Pull Requests; use
   **Create a merge commit**.
5. **Never hand-edit `dvc.lock`.** On a conflict, take `main`'s version and
   re-run `dvc repro`.
6. Check `git config user.email` matches your GitHub account before your first
   commit, or your commits will not link to your profile.

---

## Processed data

`dvc push` sends your processed data to the shared remote, but a bare
`dvc pull` resolves against **your** `dvc.lock`, so you only get your own:

```bash
dvc pull                                      # raw + your own
dvc pull data/processed/fanuel/train.parquet  # only if you want it
```

Shared storage, separate data. Worth pushing: your teacher reproduces from
it, a final ensemble needs all three, and it makes "why do our scores differ"
answerable in a minute.

Keep lag and rolling features **in memory** in your training script rather
than writing them to disk. Persisting a wide feature matrix on every
parameter change is what fills a storage quota.

---

## MLflow

Each member logs to their own experiment - `store-sales-<member>` - so your
runs page is unambiguously yours. Tag runs with your name and the git SHA so
a number can always be traced back to a commit:

```python
mlflow.set_experiment("store-sales-bereket")
with mlflow.start_run(run_name="lgbm-lag28"):
    mlflow.set_tag("author", "bereket")
    mlflow.log_metric("rmsle_val", score)
```

Keeping the `author` tag means the three experiments can still be pulled into
one table for the final report:

```python
mlflow.search_runs(
    experiment_names=["store-sales-bereket", "store-sales-fanuel", "store-sales-tehreem"],
    order_by=["metrics.rmsle_val ASC"],
)
```

---

## Final checklist

- [ ] `main` has all three members' work and reproduces (`dvc repro --all-pipelines`)
- [ ] `dvc dag` shows three independent branches off shared `data/raw`
- [ ] Three MLflow experiments, each with its owner's runs
- [ ] Commit history shows sustained individual work from all three
- [ ] Each member's Docker stack starts with one command
- [ ] Each member's monitoring and drift report done
- [ ] Kaggle submission made; leaderboard score recorded honestly
- [ ] Report compares the three approaches on the frozen validation split
