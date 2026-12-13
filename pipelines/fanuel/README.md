# ML Pipeline Documentation

This directory contains the **Data Version Control (DVC)** pipeline for Fanuel's Store Sales forecasting model. It defines the exact sequence of stages required to reproduce the data preparation, feature engineering, model training, and submission generation.

The pipeline strictly adheres to the team's **Frozen Contract** (`src/common/evaluate.py`), ensuring no data leakage and guaranteeing reproducible evaluation metrics.

---

## 🛠️ Prerequisites

Before running the pipeline, ensure your virtual environment is activated and dependencies are installed. Run these from the repository root:

```bash
# Activate the environment (Windows)
source .venv/Scripts/activate

# Install required dependencies
pip install -r requirements.txt
```
## 🏃‍♂️ Running the Full Workflow

To execute the entire pipeline from start to finish, run:
```bash
dvc repro pipelines/fanuel/dvc.yaml
```
## Pipeline Stages

The dvc.yaml file defines two primary stages:

1. validate:

* Trains the LightGBM model on the frozen split (TRAIN_END to VALID_START).
* Uses early stopping based on validation RMSE.
* Logs parameters, metrics, and the model to MLflow.
* Outputs data/processed/fanuel/valid_predictions.parquet and saves feature importance plots to monitoring/fanuel/.

2. submit:

* Retrains the final LightGBM model on all available data (up to 2017-08-15).
* Generates the 16-day test forecast.
* Outputs the final data/processed/fanuel/submission.csv.
* Saves the trained model as models/fanuel/lgbm_model.pkl.

To run only a specific stage (e.g., validation):
```bash
dvc repro pipelines/fanuel/dvc.yaml:validate
```
## 🧠 Feature Engineering & Model Architecture

The underlying Python code lives in src/fanuel/. The pipeline is built around these key strategies:

* **Zero-Leakage Constraints:** All rolling statistics are shifted by exactly 16 days (HORIZON_DAYS).

* **Advanced Features:** Includes log-rolling means, 56-day zero fractions, lagged transactions, and daily oil prices.

* **Model:** LightGBM Regressor using a log1p target transformation.
---
## 📊 Results & MLflow Tracking

The pipeline uses the shared **DagsHub MLflow** server to track experiments.

* **Experiment Name:** store-sales-fanuel

* **DagsHub Link:** https://dagshub.com/bereketweld87/store-sales-mlops.mlflow/

The best recorded validation RMSLE is 0.40859.

## Manual Python Execution
If we need to debug the pipeline stage by stage, you can run the underlying Python module directly:
```bash
# Run validation and log to MLflow
python -m src.fanuel.pipeline

# Generate the final Kaggle submission file
python -m src.fanuel.pipeline --submit
```
---
## 📁 Generated Artifacts

After running the pipeline, you will find the following outputs:
* `data/processed/fanuel/submission.csv`: The final file ready to upload to Kaggle.
* `models/fanuel/lgbm_model.pkl`: The serialized model used by the FastAPI Docker container.
* `monitoring/fanuel/`: Contains generated plots (EDA, Feature Importance, Submission Distribution).
---
## 🐳 Docker & Monitoring Stack
Once the pipeline has generated the `.pkl` model and submission, you can spin up the full observability stack (FastAPI, Prometheus, Grafana, Loki):
```bash
docker compose -f docker/fanuel/docker-compose.yml up -d --build
```
* **API**: http://localhost:8000/docs
* **Grafana**: http://localhost:3000 (admin/admin)
## 📤 Pushing Changes
If you modify the pipeline code or parameters, follow this workflow:
```bash
# 1. Re-run the pipeline to update dvc.lock
dvc repro pipelines/fanuel/dvc.yaml

# 2. Push new artifacts to DagsHub
dvc push

# 3. Commit code and DVC lock file to Git
git add src/fanuel pipelines/fanuel docker/fanuel
git commit -m "feat(fanuel): update pipeline and metrics"
git push origin <your-branch-name>
```