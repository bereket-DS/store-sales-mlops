# Store Sales — Time Series Forecasting: MLOps Practical Final Report

**Member:** Fanuel Michael  
**Project:** Store Sales - Time Series Forecasting (MLOps Practical)  
**Repository:** `bereket-DS/store-sales-mlops`  
**Report location:** `reports/fanuel/final_report.md`

---

## 1. Executive Summary

This project implemented an end-to-end MLOps workflow for the Kaggle **Store Sales - Time Series Forecasting** competition. The task was to forecast daily sales for **33 product families across 54 Ecuadorian stores** over a **16-day horizon** (`2017-08-16` to `2017-08-31`), evaluated with **RMSLE**.

The team shared exactly two artifacts:

1. `data/raw/` — raw competition data tracked with DVC.
2. `src/common/evaluate.py` — the frozen evaluation contract defining the metric, split dates, and leakage checks.

Each member built an independent modeling and MLOps pipeline in their own folders. Fanuel's approach used a modular LightGBM pipeline with safe 16-day shifted rolling features, DVC orchestration, MLflow/DagsHub tracking, Dockerized FastAPI inference, Prometheus/Grafana/Loki observability, and an MCP server enabling Claude Desktop to use the model as an agentic tool.

---

## 2. Frozen Evaluation Contract

All experiments respected the shared contract:

| Item | Value |
| :--- | :--- |
| Target | `sales` |
| Metric | RMSLE |
| Forecast horizon | 16 days |
| Training end | `2017-07-30` |
| Validation window | `2017-07-31` .. `2017-08-15` |
| Test window | `2017-08-16` .. `2017-08-31` |
| Minimum safe lag | 16 days |

The contract was not reimplemented per member. The shared functions `rmsle`, `split_train_valid`, and `check_lags` were imported from `src/common/evaluate.py`.

---

## 3. Data and Feature Engineering

### 3.1 Relational datasets used

The pipeline merged:

- `train.csv`, `test.csv`
- `stores.csv`
- `holidays_events.csv`
- `oil.csv`
- `transactions.csv`

### 3.2 Leakage prevention

All historical rolling features and lags were shifted by at least **16 days** (`HORIZON_DAYS = 16`). This ensures that features available during validation and test prediction do not use sales from the forecast window itself. `check_lags()` was used as a guard.

### 3.3 Fanuel’s engineered features

Final LightGBM feature set contained **17 features**, including:

- Store and product identifiers: `store_nbr`, `family`
- Promotion: `onpromotion`
- Calendar features: `year`, `month`, `day`, `weekday`, `is_holiday`
- Safe rolling sales features:
  - `recent_mean_4w`
  - `recent_mean_8w`
  - `recent_mean_12w`
  - `recent_mean_dow`
- Log-transformed rolling features:
  - `log_roll_mean_28`
  - `log_roll_mean_56`
- Zero-inflation feature: `zero_frac_56`
- Store traffic feature: `transactions_lag_16`
- Macroeconomic feature: `oil_price`

The target was transformed with `log1p(sales)` during training and reversed with `expm1()` during inference, with negative predictions clipped to zero.

---

## 4. Modeling and Experiments

### 4.1 Final selected model

- **Algorithm:** LightGBM Regressor
- **Objective:** regression on `log1p(sales)`
- **Validation parameters:** `n_estimators=1500`, `learning_rate=0.1`, `num_leaves=68`, `min_child_samples=50`, `random_state=42`
- **Submission parameters:** `n_estimators=1200`, same learning rate and tree settings
- **Categorical features:** `store_nbr`, `family`

### 4.2 Experiment progression

| Experiment | Validation RMSLE | Kaggle Public RMSLE | Notes |
| :--- | :---: | :---: | :--- |
| Initial day-specific Tweedie LightGBM baseline, no lags | 0.44685 | 0.54421 | Early safe baseline |
| CatBoost tuned with advanced features | 0.41771 | — | Best CatBoost iteration; training much slower |
| Advanced LightGBM with oil, transactions, log-rolls, zero fraction | **0.40860** local / **0.40571** Kaggle notebook | **0.46520** | Final selected model |
| Zero Rule test attempt | — | Worse than baseline | Removed; forcing dead series to zero hurt the test score |
| Earlier robust LightGBM version | — | 0.47246 | Recorded as V3 on Kaggle |

### 4.3 Validation metrics recorded in MLflow

The final validation run logged:

- `rmsle_val`: `0.4085966131669911` locally
- `rmsle_inner`: `0.3974995970009637`
- `n_train_rows`: `2,972,376`
- `n_valid_rows`: `28,512`
- `minutes`: `1.2522547841072083`
- `n_features`: `17`
- `train_start`: `2013-01-01`
- `train_end_used`: `2017-07-30`
- `inner_start`: `2017-07-15`
- `fit_end`: `2017-07-14`
- `zero_days`: `56`
- `horizons`: `16`

The Kaggle notebook validation score was `0.40571`.

---

## 5. Team Comparison

The frozen contract makes the three members’ validation scores comparable.

| Member | Approach | Validation RMSLE | Kaggle / Notes |
| :--- | :--- | :---: | :--- |
| Bereket | Baseline + later ETS/LightGBM blend and backtest experiments | Baseline `0.5223`; reported blend-backtest validation `0.39179` | Used ETS + LightGBM blend with 4-window backtesting |
| Tehreem | Weekday baseline and LightGBM experiment | Baseline `0.52063` | Separate weekday baseline and pipeline |
| Fanuel | Safe-lag LightGBM with advanced external features | **0.40860** local / **0.40571** Kaggle notebook | Kaggle Public LB best `0.46520` |

The comparison shows that Fanuel’s pure LightGBM approach is competitive with the team’s stronger ensemble approach, while remaining simpler, faster to train, and fully reproducible.

---

## 6. Reproducibility: DVC Pipeline

The DVC pipeline is located at:

```text
pipelines/fanuel/dvc.yaml
```
It defines two main stages:
1. `validate`
2. `submit`

Run from the repository root:
```bash
python -m src.fanuel.pipeline
```
Generate the final submission:
```bash
python -m src.fanuel.pipeline --submit
```
Re-run the tracked DVC pipeline:
```bash
dvc repro pipelines/fanuel/dvc.yaml
```
Relevant code:
* `src/fanuel/data_loader.py`.
* `src/fanuel/feature_engineering.py`.
* `src/fanuel/pipeline.py`.
## 7. Experiment Tracking: MLflow and DagsHub
MLflow was configured to log to the shared DagsHub MLflow server.

**Experiment name:** `store-sales-fanuel`
**Registered model:** `store-sales-fanuel-lgbm-advanced`

Logged metadata included:

* `author`: `fanuel`
* `approach`: `lgbm_advanced_features`
* `git_branch`
* `git_sha`
* `model: lgbm_advanced`
* `raw_data_md5`
* LightGBM hyperparameters
* validation and training row counts
* RMSLE metrics
* model binary registration
* monitoring plots as MLflow artifacts

The model and artifacts were registered through MLflow on DagsHub.

## 8. Serving, Deployment, and Monitoring Implementation

**Serving and monitoring were implemented in a local Dockerized, fully reproducible MLOps environment.** This was not a public-cloud production deployment, but it provides the same core operational components: a live inference API, containerized deployment, metrics, logs, dashboards, and drift analysis.

### 8.1 Model Serving and Deployment

Model serving was implemented as a Dockerized FastAPI microservice. The service loads the DVC-tracked LightGBM model and exposes a live `/predict` endpoint, documented through Swagger UI at:

```text
http://localhost:8000/docs
```

The FastAPI application is located at:

```text
monitoring/fanuel/api.py
```

The containerized stack is defined in:

```text
docker/fanuel/docker-compose.yml
```

It runs four services:

| Service | Purpose | Port |
| :--- | :--- | :---: |
| `api` | FastAPI model inference service | `8000` |
| `prometheus` | Metrics scraping | `9090` |
| `grafana` | Dashboard visualization | `3000` |
| `loki` | Log aggregation | `3100` |

Start the stack:

```bash
docker compose -f docker/fanuel/docker-compose.yml up -d --build
```

Stop the stack:

```bash
docker compose -f docker/fanuel/docker-compose.yml down
```

The API loads the serialized model from:

```text
models/fanuel/lgbm_model.pkl
```

In addition to direct REST serving, the same `/predict` endpoint is consumed by an MCP server:

```text
monitoring/fanuel/MCP_Server/mcp_server.py
```

This allows Claude Desktop to invoke the model as an agentic tool through natural-language prompts. Claude’s MCP configuration points to the virtual-environment Python and the MCP server script:

```json
{
  "mcpServers": {
    "store_sales_mlops": {
      "command": "D:\\PythonProject\\store-sales-mlops\\.venv\\Scripts\\python.exe",
      "args": [
        "D:\\PythonProject\\store-sales-mlops\\monitoring\\fanuel\\MCP_Server\\mcp_server.py"
      ]
    }
  }
}
```

### 8.2 Monitoring and Observability

Monitoring was implemented using **Prometheus for metrics**, **Loki for logs**, and **Grafana for visualization**.

Custom ML and service metrics exposed by the FastAPI application include:

- `http_requests_total`
- `model_prediction_latency_seconds`
- `model_prediction_value`
- `process_cpu_seconds_total`

Prometheus scrapes the FastAPI `/metrics` endpoint using:

```text
monitoring/fanuel/prometheus.yml
```

The FastAPI service pushes structured logs to Loki with the tag:

```text
application="fanuel-api"
```

The Grafana dashboard contains five panels:

1. Live Predictions per Second
2. API Live Logs
3. Average Inference Latency
4. Latest Predicted Sales
5. API CPU Usage

Grafana data sources and dashboards are auto-provisioned from:

- `monitoring/fanuel/datasources.yml`
- `monitoring/fanuel/dashboards.yml`
- `monitoring/fanuel/grafana_dashboard.json`

Additional monitoring evidence includes:

- `monitoring/fanuel/dataset_volumes.png`
- `monitoring/fanuel/sales_distribution.png`
- `monitoring/fanuel/feature_importance.png`
- `monitoring/fanuel/submission_distribution.png`
- `monitoring/fanuel/distribution_drift.png`
- `monitoring/fanuel/drift_report.py`
- `monitoring/fanuel/Full_grafana_dashboard.pdf`

Offline drift analysis is generated by `drift_report.py`, which compares actual and predicted sales distributions on the validation set.

### 8.3 Scope Clarification

The serving and monitoring implementation is **local and reproducible through Docker Compose**. It includes:

- Live local FastAPI serving with Swagger UI
- Dockerized API, Prometheus, Grafana, and Loki stack
- Prometheus metrics, Loki log aggregation, and Grafana dashboards
- Offline drift and EDA monitoring artifacts
- MCP-based agentic serving through Claude Desktop

The project is **not** deployed as a public cloud production service, and no cloud CI/CD auto-deployment, Alertmanager alerting, or production SLA infrastructure was implemented.

---

## 9. Monitoring and Observability

The monitoring stack is implemented under:

```text
monitoring/fanuel/
```

### Prometheus metrics

Custom ML metrics exposed by the API:

- `http_requests_total`
- `model_prediction_latency_seconds`
- `model_prediction_value`
- `process_cpu_seconds_total`

### Loki logs

The FastAPI service pushes structured logs to Loki with the tag:

```text
application="fanuel-api"
```

### Grafana dashboard

The Grafana dashboard contains five panels:

1. Live Predictions per Second
2. API Live Logs
3. Average Inference Latency
4. Latest Predicted Sales
5. API CPU Usage

The dashboard and data sources are auto-provisioned using:

- `monitoring/fanuel/datasources.yml`
- `monitoring/fanuel/dashboards.yml`
- `monitoring/fanuel/grafana_dashboard.json`

### EDA and drift artifacts

Generated plots include:

- `dataset_volumes.png`
- `sales_distribution.png`
- `feature_importance.png`
- `submission_distribution.png`
- `distribution_drift.png`

---

## 10. Agentic AI Integration: MCP Server and Claude

The project includes an MCP server at:

```text
monitoring/fanuel/MCP_Server/mcp_server.py
```

The server exposes the tool:

```python
predict_sales(...)
```

which forwards requests to the FastAPI model endpoint:

```text
http://localhost:8000/predict
```

### Claude Desktop configuration

The Claude Desktop configuration points to the virtual environment Python and the MCP server script:

```json
{
  "mcpServers": {
    "store_sales_mlops": {
      "command": "D:\\PythonProject\\store-sales-mlops\\.venv\\Scripts\\python.exe",
      "args": [
        "D:\\PythonProject\\store-sales-mlops\\monitoring\\fanuel\\MCP_Server\\mcp_server.py"
      ]
    }
  }
}
```

### Agentic tests

The following tests were performed and documented in:

```text
monitoring/fanuel/MCP_Server/Claude_MCP_Test.pdf
```

Tests included:

1. Human-in-the-loop approval before tool execution
2. Basic store/family/promotion prediction
3. Updating recent historical averages
4. Promotion sweep across multiple promotion levels
5. Holiday vs non-holiday promotion comparison
6. Interactive prediction curve with KPI cards
7. Multi-view sales prediction report
8. Store × family heatmap with anomaly detection

Claude autonomously performed parameter sweeps, generated comparative tables, produced an interactive plot, and identified operational anomalies such as Store 18's unusually low predicted sales.

---

## 11. Final Kaggle Submission

Final submission file:

```text
data/processed/fanuel/submission.csv
```

Kaggle notebook output:

```text
/kaggle/working/submission.csv
```

Submission properties:

- **Rows:** `28,512`
- **Columns:** `id`, `sales`
- **NaN count:** `0`
- **Negative count:** `0`
- **Mean predicted sales:** approximately `415` in local submission mode; other notebook runs recorded means around `423–427` depending on version

**Best Kaggle Public Leaderboard RMSLE:** `0.46520`

Previous recorded public score: `0.47246` (V3).

---

## 12. Limitations and Lessons Learned

1. **Validation-to-test gap:** Local validation RMSLE was around `0.405–0.409`, while Kaggle Public RMSLE was `0.46520`. This is expected because the Kaggle test window is late August, which includes back-to-school seasonality not present in the validation window.
2. **Zero Rule was harmful on the test set:** Forcing "dead" series to zero improved some validation runs but significantly worsened the Kaggle score. It was removed for the final submission.
3. **Validation overfitting:** Adding highly complex features can lower validation RMSLE while hurting test performance. Simpler, robust feature sets generalized better.
4. **Environment differences:** Local PyCharm and Kaggle notebooks produced slightly different validation scores (`0.40860` vs `0.40571`) due to environment and library differences. This is normal in MLOps and was documented.
5. **DVC and MLflow version issues:** Several DVC and MLflow compatibility issues were resolved by aligning dependency versions and using the correct model logging APIs.
6. **Raw data hash difference:** Fanuel's `raw_data_md5` was `5878614d...dir`, while Bereket's logged hash was `53330c00...dir`. This should be verified with `dvc pull data/raw` and `dvc status` if exact raw-data identity across members is required.

---

## 13. Conclusion

This project successfully delivered a complete MLOps workflow:

- Shared frozen evaluation contract
- DVC-tracked raw data and models
- Modular feature engineering and LightGBM training pipeline
- MLflow experiment tracking and model registration on DagsHub
- Dockerized FastAPI inference service
- Prometheus, Loki, and Grafana observability stack
- Generated EDA, feature importance, drift, and submission plots
- Agentic AI integration through an MCP server connected to Claude Desktop

The final LightGBM model achieved a local validation RMSLE of `0.40860`, a Kaggle notebook validation RMSLE of `0.40571`, and a best Kaggle Public Leaderboard RMSLE of `0.46520`. The project demonstrates not only predictive modeling but also the full engineering lifecycle required to make a machine learning system reproducible, deployable, monitorable, and usable by AI agents.