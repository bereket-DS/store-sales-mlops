# 🤖 Machine Learning Pipeline

This directory contains the core machine learning code for the Store Sales forecasting project. The code is fully modularized to separate data loading, feature engineering, and model training/submission. It strictly adheres to the team's **Frozen Contract** (`src/common/evaluate.py`) to prevent data leakage and ensure reproducible evaluation.

---

## 📁 Module Breakdown

### 1. `data_loader.py`
*   **Purpose:** Handles repository paths, configuration, metadata tracking, and loading raw CSV files.
*   **Key Functions:**
    *   `load_data()`: Loads all 6 relational tables (`train`, `test`, `stores`, `holidays`, `oil`, `transactions`) and includes a robust fallback parser to ensure date columns are correctly formatted.
    *   `get_git_info()`, `get_raw_data_md5()`: Extracts metadata (Git SHA, DVC MD5) for tracking in MLflow.

### 2. `feature_engineering.py`
*   **Purpose:** Transforms raw data into a rich feature matrix while strictly preventing data leakage.
*   **Key Strategies:**
    *   **Safe Rolling Means:** All rolling statistics (4w, 8w, 12w) are shifted by exactly `HORIZON_DAYS` (16 days). This ensures we only use data available at prediction time.
    *   **Log Transformations:** Calculates rolling means on `log1p(sales)` to stabilize variance in highly skewed retail data.
    *   **External Data:** Merges macroeconomic indicators (`oil_price`) and historical store traffic (`transactions_lag_16`).
    *   **Holiday Flags:** Merges national, regional, and local holidays, correctly handling transferred dates.

### 3. `pipeline.py`
*   **Purpose:** The main orchestration script for training, evaluating, and generating submissions.
*   **Key Features:**
    *   **Two Modes:** `--validate` (for local testing) and `--submit` (for generating the final Kaggle CSV).
    *   **Early Stopping:** Uses a validation split to automatically halt training when the model stops improving (preventing overfitting).
    *   **MLflow Integration:** Automatically logs parameters, RMSLE metrics, the trained LightGBM model, and generated plots to DagsHub.
    *   **Artifact Generation:** Saves EDA, feature importance, and submission distribution plots to the `monitoring/fanuel/` directory.

---

## 🚀 How to Run the Pipeline

Ensure you are in the root of the repository and your virtual environment is activated.

### 1. Run Validation (Local Testing)
This will train on the frozen split, evaluate the RMSLE, generate the analysis plots, and log the run to MLflow.
```bash
python -m src.fanuel.pipeline

```
## 2. Run Submission (Kaggle Generation)

This will train the final model on all available data and generate the `submission.csv` file inside `data/processed/fanuel/`.

```bash
python -m src.fanuel.pipeline --submit

```
## 📊 Model Performance Summary 

*   **Algorithm:** LightGBM Regressor (using log1p target transformation).

*   **Local Validation RMSLE:** ~0.40859 (Pushed in DagsHub).
* **Kaggle Validation RMSLE:** ~0.40571 (Frozen Contract Split).

*   **Kaggle Public RMSLE:** 0.46520.