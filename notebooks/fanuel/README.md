# 📓 Kaggle Notebook

This directory contains the interactive Jupyter Notebook used for Exploratory Data Analysis (EDA), feature validation, and final Kaggle submission generation. 

The notebook serves as the **prototyping and experimentation ground** for the project. Once the logic here was validated, it was modularized into the production-grade Python scripts located in `src/fanuel/` and orchestrated via the DVC pipeline.

---

## 📁 File Breakdown

*   **`store-sales-time-series-forecasting-prediction.ipynb`**: 
    *   The main Kaggle notebook containing the complete end-to-end pipeline.
    *   This notebook includes all data visualizations, feature engineering steps, LightGBM training, and the generation of the final `submission.csv`.

---

## 🧠 Notebook Architecture

The notebook is structured into **7 distinct cells/sections**, each fulfilling a specific MLOps requirement:

1.  **Environment Setup and MLOps Contract**: Imports libraries and defines the 16-day forecast horizon (`HORIZON_DAYS = 16`) to prevent data leakage. Defines the RMSLE metric.
2.  **Data Loading and Preparation**: Loads the 6 relational tables (train, test, stores, holidays, oil, transactions). Includes robust date parsing. Generates **two EDA plots**: Dataset Volumes and Sales Distribution (justifying the `log1p` transformation).
3.  **Feature Engineering Pipeline**: Defines holiday flags and implements the safe rolling means (shifted by exactly 16 days). Builds the final feature matrix for the entire dataset.
4.  **Model Validation and Hyperparameter Tuning**: Splits the data using the Frozen Contract. Trains a separate validation model with **Early Stopping** (`VAL_LGB_PARAMS`) to identify the best iteration and evaluate the RMSLE without overfitting.
5.  **Model Initialization**: Initializes the final `LGBMRegressor` using standard robust parameters (`LGB_PARAMS`) for the full-data training phase.
6.  **Model Training**: Trains the final model on the entire historical dataset. **Generates a Feature Importance plot** to explain the top 10 drivers of sales predictions.
7.  **Dataset Submission Generation**: Calculates the latest rolling stats, merges them with the test set, and generates predictions. Saves the final `submission.csv`. **Generates a Sanity Check plot** to visualize the distribution of predicted sales.

---

## 📊 Key Results

*   **Model:** LightGBM Regressor (with `log1p` target transformation)
*   **Validation RMSLE (Local PyCharm):** `0.40859` (Logged to DagsHub MLflow on the frozen split: July 31 - Aug 15)
*   **Validation RMSLE (Kaggle Notebook):** `0.40571` (Calculated in the Kaggle cloud environment on the frozen split)
*   **Kaggle Public Leaderboard:** `0.46520` (Official score on the hidden test set: Aug 16 - Aug 31)
*   **Generated Artifacts:** All plots generated within this notebook are saved directly into the `monitoring/fanuel/` directory for the final MLOps report.

---

## 🚀 How to Run / View

### On Kaggle
The notebook is designed to run in the Kaggle environment. You can view the live version here:
👉 **[Kaggle Notebook Link](https://www.kaggle.com/code/fanuelmichael/store-sales-time-series-forecasting-prediction)**

### Local Execution
If you want to run the notebook locally, ensure your `data/` folder contains the raw Kaggle CSVs, and update the `DATA_DIR` variable at the top of the notebook to point to your local path:
```python
DATA_DIR = Path("../../data/raw")
```
---

## 🔄 How to Push from Kaggle Directly to GitHub

Kaggle provides a seamless way to version-control the notebooks directly to a GitHub repository. I followed these steps to sync this notebook to our MLOps repository:
## Step 1: Link the Notebook to GitHub
1. Open the notebook in the Kaggle editor.
2. Click on File in the top menu bar.
3. Select Link to GitHub from the dropdown menu.
4. A dialog box will appear. Authorize Kaggle to access your GitHub account.
5. Select the repository: bereket-DS/store-sales-mlops.
6. Select my working branch (ex: feat/fanuel/kaggle-notebook).
7. In the File path box, i typed : notebooks/fanuel/store-sales-time-series-forecasting-prediction.ipynb
8. Finally click Save.
## Step 2: Commit and Save with Outputs
Linking the file doesn't push it immediately. We must "Commit" the notebook to actually push the code and the cell outputs (like the graphs and logs).
1. Click the black `Save Version` button in the top right corner.
2. Select `Save & Run All (Commit)`.
3. Check the box that says **"Save a copy to GitHub"**.
4. Finally click Save.
## Step 3: Verify on GitHub
Kaggle will now run the notebook in the background. Once complete, it will automatically push the `.ipynb` file (complete with all visualizations and outputs) to the branch you selected on GitHub.
## 💡 Relationship to MLOps Pipeline
While this notebook is great for visualization and testing, **it is not the primary production script**. For the automated, reproducible pipeline, refer to:
* `src/fanuel/pipeline.py` (The modularized Python script)
* `pipelines/fanuel/dvc.yaml` (The DVC orchestration)
* `docker/fanuel/` (The containerized deployment)
## Tests screen shots from kaggle account
![Screen shots](Screen shots/img.png)
![Screen shots](Screen shots/img_1.png)
![Screen shots](Screen shots/img_2.png)
![Screen shots](Screen shots/img_3.png)
![Screen shots](Screen shots/img_5.png)
![Screen shots](Screen shots/img_4.png)