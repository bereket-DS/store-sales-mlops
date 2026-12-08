# 🧠 Models Directory

This directory contains the trained machine learning models for the Store Sales forecasting project. To keep the Git repository lightweight, the large binary model files are **not tracked directly by Git**. Instead, they are version-controlled using **DVC (Data Version Control)** and stored remotely on DagsHub.

---

## 📁 File Breakdown

*   **`lgbm_model.pkl`**: 
    *   The actual serialized LightGBM Regressor model file (saved using `joblib`).
    *   **Note:** This file is listed in `.gitignore` and is *not* stored on GitHub. It is fetched via DVC.
*   **`lgbm_model.pkl.dvc`**: 
    *   The DVC pointer file. This small text file contains the MD5 hash of the model and is tracked by Git. It tells DVC exactly which version of the model to pull.
*   **`.gitkeep`**: 
    *   An empty file used to ensure the `models/fanuel/` directory structure is preserved in the Git repository, even when the `.pkl` model has not been generated yet.

---

## 🕵️ Why is `lgbm_model.pkl` missing from GitHub?

If you look at the repository on GitHub, you will only see `lgbm_model.pkl.dvc`. The actual `.pkl` file is missing. **This is intentional and is a best practice in MLOps.**

Think of Git as a **Library Catalog** and DagsHub as the **Warehouse**:
*   The **`lgbm_model.pkl`** is the heavy, physical book. It is stored in the Warehouse (DagsHub).
*   The **`lgbm_model.pkl.dvc`** is the tiny Catalog Card in the library. It tells you *exactly* where to find the book in the warehouse.

Git is designed for text and code, not large binary files. By using DVC, we prevent the Git repository from bloating, while still maintaining perfect reproducibility.

---

## 🚀 How the Model is Generated

The model in this folder is produced by the main ML pipeline. To retrain and overwrite the model, run the following command from the root of the repository:

```bash
python -m src.fanuel.pipeline --submit

```
## 📥 How to Retrieve the Model

If you have cloned this repository and need the trained model (e.g., to run the FastAPI Docker container), you must pull it from the DagsHub remote storage using DVC:

```bash
# Pull all DVC data (includes raw data and models)
dvc pull

# OR, pull only this specific model
dvc pull models/fanuel/lgbm_model.pkl

```
## 🔌 How the Model is Used

Once the `.pkl` file is present locally, it is mounted directly into the Docker container for the **FastAPI microservice** (`monitoring/fanuel/api.py`). The API loads this model on startup to serve real-time inference requests.