"""
Main ML pipeline for Fanuel's model.
Orchestrates training, MLflow logging, and generates all analysis plots for MLOps monitoring.
"""
import argparse
import sys
import time
import traceback
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv

try:
    import mlflow

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

from src.fanuel.data_loader import (_REPO_ROOT, OUTPUT_DIR, MLFLOW_EXPERIMENT, AUTHOR,
                                    get_git_info, get_raw_data_md5, load_data, HORIZON_DAYS,
                                    TARGET, rmsle, split_train_valid, TRAIN_END, VALID_START, VALID_END)
from src.fanuel.feature_engineering import add_safe_rolling_features, build_features

# 🔥 UPDATED: Matched to the Kaggle winning notebook
LGB_PARAMS = dict(
    n_estimators=1500,
    learning_rate=0.1,
    num_leaves=68,
    min_child_samples=50,
    random_state=42,
    verbose=-1,
)

# Set visual style for business-friendly plots
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (14, 6)

# Ensure monitoring directory exists
MONITORING_DIR = _REPO_ROOT / "monitoring" / "fanuel"
MONITORING_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EDA PLOTS (BUSINESS INSIGHTS)
# ============================================================
def generate_eda_plots(train, test, stores, holidays, oil, transactions):
    """Generates the relational dataset volume and sales distribution plots."""
    print("\n--- Generating EDA & Business Insight Plots ---")

    # Plot 1: Relational Dataset Volumes
    volumes = pd.DataFrame({
        'Dataset': ['Train', 'Test', 'Stores', 'Holidays', 'Oil', 'Transactions'],
        'Rows': [len(train), len(test), len(stores), len(holidays), len(oil), len(transactions)]
    })

    plt.figure(figsize=(14, 6), dpi=120)
    sns.barplot(x='Dataset', y='Rows', data=volumes, hue='Dataset', palette='muted', legend=False)
    plt.title('Business Insight: Volume of Merged Relational Datasets', fontsize=16, fontweight='bold')
    plt.yscale('log')
    plt.ylabel('Number of Rows (Log Scale)', fontsize=12)
    plt.xlabel('Dataset', fontsize=12)
    plt.tight_layout()
    plt.savefig(MONITORING_DIR / "dataset_volumes.png", bbox_inches='tight')
    plt.close()

    # Plot 2: Sales Distribution (Raw vs Log)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), dpi=120)

    sns.histplot(train['sales'].clip(upper=2000), bins=50, ax=axes[0], color='indianred')
    axes[0].set_title('Raw Sales Distribution (Highly Skewed)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Sales Volume')

    sns.histplot(np.log1p(train['sales']), bins=50, ax=axes[1], color='seagreen')
    axes[1].set_title('Log-Transformed Sales (Normalized)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Log(1 + Sales)')

    plt.suptitle("Business Insight: ML models learn better when data is normalized (Right side).", y=1.05, fontsize=14)
    plt.tight_layout()
    plt.savefig(MONITORING_DIR / "sales_distribution.png", bbox_inches='tight')
    plt.close()
    print(f" EDA plots saved to {MONITORING_DIR}")


# ============================================================
# MLFLOW LOGGING
# ============================================================
def log_to_mlflow(score, model_params, n_train, n_valid, model, artifacts_dir):
    """Logs params, metrics, model, and all monitoring artifacts to DagsHub MLflow."""
    if not MLFLOW_AVAILABLE:
        print("WARNING: mlflow not installed. Skipping logging.")
        return
    branch, sha = get_git_info()
    raw_md5 = get_raw_data_md5()
    try:
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=f"lgbm-advanced-features-{int(time.time())}"):
            mlflow.set_tag("author", AUTHOR)
            mlflow.set_tag("approach", "lgbm_advanced_features")
            mlflow.set_tag("git_branch", branch)
            mlflow.set_tag("git_sha", sha)

            mlflow.log_params(model_params)
            mlflow.log_param("window_days", HORIZON_DAYS)
            mlflow.log_param("train_end", str(TRAIN_END.date()))
            mlflow.log_param("valid_start", str(VALID_START.date()))
            mlflow.log_param("valid_end", str(VALID_END.date()))
            mlflow.log_param("raw_data_md5", raw_md5)

            mlflow.log_metric("rmsle_val", score)
            mlflow.log_metric("n_train_rows", n_train)
            mlflow.log_metric("n_valid_rows", n_valid)

            mlflow.lightgbm.log_model(model, name="lgbm_model",
                                      registered_model_name="store-sales-fanuel-lgbm-advanced")

            # Log all artifacts (plots) from the monitoring directory
            if artifacts_dir.exists():
                mlflow.log_artifacts(str(artifacts_dir), artifact_path="monitoring_plots")

        print(f"MLflow: Logged score {score:.5f} and artifacts to '{MLFLOW_EXPERIMENT}'")
    except Exception as e:
        print(f"WARNING: MLflow logging failed: {e}")


# ============================================================
# EXECUTION MODES
# ============================================================
def run_validation(train, stores, holidays, oil, transactions):
    """Trains on frozen split, evaluates, plots feature importance, and logs to MLflow."""
    print("\n--- Starting Validation Mode ---")
    train_rolled = add_safe_rolling_features(train, oil, transactions)

    train_split, valid_split = split_train_valid(train_rolled)
    print(f"Train rows: {len(train_split):,} | Valid rows: {len(valid_split):,}")

    X_train, cats = build_features(train_split, stores, holidays)
    y_train = np.log1p(train_split[TARGET])
    X_valid, _ = build_features(valid_split, stores, holidays, train_categories=cats)
    y_valid = np.log1p(valid_split[TARGET])

    print("Training LightGBM on frozen split (with early stopping)...")
    model = lgb.LGBMRegressor(**LGB_PARAMS)

    model.fit(
        X_train,
        y_train,
        eval_X=X_valid,
        eval_y=y_valid,
        eval_metric='rmse',
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=100)
        ],
        categorical_feature=["store_nbr", "family"]
    )

    print(f"Best iteration found: {model.best_iteration_}")
    pred_valid = np.clip(np.expm1(model.predict(X_valid)), 0, None)
    score = rmsle(valid_split[TARGET], pred_valid)
    print(f"\nValidation RMSLE: {score:.5f}")

    # Generate Feature Importance Plot
    importance = pd.DataFrame({
        'Feature': model.feature_name_,
        'Gain': model.booster_.feature_importance(importance_type='gain')
    }).sort_values(by='Gain', ascending=False).head(10)

    plt.figure(figsize=(12, 6), dpi=120)
    sns.barplot(x='Gain', y='Feature', data=importance, hue='Feature', palette='viridis', legend=False)
    plt.title('Business Insight: Top 10 Factors Driving Sales Predictions', fontsize=16, fontweight='bold')
    plt.xlabel('Information Gain (Predictive Power)', fontsize=12)
    plt.tight_layout()
    plt.savefig(MONITORING_DIR / "feature_importance.png", bbox_inches='tight')
    plt.close()

    # Save validation predictions for DVC pipeline
    valid_split["pred_sales"] = pred_valid
    out_path = OUTPUT_DIR / "valid_predictions.parquet"
    valid_split.to_parquet(out_path, index=False)

    # Log everything to MLflow (including all plots in the folder)
    log_to_mlflow(score, LGB_PARAMS, len(train_split), len(valid_split), model, MONITORING_DIR)


def run_submission(train, test, stores, holidays, oil, transactions):
    """Trains on all available data and generates Kaggle submission.csv."""
    print("\n--- Starting Submission Mode ---")
    train_rolled = add_safe_rolling_features(train, oil, transactions)

    X_submit_train, cats = build_features(train_rolled, stores, holidays)
    y_submit_train = np.log1p(train_rolled[TARGET])

    print(f"Training final LightGBM model on all {len(train_rolled):,} rows...")
    final_model = lgb.LGBMRegressor(
        n_estimators=1200,
        learning_rate=0.1,
        num_leaves=68,
        min_child_samples=50,
        random_state=42,
        verbose=-1
    )
    final_model.fit(X_submit_train, y_submit_train, categorical_feature=["store_nbr", "family"])

    latest_stats = train_rolled.groupby(["store_nbr", "family"]).agg(
        recent_mean_4w=("recent_mean_4w", "last"),
        recent_mean_8w=("recent_mean_8w", "last"),
        recent_mean_12w=("recent_mean_12w", "last"),
        recent_mean_dow=("recent_mean_dow", "last"),
        log_roll_mean_28=("log_roll_mean_28", "last"),
        log_roll_mean_56=("log_roll_mean_56", "last"),
        zero_frac_56=("zero_frac_56", "last"),
        transactions_lag_16=("transactions_lag_16", "last")
    ).reset_index()

    raw_test = test[["id", "date", "store_nbr", "family", "onpromotion"]].copy()
    raw_test = raw_test.merge(oil.rename(columns={"dcoilwtico": "oil_price"}), on="date", how="left")
    raw_test["oil_price"] = raw_test["oil_price"].ffill().bfill()

    test_target = raw_test.merge(latest_stats, on=["store_nbr", "family"], how="left").fillna(0)
    X_test, _ = build_features(test_target, stores, holidays, train_categories=cats)

    print("Generating predictions...")
    test_pred = np.clip(np.expm1(final_model.predict(X_test)), 0, None)

    submission = pd.DataFrame({"id": test["id"], "sales": test_pred})
    out_path = OUTPUT_DIR / "submission.csv"
    submission.to_csv(out_path, index=False)

    print(f"\nSUCCESSFULLY! Saved to {out_path.resolve()}")
    print(f"Total rows: {len(submission):,}")
    print(f"Mean Sales: {submission['sales'].mean():.2f}")

    # Generate Submission Distribution Plot
    plt.figure(figsize=(14, 6), dpi=120)
    sns.histplot(submission['sales'].clip(upper=2000), bins=50, color='royalblue')
    plt.title('Business Insight: Distribution of Predicted Sales for the Next 16 Days', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Sales Volume', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.tight_layout()
    plt.savefig(MONITORING_DIR / "submission_distribution.png", bbox_inches='tight')
    plt.close()


# ============================================================
# MAIN
# ============================================================
def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true", help="Run submission mode")
    args = parser.parse_args()

    start_time = time.time()
    train, test, stores, holidays, oil, transactions = load_data()

    # Generate EDA plots immediately after loading
    generate_eda_plots(train, test, stores, holidays, oil, transactions)

    if args.submit:
        run_submission(train, test, stores, holidays, oil, transactions)
    else:
        run_validation(train, stores, holidays, oil, transactions)

    print(f"\nCompleted in {time.time() - start_time:.1f} seconds.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n" + "=" * 50)
        print("ERROR ENCOUNTERED")
        print("=" * 50)
        traceback.print_exc()
        sys.exit(1)