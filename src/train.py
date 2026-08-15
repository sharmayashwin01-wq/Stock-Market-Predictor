"""
train.py
--------
Trains and evaluates each model on a chronological train/test split
(never shuffle time series data!), reports standard regression
metrics, and produces comparison + prediction plots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.models import get_models


def chronological_split(df: pd.DataFrame, test_size: float = 0.2):
    """Split time-ordered data into train/test WITHOUT shuffling.
    Shuffling time series data leaks future information into the
    training set and gives falsely optimistic results.
    """
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)
    return train_df, test_df


def evaluate(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE_%": mape}


def train_and_evaluate_all(train_df, test_df, feature_cols, target_col="Target"):
    """Train every model in models.get_models() and evaluate on the
    held-out chronological test set.

    Returns:
        results_df: DataFrame of metrics per model
        predictions: dict of {model_name: np.array of predictions on test set}
        fitted_models: dict of {model_name: fitted estimator}
    """
    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    models = get_models()
    rows = []
    predictions = {}
    fitted_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate(y_test.values, preds)
        metrics["Model"] = name
        rows.append(metrics)
        predictions[name] = preds
        fitted_models[name] = model

    results_df = pd.DataFrame(rows).set_index("Model")
    results_df = results_df[["MAE", "RMSE", "MAPE_%", "R2"]].sort_values("RMSE")
    return results_df, predictions, fitted_models


def plot_predictions(test_df, predictions: dict, best_model_name: str, out_path: str):
    """Plot actual vs predicted close price for the best model over
    the test period, and save to out_path.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(test_df["Date"], test_df["Target"], label="Actual Close", color="black", linewidth=1.8)
    ax.plot(
        test_df["Date"],
        predictions[best_model_name],
        label=f"Predicted ({best_model_name})",
        color="tab:red",
        linestyle="--",
        linewidth=1.5,
    )
    ax.set_title(f"Stock Price Prediction — Actual vs Predicted ({best_model_name})")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_all_models(test_df, predictions: dict, out_path: str):
    """Plot actual vs predicted for ALL models on one chart, for comparison."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(test_df["Date"], test_df["Target"], label="Actual Close", color="black", linewidth=2.0)
    for name, preds in predictions.items():
        ax.plot(test_df["Date"], preds, label=name, alpha=0.7, linewidth=1.0)
    ax.set_title("Model Comparison — Actual vs Predicted Close Price")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_metric_comparison(results_df: pd.DataFrame, out_path: str):
    """Bar chart comparing RMSE across models."""
    fig, ax = plt.subplots(figsize=(9, 5))
    results_df["RMSE"].sort_values().plot(kind="barh", ax=ax, color="tab:blue")
    ax.set_xlabel("RMSE (lower is better)")
    ax.set_title("Model Comparison — RMSE on Test Set")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
