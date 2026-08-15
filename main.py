"""
main.py
-------
Stock Price Predictor — end-to-end pipeline.

Usage:
    python main.py                          # run with synthetic demo data
    python main.py --csv path/to/data.csv    # run with your own historical data

Pipeline:
    1. Load historical price data (synthetic or from CSV)
    2. Engineer features (lags, moving averages, RSI, volatility, etc.)
    3. Chronological train/test split (no shuffling — this is time series!)
    4. Train several models: Linear Regression, Ridge, Random Forest,
       Gradient Boosting, SVR
    5. Evaluate + compare with MAE / RMSE / MAPE / R²
    6. Plot actual vs predicted prices
    7. Predict tomorrow's closing price with the best model
"""

import argparse
import os

import pandas as pd

from src.data_loader import load_from_csv, generate_synthetic_data
from src.features import build_features, get_feature_columns
from src.train import (
    chronological_split,
    train_and_evaluate_all,
    plot_predictions,
    plot_all_models,
    plot_metric_comparison,
)
from src.predict import predict_next_day


def main():
    parser = argparse.ArgumentParser(description="Stock Price Predictor")
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Path to a CSV of historical OHLCV data (Date, Close required). "
             "If omitted, synthetic demo data is generated automatically."
    )
    parser.add_argument(
        "--ticker", type=str, default="DEMO",
        help="Label for this run (used in output filenames/plots only)."
    )
    parser.add_argument(
        "--test_size", type=float, default=0.2,
        help="Fraction of data (chronologically last) held out for testing."
    )
    parser.add_argument(
        "--outdir", type=str, default="outputs",
        help="Directory to save plots and results CSV."
    )
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 1. Load data
    if args.csv:
        print(f"Loading historical data from {args.csv} ...")
        raw_df = load_from_csv(args.csv)
    else:
        print("No --csv provided. Generating synthetic demo stock data ...")
        raw_df = generate_synthetic_data()

    print(f"Loaded {len(raw_df)} rows: {raw_df['Date'].min().date()} to {raw_df['Date'].max().date()}")

    # 2. Feature engineering
    feat_df = build_features(raw_df)
    feature_cols = get_feature_columns(feat_df)
    print(f"Engineered {len(feature_cols)} features: {feature_cols}")

    # 3. Chronological split
    train_df, test_df = chronological_split(feat_df, test_size=args.test_size)
    print(f"Train rows: {len(train_df)}  |  Test rows: {len(test_df)}")

    # 4 + 5. Train & evaluate all models
    results_df, predictions, fitted_models = train_and_evaluate_all(
        train_df, test_df, feature_cols
    )
    print("\n=== Model Comparison (sorted by RMSE, lower is better) ===")
    print(results_df.round(4).to_string())

    results_path = os.path.join(args.outdir, f"{args.ticker}_model_results.csv")
    results_df.to_csv(results_path)
    print(f"\nSaved results table -> {results_path}")

    best_model_name = results_df.index[0]
    best_model = fitted_models[best_model_name]
    print(f"\nBest model: {best_model_name}")

    # 6. Plots
    best_plot_path = os.path.join(args.outdir, f"{args.ticker}_best_model_prediction.png")
    all_plot_path = os.path.join(args.outdir, f"{args.ticker}_all_models_comparison.png")
    metric_plot_path = os.path.join(args.outdir, f"{args.ticker}_rmse_comparison.png")

    plot_predictions(test_df, predictions, best_model_name, best_plot_path)
    plot_all_models(test_df, predictions, all_plot_path)
    plot_metric_comparison(results_df, metric_plot_path)
    print(f"Saved plots -> {best_plot_path}, {all_plot_path}, {metric_plot_path}")

    # 7. Predict next day's price with the best model
    next_price = predict_next_day(best_model, feat_df, feature_cols)
    last_close = feat_df["Close"].iloc[-1]
    change_pct = (next_price - last_close) / last_close * 100
    print(f"\nLast known close: {last_close:.2f}")
    print(f"Predicted next close ({best_model_name}): {next_price:.2f} "
          f"({change_pct:+.2f}%)")


if __name__ == "__main__":
    main()
