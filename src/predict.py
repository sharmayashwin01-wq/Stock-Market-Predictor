"""
predict.py
----------
Use a fitted model to predict the NEXT trading day's closing price
given the most recent row of engineered features.
"""

import pandas as pd


def predict_next_day(model, full_feature_df: pd.DataFrame, feature_cols: list) -> float:
    """Predict the next closing price using the most recent available
    feature row (i.e. today's data predicting tomorrow's close).
    """
    latest_row = full_feature_df.iloc[[-1]][feature_cols]
    prediction = model.predict(latest_row)[0]
    return float(prediction)
