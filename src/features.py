"""
features.py
------------
Turns a raw OHLCV price DataFrame into a feature matrix (X) and
target vector (y) suitable for supervised learning.

Target: next day's closing price (regression).

Features engineered:
- Lagged closing prices (t-1 ... t-n)
- Rolling moving averages (SMA)
- Rolling volatility (std dev of returns)
- Daily return
- Relative Strength Index (RSI)
- Day-of-week (cyclical encoding)
"""

import numpy as np
import pandas as pd


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Standard RSI indicator."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def build_features(
    df: pd.DataFrame,
    n_lags: int = 5,
    sma_windows=(5, 10, 20),
    volatility_window: int = 10,
) -> pd.DataFrame:
    """Build a feature-engineered DataFrame from raw price data.

    Returns a DataFrame that still contains 'Date' and 'Close' (for
    reference/plotting) plus all engineered feature columns and the
    prediction target 'Target' (next day's close).
    """
    data = df.copy().sort_values("Date").reset_index(drop=True)

    # Daily return
    data["Return"] = data["Close"].pct_change()

    # Lagged closes
    for lag in range(1, n_lags + 1):
        data[f"Close_lag_{lag}"] = data["Close"].shift(lag)

    # Simple moving averages
    for w in sma_windows:
        data[f"SMA_{w}"] = data["Close"].rolling(w).mean()

    # Rolling volatility (std of returns)
    data[f"Volatility_{volatility_window}"] = (
        data["Return"].rolling(volatility_window).std()
    )

    # RSI
    data["RSI_14"] = compute_rsi(data["Close"], 14)

    # Day-of-week cyclical encoding
    dow = data["Date"].dt.dayofweek
    data["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    data["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    # Target: next day's close (what we want to predict)
    data["Target"] = data["Close"].shift(-1)

    # Drop rows with NaNs introduced by lag/rolling windows or shifted target
    data = data.dropna().reset_index(drop=True)

    return data


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return the list of engineered feature column names (excludes
    Date/Close/Target/raw OHLCV columns)."""
    exclude = {"Date", "Target", "Open", "High", "Low", "Volume"}
    return [c for c in df.columns if c not in exclude]
