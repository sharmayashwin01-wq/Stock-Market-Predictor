"""
data_loader.py
--------------
Handles loading historical stock price data.

Two modes:
1. load_from_csv(path)  -> load real historical data you provide
   (e.g. exported from Yahoo Finance, Google Finance, your broker, etc.)
   Expected columns: Date, Open, High, Low, Close, Volume
   (extra columns are fine and ignored)

2. generate_synthetic_data(...) -> generate a realistic-looking synthetic
   stock price series (trend + seasonality + random-walk noise) so the
   whole pipeline can be run and tested with zero setup / no internet
   connection / no API key.

Swap between them from main.py with a single flag.
"""

import numpy as np
import pandas as pd


def load_from_csv(path: str) -> pd.DataFrame:
    """Load historical OHLCV data from a CSV file.

    The CSV must contain at least a 'Date' and 'Close' column.
    """
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    required = {"Date", "Close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    return df


def generate_synthetic_data(
    start_date: str = "2019-01-01",
    n_days: int = 1500,
    start_price: float = 100.0,
    annual_drift: float = 0.08,
    annual_volatility: float = 0.25,
    seasonality_amplitude: float = 3.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic daily OHLCV price series.

    Uses geometric Brownian motion for the base trend/noise, plus an
    added sinusoidal seasonal component, so the series looks like a
    real (if idealized) stock rather than pure noise.
    """
    rng = np.random.default_rng(seed)

    dates = pd.bdate_range(start=start_date, periods=n_days)  # business days
    dt = 1 / 252  # trading days per year

    # Geometric Brownian Motion for the core price
    drift = (annual_drift - 0.5 * annual_volatility**2) * dt
    shocks = rng.normal(loc=drift, scale=annual_volatility * np.sqrt(dt), size=n_days)
    log_returns = np.cumsum(shocks)
    trend_price = start_price * np.exp(log_returns)

    # Add a smooth seasonal wave (e.g. yearly cyclicality)
    t = np.arange(n_days)
    seasonality = seasonality_amplitude * np.sin(2 * np.pi * t / 252)

    close = trend_price + seasonality
    close = np.maximum(close, 1.0)  # price can't go negative

    # Derive Open/High/Low/Volume around Close for a realistic OHLCV table
    daily_noise = rng.normal(0, 0.5, n_days)
    open_ = close - daily_noise
    high = np.maximum(open_, close) + np.abs(rng.normal(0.3, 0.3, n_days))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.3, 0.3, n_days))
    volume = rng.integers(1_000_000, 8_000_000, n_days)

    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": open_.round(2),
            "High": high.round(2),
            "Low": low.round(2),
            "Close": close.round(2),
            "Volume": volume,
        }
    )
    return df


if __name__ == "__main__":
    # Quick manual test
    df = generate_synthetic_data()
    print(df.head())
    print(df.tail())
    print(f"\nGenerated {len(df)} rows from {df.Date.min()} to {df.Date.max()}")
