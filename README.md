# 📈 Stock Price Predictor

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)

A complete, ready-to-run pipeline that predicts stock closing prices from
historical data using Linear Regression plus several more advanced
techniques (Ridge, Random Forest, Gradient Boosting, SVR), evaluated and
compared side by side.

> ⚠️ **Educational project.** Trained by default on synthetic (generated)
> price data, not a real ticker. Stock prices depend on far more than
> historical patterns — this is not financial advice.

## What it does

1. **Loads historical price data** — your own CSV export, or an
   automatically generated realistic synthetic dataset, so the whole thing
   runs out of the box with zero setup.
2. **Engineers features**: lagged closing prices, moving averages (5/10/20
   day), rolling volatility, RSI, daily return, and day-of-week seasonality.
3. **Splits chronologically** into train/test — never shuffled, since
   shuffling time series data leaks the future into training and produces
   misleadingly good scores.
4. **Trains 5 models** and evaluates each on MAE, RMSE, MAPE, and R².
5. **Plots** actual vs. predicted price for the best model, an overlay of
   all models, and an RMSE comparison chart.
6. **Predicts tomorrow's closing price** using the best-performing model.

## Results (synthetic demo data, 1,500 trading days)

| Model | MAE | RMSE | MAPE % | R² |
|---|---|---|---|---|
| **Linear Regression** 🏆 | 1.049 | 1.315 | 1.35% | 0.941 |
| Ridge Regression | 1.063 | 1.328 | 1.36% | 0.940 |
| Gradient Boosting | 1.074 | 1.347 | 1.38% | 0.938 |
| Random Forest | 1.118 | 1.387 | 1.44% | 0.934 |
| SVR (RBF kernel) | 1.132 | 1.420 | 1.45% | 0.931 |

**Best model — actual vs. predicted:**

![Best model prediction](docs/images/best_model_prediction.png)

**All models overlaid:**

![All models comparison](docs/images/all_models_comparison.png)

**RMSE comparison:**

![RMSE comparison](docs/images/rmse_comparison.png)

## Project structure

```
stock_predictor/
├── main.py                 # run this
├── requirements.txt
├── src/
│   ├── data_loader.py       # CSV loading + synthetic data generator
│   ├── features.py          # feature engineering
│   ├── models.py             # model definitions
│   ├── train.py              # training, evaluation, plotting
│   └── predict.py            # next-day prediction
├── docs/images/               # result plots shown in this README
└── outputs/                   # results CSV + PNG plots land here at runtime
```

## Setup

```bash
git clone https://github.com/yashwin/stock-price-predictor.git
cd stock-price-predictor
pip install -r requirements.txt
```

## Usage

**Run with the built-in synthetic demo data** (no setup needed):

```bash
python main.py
```

**Run with your own historical data:**

```bash
python main.py --csv my_stock_data.csv --ticker AAPL
```

Your CSV needs at least `Date` and `Close` columns (extra columns like
`Open`, `High`, `Low`, `Volume` are used if present). You can export data
like this from Yahoo Finance, Google Finance, your brokerage, or the
`yfinance` Python package, e.g.:

```python
import yfinance as yf
df = yf.download("AAPL", start="2019-01-01")
df.reset_index().to_csv("my_stock_data.csv", index=False)
```

## Output

Each run produces, inside `outputs/`:
- `<ticker>_model_results.csv` — metrics table for every model
- `<ticker>_best_model_prediction.png` — actual vs. predicted (best model)
- `<ticker>_all_models_comparison.png` — all models overlaid
- `<ticker>_rmse_comparison.png` — bar chart comparing RMSE

And in the console, the predicted price for the next trading day.

## Extending it

- **Add more features**: MACD, Bollinger Bands, sentiment scores, etc. in
  `src/features.py`.
- **Add more models**: any scikit-learn-compatible regressor (e.g. XGBoost,
  an LSTM via PyTorch/TensorFlow) can be dropped into `src/models.py`.
- **Multi-day forecasting**: change the `Target` in `features.py` from
  `shift(-1)` to `shift(-N)` to predict N days ahead.
- **Walk-forward validation**: for more rigorous backtesting, replace the
  single train/test split with `sklearn.model_selection.TimeSeriesSplit`.

## License

MIT — see [LICENSE](LICENSE).
