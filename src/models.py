"""
models.py
---------
Defines the models used to predict stock prices, from a simple
Linear Regression baseline up to more advanced ensemble techniques.

All models share a common scikit-learn-style interface (.fit / .predict),
so they can be swapped in and out easily and compared fairly.
"""

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def get_models() -> dict:
    """Return a dictionary of {name: sklearn_estimator} covering a
    simple baseline through more advanced techniques.
    """
    models = {
        "Linear Regression": make_pipeline(
            StandardScaler(), LinearRegression()
        ),
        "Ridge Regression": make_pipeline(
            StandardScaler(), Ridge(alpha=1.0)
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=8, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42
        ),
        "SVR (RBF kernel)": make_pipeline(
            StandardScaler(), SVR(kernel="rbf", C=100, epsilon=0.5)
        ),
    }
    return models
