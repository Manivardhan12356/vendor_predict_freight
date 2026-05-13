# evaluation.py

from typing import TypedDict

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class ModelEvalResult(TypedDict):
    model_name: str
    mae: float
    mse: float
    r2: float


def train_linear_regression(X_train, y_train):
    """
    Train Linear Regression model.
    """

    model = LinearRegression()

    model.fit(X_train, y_train)

    return model


def train_decision_tree(X_train, y_train, max_depth=5):
    """
    Train Decision Tree model.
    """

    model = DecisionTreeRegressor(
        max_depth=max_depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


def train_random_forest(X_train, y_train, max_depth=6):
    """
    Train Random Forest model.
    """

    model = RandomForestRegressor(
        max_depth=max_depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model






def evaluate_model(model, X_test, y_test, model_name: str) -> ModelEvalResult:
    # Predictions
    preds = model.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"\n{model_name} Performance")
    print("-" * 30)

    print(f"MAE : {mae:.2f}")
    print(f"MSE : {mse:.2f}")
    print(f"R2 Score : {r2:.2f}")

    return {
        "model_name": model_name,
        "mae": float(mae),
        "mse": float(mse),
        "r2": float(r2),
    }