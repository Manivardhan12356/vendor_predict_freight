from typing import TypedDict

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


class ClassifierEvalResult(TypedDict):
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float


def train_logistic_regression(X_train, y_train, max_iter: int = 1000):
    model = LogisticRegression(
        max_iter=max_iter,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def train_decision_tree_classifier(X_train, y_train, max_depth: int = 8):
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest_classifier(X_train, y_train, max_depth: int = 10):
    model = RandomForestClassifier(
        max_depth=max_depth,
        class_weight="balanced",
        random_state=42,
        n_estimators=100,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_classifier(model, X_test, y_test, model_name: str) -> ClassifierEvalResult:
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division="warn")
    rec = recall_score(y_test, preds, zero_division="warn")
    f1 = f1_score(y_test, preds, zero_division="warn")

    print(f"\n{model_name} (classification)")
    print("-" * 30)
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1        : {f1:.4f}")

    return {
        "model_name": model_name,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    }
