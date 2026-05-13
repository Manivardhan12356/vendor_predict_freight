import joblib
from pathlib import Path

from classification_model import (
    evaluate_classifier,
    train_decision_tree_classifier,
    train_logistic_regression,
    train_random_forest_classifier,
)
from data_processing import (
    load_vendor_invoice_data,
    prepare_classification_features,
    split_data,
)


def main():
    db_path = "data/inventory.db"
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    df = load_vendor_invoice_data(db_path)
    X, y = prepare_classification_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y, stratify=y)

    lr_model = train_logistic_regression(X_train, y_train)
    dt_model = train_decision_tree_classifier(X_train, y_train)
    rf_model = train_random_forest_classifier(X_train, y_train)

    results = [
        evaluate_classifier(lr_model, X_test, y_test, "Logistic Regression"),
        evaluate_classifier(dt_model, X_test, y_test, "Decision Tree Classifier"),
        evaluate_classifier(rf_model, X_test, y_test, "Random Forest Classifier"),
    ]

    best_model_info = max(results, key=lambda x: x["f1"])
    best_model_name = best_model_info["model_name"]

    best_model = {
        "Logistic Regression": lr_model,
        "Decision Tree Classifier": dt_model,
        "Random Forest Classifier": rf_model,
    }[best_model_name]

    model_path = model_dir / "predict_approval_model.pkl"
    joblib.dump(best_model, model_path)

    print(f"\nBest classifier saved: {best_model_name}")
    print(f"Model path: {model_path}")


if __name__ == "__main__":
    main()
