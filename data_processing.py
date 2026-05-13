import sqlite3

import pandas as pd
from sklearn.model_selection import train_test_split


# =========================
# LOAD DATA
# =========================
def load_vendor_invoice_data(db_path: str):
    """
    Load vendor invoice data from SQLite database.
    """

    conn = sqlite3.connect(db_path)

    query = "SELECT * FROM vendor_invoice"

    df = pd.read_sql_query(query, conn)

    conn.close()

    return df


# =========================
# PREPARE FEATURES
# =========================
def prepare_features(df: pd.DataFrame):
    """
    Select features and target variable.
    """

    X = df[["Dollars"]]
    y = df["Freight"]

    return X, y


def prepare_classification_features(df: pd.DataFrame):
    """
    Features Dollars and Quantity; target is 1 if Approval is non-empty else 0.
    """

    X = df[["Dollars", "Quantity"]]
    y = df["Approval"].fillna("").astype(str).str.strip().ne("").astype(int)

    return X, y


# =========================
# SPLIT DATA
# =========================
def split_data(X, y, test_size=0.2, random_state=42, stratify=None):
    """
    Split dataset into train and test sets.
    """

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )