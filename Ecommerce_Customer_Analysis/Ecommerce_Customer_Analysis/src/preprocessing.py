"""
preprocessing.py
----------------
Full data-cleaning + feature-engineering pipeline.
Returns (df_clean, X_scaled, scaler, feature_cols).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


NUMERIC_COLS = [
    "Age", "Annual_Income", "Spending_Score",
    "Purchase_Frequency", "Average_Order_Value", "Total_Spending",
    "Website_Visits_Per_Month", "Days_Since_Last_Purchase",
    "Product_Return_Rate",
]

CATEGORICAL_COLS = ["Gender", "Membership_Status"]


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(
        subset=[c for c in df.columns if c != "Customer_ID"]
    ).reset_index(drop=True)
    print(f"   Duplicates removed : {before - len(df)}")
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"   Imputed '{col}' with median ({median_val:.3f})")
    return df


def cap_outliers(df: pd.DataFrame, cols: list, z_thresh: float = 3.0) -> pd.DataFrame:
    """Winsorise values beyond ±z_thresh standard deviations."""
    for col in cols:
        mu, sigma = df[col].mean(), df[col].std()
        lo, hi = mu - z_thresh * sigma, mu + z_thresh * sigma
        clipped = ((df[col] < lo) | (df[col] > hi)).sum()
        df[col] = df[col].clip(lo, hi)
        if clipped:
            print(f"   Winsorised {clipped} values in '{col}'")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    # Gender → one-hot (drop first to avoid multicollinearity)
    gender_dummies = pd.get_dummies(df["Gender"], prefix="Gender", drop_first=True)

    # Membership → ordinal (natural order)
    membership_order = {"Basic": 0, "Silver": 1, "Gold": 2, "Premium": 3}
    df["Membership_Ordinal"] = df["Membership_Status"].map(membership_order)

    df = pd.concat([df, gender_dummies], axis=1)
    return df


def build_feature_matrix(df: pd.DataFrame) -> tuple:
    """Return (feature_df, feature_col_list)."""
    base_cols = NUMERIC_COLS.copy()
    dummy_cols = [c for c in df.columns if c.startswith("Gender_")]
    base_cols += dummy_cols + ["Membership_Ordinal"]

    X = df[base_cols].copy()
    return X, base_cols


def scale_features(X: pd.DataFrame) -> tuple:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def preprocess(path: str) -> tuple:
    print("\n── Preprocessing ─────────────────────────────")
    df = load_data(path)
    print(f"   Loaded  : {df.shape[0]} rows × {df.shape[1]} cols")

    df = remove_duplicates(df)
    df = impute_missing(df)
    df = cap_outliers(df, NUMERIC_COLS)
    df = encode_categoricals(df)

    X, feat_cols = build_feature_matrix(df)
    X_scaled, scaler = scale_features(X)

    print(f"   Features: {feat_cols}")
    print(f"   X_scaled shape: {X_scaled.shape}")
    print("── Done ──────────────────────────────────────\n")

    return df, X_scaled, scaler, feat_cols


if __name__ == "__main__":
    from pathlib import Path
    data_path = Path(__file__).parent.parent / "data" / "ecommerce_customers.csv"
    df, X_scaled, scaler, feat_cols = preprocess(str(data_path))
    print(df.head(3))
