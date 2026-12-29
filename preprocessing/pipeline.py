"""End-to-end preprocessing pipeline for Week 2 Day 5."""
import os
import pickle

import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess(df: pd.DataFrame, fit: bool = False, scaler_path: str = "models/scaler.pkl"):
    """Clean, engineer features, encode and scale a raw DataFrame.
    Set fit=True during training; False during inference (loads saved scaler).
    Returns (X, y) where y is the target column 'score' if present.
    """
    df = df.copy()

    # 1. Handle missing values: median for numeric, 'Unknown' for text
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna("Unknown")

    # 2. Feature engineering: study effort combines hours and attendance
    if {"study_hrs", "attendance"}.issubset(df.columns):
        df["study_effort"] = df["study_hrs"] * df["attendance"] / 100

    # 3. Separate target
    y = df["score"] if "score" in df.columns else None
    X = df.drop(columns=["score"]) if y is not None else df

    # 4. Encode categorical columns (city, level) as 0/1 columns
    X = pd.get_dummies(X, columns=X.select_dtypes(include="object").columns, dtype=int)

    # 5. Scale numeric columns
    num_cols = ["age", "study_hrs", "attendance", "prev_score", "study_effort"]
    num_cols = [c for c in num_cols if c in X.columns]
    if fit:
        scaler = StandardScaler()
        X[num_cols] = scaler.fit_transform(X[num_cols])
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
    else:
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        X[num_cols] = scaler.transform(X[num_cols])

    return X, y

if __name__ == "__main__":
    df = pd.read_csv("data/cleaned_dataset.csv")
    X, y = preprocess(df, fit=True)
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print("Columns:", list(X.columns))
    print("Missing values left:", int(X.isna().sum().sum()))
    print(X.head(2).to_string())
    print("Pipeline ran successfully")
