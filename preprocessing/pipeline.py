"""End-to-end preprocessing pipeline for Week 2 Day 5."""
import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = ["age", "study_hrs", "attendance", "prev_score", "study_effort"]
CAT_COLS = ["city", "level"]
TARGET = "score"

def _build_preprocessor() -> ColumnTransformer:
    """Numeric: median impute + scale. Categorical: Unknown fill + one-hot."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUM_COLS),
        ("cat", categorical, CAT_COLS),
    ])

def preprocess(df: pd.DataFrame, fit: bool = False,
               model_path: str = "models/preprocessor.pkl"):
    """Clean, engineer, encode and scale a raw DataFrame.
    fit=True (training): fits imputer, scaler and encoder, saves them together.
    fit=False (inference): loads the saved preprocessor; unseen categories
    such as a new city are ignored instead of changing the column shape.
    Returns (X, y): X is a DataFrame, y is the target if present.
    """
    df = df.copy()
    df["study_effort"] = df["study_hrs"] * df["attendance"] / 100

    y = df[TARGET] if TARGET in df.columns else None
    X_raw = df.drop(columns=[TARGET]) if y is not None else df

    if fit:
        preprocessor = _build_preprocessor()
        X_values = preprocessor.fit_transform(X_raw)
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(preprocessor, model_path)
    else:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"No saved preprocessor at {model_path}. Run with fit=True first.")
        preprocessor = joblib.load(model_path)
        X_values = preprocessor.transform(X_raw)

    columns = [c.split("__", 1)[1] for c in preprocessor.get_feature_names_out()]
    X = pd.DataFrame(X_values, columns=columns, index=df.index)
    return X, y

if __name__ == "__main__":
    df = pd.read_csv("data/cleaned_dataset.csv")
    X, y = preprocess(df, fit=True)
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print("Columns:", list(X.columns))
    print("Missing values left:", int(X.isna().sum().sum()))
    print(X.head(2).to_string())
    print("Pipeline ran successfully")
