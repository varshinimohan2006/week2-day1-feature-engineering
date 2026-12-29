# Week 2 Project: End-to-End Preprocessing Pipeline

## What it does
`preprocessing/pipeline.py` takes the raw student dataset (`data/cleaned_dataset.csv`, 80 rows) and returns model-ready features:

1. **Missing values** - numeric columns filled with the median, text columns filled with "Unknown"
2. **Feature engineering** - new `study_effort` column = study_hrs x attendance / 100
3. **Encoding** - `city` and `level` converted to 0/1 columns with one-hot encoding
4. **Scaling** - numeric columns standardized with StandardScaler; the fitted scaler is saved to `models/scaler.pkl`
5. **Target separation** - returns X (80 x 11) and y (`score`)

## Train vs inference
- Training: `preprocess(df, fit=True)` fits the scaler and saves it
- Inference: `preprocess(df, fit=False)` loads the saved scaler, so new data is scaled exactly like training data. Fitting again on new data would leak information and shift the values.

py -3.12 preprocessing/pipeline.py
py -3.12 tests/test_preprocessing.py
Python 3.12 is used because 3.15 blocks the scikit-learn DLL on this machine.

## CIA review changes
- Replaced manual get_dummies + separate scaler.pkl with one ColumnTransformer
  (median imputer + StandardScaler for numeric, Unknown imputer +
  OneHotEncoder(handle_unknown="ignore") for city/level), saved together as
  models/preprocessor.pkl with joblib.
- Unseen category test: city="Bangalore" at inference keeps shape (80, 11)
  and sets all city columns to 0 instead of crashing or adding a column.
- fit=False without a saved preprocessor raises a clear FileNotFoundError.
- Common pitfall: never use fit=True at inference, it would refit the scaler
  and encoder on the new data and shift every value.
