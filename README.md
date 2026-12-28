# Week 2 Day 1 - Feature Engineering
- 80 students, 0 missing values
- Study hours strongest correlation with score (0.788)
- Gender: Label Encoding, City: OneHot Encoding, Education: Ordinal Encoding
- Compared StandardScaler, MinMaxScaler, RobustScaler
- RobustScaler is best with outliers

- SelectKBest: top 5 features documented in notebooks/week2_day1_eda.ipynb
- Self-review: encoding, scaling, EDA, viva notes completed

## Week 2 Day 2
- Missing: numeric median, categorical mode, drop >40% column
- Assert zero missing; cleaned data in data/cleaned_dataset.csv
- SimpleImputer vs KNNImputer compared; viva notes in notebook

## Week 2 Day 2 Scaling
- Encoders: Label, OneHot (city), Ordinal (level) with trade-offs
- Scalers: Standard, MinMax, Robust; plot in data/scaling_before_after.png
- SelectKBest top5: study_hrs, prev_score, attendance, level_ord, age
- Scaled output: data/scaled_selected.csv; viva notes in notebook

## CIA Review (W2D2)
- Leakage: fit encoder/scaler/SelectKBest on train only, use Pipeline
- OneHot city: no order; Ordinal level: Beginner<Intermediate<Advanced
- StandardScaler sensitive to outliers, RobustScaler preferred

## W2D3 SMOTE
- high_score minority 12/80 (15%)
- Features: study_x_attendance (corr 0.91), effort_ratio, age_group
- Manual SMOTE numpy interpolation, train only 53/11 -> 53/53, test untouched
- Viva: SMOTE duplicate illa, neighbour interpolation; accuracy misleading, use recall/F1

- Deliverable: notebooks/feature_engineering.ipynb (same as week2_day3_smote_features.ipynb)

## Week 1 Day 1 - Clone & Run (MLflow)
- Installed: `py -m pip install mlflow scikit-learn pandas` (MLflow 3.18.2)
- Note: `python` not in PATH on Windows, used `py` launcher
- Run: `py -m mlflow ui --port 5000`
- Verified running at http://127.0.0.1:5000 (screenshot taken)
- Backend store: sqlite:///mlflow.db (local, not committed)

## Week 1 Day 2 - Codebase Structure
- `data/` - datasets (raw and engineered CSV files)
- `notebooks/` - Jupyter notebooks for each day's work
- `week2_day1/` - Week 2 Day 1 working files
- `README.md` - project documentation and daily notes
- Entry point: notebooks in `notebooks/`, MLflow UI via `py -m mlflow ui`
- Key modules: pandas (data manipulation), scikit-learn (ML models), mlflow (experiment tracking)
- Config: no .env file; settings are in notebook cells and MLflow defaults (mlflow.db)

![MLflow UI running locally](docs/mlflow-ui.png)

## W2D4: Scaling
- StandardScaler: mean 0, std 1, gradient-based models ku.
- MinMaxScaler: 0-1 range, bounded input thevai padura models ku.
- Scaler train data la mattum fit pannanum, illana data leakage.

## Project Structure
- data/ - datasets (raw and cleaned)
- docs/ - plots and comparison images
- models/ - saved models and scaler.pkl
- notebooks/ - Jupyter notebooks
- week2_day1/ - Week 2 Day 1 work
- w1d2_pandas.py - W1D2 Pandas data manipulation
- w2d4_scaling.py - W2D4 train/test split and scaling
- day1_feature_engineering.ipynb - feature engineering notebook
- mlflow.db - MLflow experiment tracking database
- README.md - project documentation

## Data Flow
```text
Input Data (CSV / sklearn dataset)
        |
        v
Data Loading & Cleaning (pandas - w1d2_pandas.py)
        |
        v
Feature Engineering & Scaling (w2d4_scaling.py)
        |
        v
Model Training (scikit-learn)
        |
        v
MLflow Tracking (params, metrics, artifacts -> mlflow.db)
        |
        v
MLflow UI (compare runs) -> Model Registry (best model)
```

**Input:** Raw dataset (CSV files / sklearn datasets like Iris, Wine)

**Processing:** pandas cleaning, feature engineering, train/test split and scaling with StandardScaler/MinMaxScaler

**Output:** Trained model, evaluation metrics, plots in docs/, and logged experiments in MLflow UI

**Core concept - ML experiment lifecycle:** Tracking (log params/metrics/artifacts per run), Model Registry (version and stage the best model), and Artifact Storage (save models, plots, and files for each run)
