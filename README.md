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
