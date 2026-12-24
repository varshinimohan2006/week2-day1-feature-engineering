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
