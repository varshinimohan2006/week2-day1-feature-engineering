import sys
sys.path.insert(0, "preprocessing")
import pandas as pd
from pipeline import preprocess

df = pd.read_csv("data/cleaned_dataset.csv")
X, y = preprocess(df, fit=True)
assert X.shape == (80, 11), X.shape
assert y.shape == (80,)
assert X.isna().sum().sum() == 0
assert "city_Chennai" in X.columns and "study_effort" in X.columns
X2, _ = preprocess(df, fit=False)
assert X2.shape == X.shape
print("All preprocessing tests passed")
