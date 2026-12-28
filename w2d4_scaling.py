import os, pickle
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler


df = pd.read_csv("data/exports/w1d2_cleaned.csv")
num_cols = ["age", "study_hrs", "attendance", "prev_score"]
print("Shape:", df.shape)
print("Scaling columns:", num_cols)

train = df.sample(frac=0.8, random_state=42); test = df.drop(train.index)
print(f"Train: {train.shape}, Test: {test.shape}")

scaler = StandardScaler()
train_scaled = train.copy()
test_scaled = test.copy()
train_scaled[num_cols] = scaler.fit_transform(train[num_cols])
test_scaled[num_cols] = scaler.transform(test[num_cols])

mm = MinMaxScaler()
train_mm = train.copy()
train_mm[num_cols] = mm.fit_transform(train[num_cols])

print("\nBefore (train mean):")
print(train[num_cols].mean().round(2).to_string())
print("\nAfter StandardScaler (mean ~0):")
print(train_scaled[num_cols].mean().round(2).to_string())
print("\nAfter MinMaxScaler (min 0, max 1):")
print(train_mm[num_cols].agg(["min", "max"]).round(2).to_string())

os.makedirs("models", exist_ok=True)
os.makedirs("docs", exist_ok=True)
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
train[num_cols].boxplot(ax=axes[0]); axes[0].set_title("Before scaling")
train_scaled[num_cols].boxplot(ax=axes[1]); axes[1].set_title("StandardScaler")
train_mm[num_cols].boxplot(ax=axes[2]); axes[2].set_title("MinMaxScaler")
plt.tight_layout()
plt.savefig("docs/scaling_comparison.png")
print("\nSaved: models/scaler.pkl, docs/scaling_comparison.png")
