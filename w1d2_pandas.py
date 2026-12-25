"""W1D2: Pandas for Data Manipulation"""
import os
import pandas as pd

# Load a real Indian dataset (CSV) into Pandas DataFrame
df = pd.read_csv("data/sample_dataset.csv")
print("Shape:", df.shape)
print("\nDtypes:\n", df.dtypes)
print("\nHead(10):\n", df.head(10))

num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in df.columns if c not in num_cols and 1 < df[c].nunique() <= 20]
num, cat = "score", "city"
print(f"\nNumeric column: {num} | Category column: {cat}")

# Filter: rows where numeric value is above the median (loc = label-based)
filtered = df.loc[df[num] > df[num].median()]
print(f"\nFilter ({num} > median): {len(filtered)} rows")
print(filtered.head())

# Groupby: average numeric value per category (split-apply-combine)
grouped = df.groupby(cat)[num].agg(["count", "mean", "min", "max"]).round(2)
print("\nGroupby:\n", grouped)

# Merge: attach group average back to each row (many-to-one on category)
merged = df.merge(grouped[["mean"]].rename(columns={"mean": f"{cat}_avg_{num}"}),
                  left_on=cat, right_index=True, how="left")
print("\nMerge (first 5):\n", merged.head())

# Pivot table: category rows x value-band columns
merged["band"] = pd.qcut(merged[num], 3, labels=["low", "mid", "high"], duplicates="drop")
pivot = merged.pivot_table(index=cat, columns="band", values=num, aggfunc="count", fill_value=0, observed=True)
print("\nPivot table:\n", pivot)

# Export cleaned DataFrame to CSV and Parquet, compare file sizes
os.makedirs("data/exports", exist_ok=True)
merged.to_csv("data/exports/w1d2_cleaned.csv", index=False)
merged.to_parquet("data/exports/w1d2_cleaned.parquet", index=False)
for f in ["data/exports/w1d2_cleaned.csv", "data/exports/w1d2_cleaned.parquet"]:
    print(f, os.path.getsize(f), "bytes")
