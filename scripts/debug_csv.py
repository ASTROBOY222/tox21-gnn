import pandas as pd

path = "data/tox21/tox21/raw/tox21.csv"
df = pd.read_csv(path)

print("\n=== CSV INFO ===\n")
print(df.info())

print("\n=== Column Types ===\n")
print(df.dtypes)

print("\n=== Unique values in each toxicity column (first 5) ===\n")
for col in df.columns[1:6]:  # change to [1:] to check all
    print(f"{col} → {df[col].unique()[:10]}")
