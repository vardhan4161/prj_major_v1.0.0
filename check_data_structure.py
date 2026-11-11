import pandas as pd

# Check statute_chunked structure
df_chunked = pd.read_parquet('data/processed/statute_candidates_chunked.parquet')
print("statute_candidates_chunked columns:", df_chunked.columns.tolist())
print()
print("Sample rows:")
print(df_chunked.head(3).to_string())
print()

# Check statute_normalized structure
df_norm = pd.read_parquet('data/processed/statute_candidates_normalized.parquet')
print("statute_candidates_normalized columns:", df_norm.columns.tolist())
print()
print("Sample rows:")
print(df_norm.head(3).to_string())