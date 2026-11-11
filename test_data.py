import pandas as pd

df = pd.read_parquet('data/processed/statute_candidates_normalized.parquet')
print('Columns:', df.columns.tolist())
print('Shape:', df.shape)
print()
print('Sample rows:')
print(df.head(3).to_string())
print()
if 'statute_name' in df.columns:
    print('Unique statute names:')
    print(df['statute_name'].unique()[:20])
if 'provision_name' in df.columns:
    print('Provision names sample:')
    print(df['provision_name'].unique()[:30])