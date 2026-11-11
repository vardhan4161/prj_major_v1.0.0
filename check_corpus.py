import pandas as pd
import re

df = pd.read_parquet('data/processed/statute_candidates_normalized.parquet')
print('Columns:', df.columns.tolist())
print()

# Find all unique statute names
statute_names = df['provision_name'].str.extract(r'of\s+The\s+(.+?)(?:,\s*\d{4})?$')[0].dropna().unique()
print('Unique statutes:', statute_names)
print()

# Filter for Indian Contract Act
contract = df[df['provision_name'].str.contains('Indian Contract Act', case=False, na=False)]
print('Indian Contract Act provisions:')
for _, row in contract.iterrows():
    print(f'  {row["provision_name"]} - ID: {row["id"]}')
print()

print(f'Total Contract Act provisions: {len(contract)}')

# Also check other acts that might be relevant for contract law
print()
print('=== Other contract-relevant acts ===')
for act in ['Specific Relief Act', 'Sale of Goods Act', 'Transfer of Property Act']:
    act_rows = df[df['provision_name'].str.contains(act, case=False, na=False)]
    print(f'{act}: {len(act_rows)} provisions')
    for _, row in act_rows.iterrows():
        print(f'  {row["provision_name"]} - ID: {row["id"]}')