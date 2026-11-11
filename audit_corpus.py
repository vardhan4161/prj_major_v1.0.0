import pandas as pd

df = pd.read_parquet('data/processed/statute_candidates_normalized.parquet')
print(f'Total rows: {len(df)}')
print('Columns:', df.columns.tolist())
print()

# Check for Constitution articles
print('=== Constitution-related provisions ===')
const_df = df[df['provision_name'].str.contains('Constitution|Article', case=False, na=False)]
print(f'Constitution provisions: {len(const_df)}')
for _, row in const_df.iterrows():
    print(f'  ID: {row["id"]}, Provision: {row["provision_name"]}, Text preview: {str(row["text"])[:100]}')

print()
print('=== All unique provision names ===')
for prov in df['provision_name'].unique():
    print(f'  {prov}')

print()
print('=== Check for specific articles ===')
articles_of_interest = ['12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '21A', '22', '23', '24', '25', '26', '27', '28', '29', '30', '31', '32', '37', '372']
for art in articles_of_interest:
    matches = df[df['provision_name'].str.contains(f'Article {art}|{art}', case=False, na=False)]
    if len(matches) > 0:
        print(f'  Article {art}: {len(matches)} matches')
        for _, row in matches.iterrows():
            print(f'    ID: {row["id"]}, Provision: {row["provision_name"]}')
    else:
        print(f'  Article {art}: NOT FOUND')