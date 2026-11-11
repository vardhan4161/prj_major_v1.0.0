import pandas as pd

# Check statute_chunked structure
df_chunked = pd.read_parquet('data/processed/statute_candidates_chunked.parquet')
print("statute_candidates_chunked columns:", df_chunked.columns.tolist())
print()
print("Sample rows (key columns):")
print(df_chunked[['id', 'provision_name', 'source_row_id', 'chunk_index']].head(10).to_string())
print()

# Check statute_normalized structure
df_norm = pd.read_parquet('data/processed/statute_candidates_normalized.parquet')
print("statute_candidates_normalized columns:", df_norm.columns.tolist())
print()
print("Sample rows (key columns):")
print(df_norm[['id', 'provision_name']].head(10).to_string())
print()

# Check a Contract Act chunk
contract_chunks = df_chunked[df_chunked['provision_name'].str.contains('Indian Contract Act', na=False)]
print(f"\nContract Act chunks: {len(contract_chunks)}")
print(contract_chunks[['id', 'provision_name', 'source_row_id', 'chunk_index']].to_string())