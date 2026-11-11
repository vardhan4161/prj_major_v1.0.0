#!/usr/bin/env python
"""
Create train/dev/test splits from dev_queries for proper evaluation.

This script creates reproducible train/dev/test splits from the 627-case dev_queries
dataset to enable proper evaluation without overfitting.

Split proportions:
- Train: 70% (439 cases) - for potential future fine-tuning
- Dev: 15% (94 cases) - for hyperparameter tuning, development
- Test: 15% (94 cases) - for final evaluation (held out)
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Fixed seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

def create_splits():
    """Create train/dev/test splits from dev_queries."""
    # Load dev_queries
    dev_queries_path = Path("data/raw/dev_queries.parquet")
    if not dev_queries_path.exists():
        # Try processed version
        dev_queries_path = Path("data/processed/dev_queries_normalized.parquet")

    df = pd.read_parquet(dev_queries_path)
    print(f"Loaded {len(df)} cases from dev_queries")
    print(f"Columns: {list(df.columns)}")

    # Shuffle with fixed seed
    df_shuffled = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    # Calculate split sizes
    n_total = len(df_shuffled)
    n_train = int(0.70 * n_total)
    n_dev = int(0.15 * n_total)
    n_test = n_total - n_train - n_dev

    print(f"\nSplit sizes:")
    print(f"  Train: {n_train} ({n_train/n_total:.1%})")
    print(f"  Dev:   {n_dev} ({n_dev/n_total:.1%})")
    print(f"  Test:  {n_test} ({n_test/n_total:.1%})")

    # Create splits
    train_df = df_shuffled.iloc[:n_train]
    dev_df = df_shuffled.iloc[n_train:n_train + n_dev]
    test_df = df_shuffled.iloc[n_train + n_dev:]

    # Save splits
    output_dir = Path("data/splits")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train.parquet"
    dev_path = output_dir / "dev.parquet"
    test_path = output_dir / "test.parquet"

    train_df.to_parquet(train_path, index=False)
    dev_df.to_parquet(dev_path, index=False)
    test_df.to_parquet(test_path, index=False)

    print(f"\nSaved splits to {output_dir}:")
    print(f"  Train: {train_path}")
    print(f"  Dev:   {dev_path}")
    print(f"  Test:  {test_path}")

    # Also save just the case IDs for reference
    train_ids = train_df['id'].tolist()
    dev_ids = dev_df['id'].tolist()
    test_ids = test_df['id'].tolist()

    import json
    splits_info = {
        "seed": RANDOM_SEED,
        "total_cases": n_total,
        "train": {"count": n_train, "ids": train_ids},
        "dev": {"count": n_dev, "ids": dev_ids},
        "test": {"count": n_test, "ids": test_ids},
    }

    splits_json = output_dir / "splits_info.json"
    with open(splits_json, "w") as f:
        json.dump(splits_info, f, indent=2)

    print(f"\nSaved splits info to {splits_json}")

    # Verify no overlap
    train_set = set(train_ids)
    dev_set = set(dev_ids)
    test_set = set(test_ids)

    assert len(train_set & dev_set) == 0, "Train/Dev overlap!"
    assert len(train_set & test_set) == 0, "Train/Test overlap!"
    assert len(dev_set & test_set) == 0, "Dev/Test overlap!"

    print("\n[OK] No overlap between splits verified")

    # Show some statistics
    print(f"\nTrain jurisdictions: {train_df['jurisdiction'].value_counts().to_dict()}")
    print(f"Dev jurisdictions: {dev_df['jurisdiction'].value_counts().to_dict()}")
    print(f"Test jurisdictions: {test_df['jurisdiction'].value_counts().to_dict()}")

    return splits_info


def verify_gold_coverage_in_splits():
    """Verify that gold labels in each split are covered by the statute corpus."""
    from indian_legal_rag.tools import LegalTools

    print("\n" + "="*60)
    print("Verifying gold label coverage in splits...")
    print("="*60)

    # Load statute corpus
    statute_path = Path("data/raw/statute_candidates.parquet")
    statute_df = pd.read_parquet(statute_path)
    statute_ids = set(statute_df['id'].astype(str).tolist())
    print(f"Statute corpus: {len(statute_ids)} unique statute IDs")

    # Load splits
    splits_dir = Path("data/splits")
    for split_name in ["train", "dev", "test"]:
        split_path = splits_dir / f"{split_name}.parquet"
        split_df = pd.read_parquet(split_path)

        # Check gold statute IDs
        all_gold_ids = set()
        for _, row in split_df.iterrows():
            gold_ids = row.get('relevant_statute_ids', [])
            if isinstance(gold_ids, (list, np.ndarray)):
                for gid in gold_ids:
                    if pd.notna(gid) and gid:
                        all_gold_ids.add(str(gid))
            elif pd.notna(gold_ids) and gold_ids:
                all_gold_ids.add(str(gold_ids))

        found = all_gold_ids & statute_ids
        missing = all_gold_ids - statute_ids

        print(f"\n{split_name.upper()} split ({len(split_df)} cases):")
        print(f"  Unique gold statute IDs: {len(all_gold_ids)}")
        print(f"  Found in corpus: {len(found)} ({len(found)/len(all_gold_ids)*100:.1f}%)")
        print(f"  Missing from corpus: {len(missing)} ({len(missing)/len(all_gold_ids)*100:.1f}%)")

        if missing:
            print(f"  Missing examples: {list(missing)[:5]}")


def main():
    print("="*60)
    print("CREATING TRAIN/DEV/TEST SPLITS")
    print("="*60)
    print(f"Random seed: {RANDOM_SEED}")
    print()

    splits_info = create_splits()
    verify_gold_coverage_in_splits()

    print("\n" + "="*60)
    print("SPLIT CREATION COMPLETE")
    print("="*60)
    print("\nTo use the test split for final evaluation:")
    print("  python scripts/run_evaluation.py --split test")
    print("\nTo use the dev split for development:")
    print("  python scripts/run_evaluation.py --split dev")

    return 0


if __name__ == "__main__":
    sys.exit(main())