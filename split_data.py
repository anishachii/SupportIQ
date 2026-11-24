
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold


# Load prepared dataset
df = pd.read_csv("data/processed/prepared_tickets.csv")

targets = ["topic", "priority", "sentiment", "routing"]

output_dir = Path("data/processed/splits")
output_dir.mkdir(parents=True, exist_ok=True)


# Normalize ticket text to identify duplicate groups
df["group_key"] = (
    df["text"]
    .fillna("")
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

print("Total tickets:", len(df))
print("Unique text groups:", df["group_key"].nunique())


for target in targets:

    print("\n" + "=" * 50)
    print("SPLITTING:", target.upper())
    print("=" * 50)

    # First split: 90% train+validation, 10% test
    outer_splitter = StratifiedGroupKFold(
        n_splits=10,
        shuffle=True,
        random_state=42
    )

    trainval_idx, test_idx = next(
        outer_splitter.split(
            df,
            df[target],
            groups=df["group_key"]
        )
    )

    trainval_df = df.iloc[trainval_idx].copy()
    test_df = df.iloc[test_idx].copy()

    # Second split: 80% train, 10% validation overall
    inner_splitter = StratifiedGroupKFold(
        n_splits=9,
        shuffle=True,
        random_state=42
    )

    train_idx, val_idx = next(
        inner_splitter.split(
            trainval_df,
            trainval_df[target],
            groups=trainval_df["group_key"]
        )
    )

    train_df = trainval_df.iloc[train_idx].copy()
    val_df = trainval_df.iloc[val_idx].copy()

    # Remove temporary grouping column
    for split_df in [train_df, val_df, test_df]:
        split_df.drop(columns=["group_key"], inplace=True)

    # Save datasets
    train_df.to_csv(
        output_dir / f"{target}_train.csv",
        index=False
    )

    val_df.to_csv(
        output_dir / f"{target}_validation.csv",
        index=False
    )

    test_df.to_csv(
        output_dir / f"{target}_test.csv",
        index=False
    )

    print("Training:", len(train_df))
    print("Validation:", len(val_df))
    print("Testing:", len(test_df))


print("\nGROUP-BASED DATA SPLITTING COMPLETED")
