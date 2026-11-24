
import pandas as pd
from pathlib import Path

splits_dir = Path("data/processed/splits")

targets = ["topic", "priority", "sentiment", "routing"]


for target in targets:

    print("\n" + "=" * 55)
    print("DATA LEAKAGE AUDIT:", target.upper())
    print("=" * 55)

    train_df = pd.read_csv(
        splits_dir / f"{target}_train.csv"
    )

    test_df = pd.read_csv(
        splits_dir / f"{target}_test.csv"
    )

    # Normalize text for reliable comparison
    train_text = (
        train_df["text"]
        .fillna("")
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    test_text = (
        test_df["text"]
        .fillna("")
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    # Check exact text overlap between train and test
    train_set = set(train_text)
    test_set = set(test_text)

    overlap = train_set.intersection(test_set)

    print("Training rows:", len(train_df))
    print("Testing rows:", len(test_df))
    print("Unique training texts:", len(train_set))
    print("Unique testing texts:", len(test_set))
    print("Exact text overlap:", len(overlap))

    # Check whether duplicate texts have conflicting labels
    combined = pd.concat([
        train_df[["text", target]],
        test_df[["text", target]]
    ])

    combined["normalized_text"] = (
        combined["text"]
        .fillna("")
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    label_counts = combined.groupby(
        "normalized_text"
    )[target].nunique()

    conflicts = (label_counts > 1).sum()

    print("Texts with conflicting labels:", conflicts)

    # Display a few overlapping examples
    if overlap:
        print("\nExamples of overlapping texts:")

        for example in list(overlap)[:3]:
            print("-", example[:200])

    else:
        print("No exact text overlap detected.")


print("\nDATA LEAKAGE AUDIT COMPLETED")
