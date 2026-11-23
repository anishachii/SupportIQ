
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Load prepared dataset
df = pd.read_csv("data/processed/prepared_tickets.csv")

# 2. Define our four classification targets
targets = ["topic", "priority", "sentiment", "routing"]

# 3. Create output folder
output_dir = Path("data/processed/splits")
output_dir.mkdir(parents=True, exist_ok=True)

# 4. Create separate splits for each target
for target in targets:

    # First: 80% training, 20% temporary
    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df[target]
    )

    # Second: divide temporary data into 10% validation and 10% testing
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df[target]
    )

    # 5. Save the three datasets
    train_df.to_csv(output_dir / f"{target}_train.csv", index=False)
    val_df.to_csv(output_dir / f"{target}_validation.csv", index=False)
    test_df.to_csv(output_dir / f"{target}_test.csv", index=False)

    print(f"\nTARGET: {target}")
    print("Training:", len(train_df))
    print("Validation:", len(val_df))
    print("Testing:", len(test_df))

print("\nDATA SPLITTING COMPLETED")
print("Files saved in:", output_dir)
