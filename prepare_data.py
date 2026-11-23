
import pandas as pd
from pathlib import Path

# 1. Load the original dataset
input_path = "data/raw/polaris_tickets_v2.csv"
df = pd.read_csv(input_path)

print("Original dataset:", df.shape)

# 2. Convert missing subjects into empty strings
df["subject"] = df["subject"].fillna("")

# 3. Combine subject and body into one text column
df["text"] = (
    df["subject"].astype(str).str.strip()
    + " "
    + df["body"].astype(str).str.strip()
).str.strip()

# 4. Keep the text and classification labels
prepared_df = df[
    ["ticket_id", "created_at", "text",
     "topic", "priority", "sentiment", "routing"]
].copy()

# 5. Remove empty text or missing labels
labels = ["topic", "priority", "sentiment", "routing"]

prepared_df = prepared_df.dropna(subset=labels)
prepared_df = prepared_df[
    prepared_df["text"].str.strip().ne("")
].copy()

# 6. Convert date to datetime
prepared_df["created_at"] = pd.to_datetime(
    prepared_df["created_at"]
)

# 7. Save the prepared dataset
output_path = Path("data/processed/prepared_tickets.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

prepared_df.to_csv(output_path, index=False)

# 8. Display results
print("\nPREPROCESSING COMPLETED")
print("Prepared dataset:", prepared_df.shape)
print("Missing values:\n", prepared_df.isnull().sum())
print("\nExample prepared ticket:")
print(prepared_df["text"].iloc[0])
print("\nSaved to:", output_path)
