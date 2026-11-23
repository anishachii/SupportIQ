
import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/polaris_tickets_v2.csv")

# Convert date column
df["created_at"] = pd.to_datetime(df["created_at"])

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)

print("Total tickets:", len(df))
print("Total columns:", len(df.columns))
print("Date range:", df["created_at"].min(), "to", df["created_at"].max())

# Check duplicate tickets
print("\nDuplicate ticket IDs:", df["ticket_id"].duplicated().sum())

# Check empty ticket bodies
print("Empty ticket bodies:", df["body"].isna().sum())

# Classification label distributions
labels = ["topic", "priority", "sentiment", "routing"]

for column in labels:
    print("\n" + "=" * 50)
    print("DISTRIBUTION:", column.upper())
    print("=" * 50)

    print(df[column].value_counts().to_string())
    print("\nPercentages:")
    print((df[column].value_counts(normalize=True) * 100).round(2).to_string())

# Event information
print("\n" + "=" * 50)
print("INCIDENT INFORMATION")
print("=" * 50)

print("Tickets with event ID:", df["event_id"].notna().sum())
print("Number of event IDs:", df["event_id"].nunique())

print("\nEvent types:")
print(df["event_type"].value_counts(dropna=False).to_string())

print("\nINSPECTION COMPLETED")
