
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# 1. LOAD DATA
# ==================================================

df = pd.read_csv("data/processed/prepared_tickets.csv")

# Convert timestamps to datetime
df["created_at"] = pd.to_datetime(df["created_at"])

# Extract calendar date
df["date"] = df["created_at"].dt.date


# ==================================================
# 2. DAILY TICKET VOLUME
# ==================================================

# Count total tickets per day
daily_volume = df.groupby("date").size()

# Count tickets per day and topic
daily_topic_volume = (
    df.groupby(["date", "topic"])
    .size()
    .unstack(fill_value=0)
)


# ==================================================
# 3. DISPLAY DATASET OVERVIEW
# ==================================================

print("DATASET OVERVIEW")
print("----------------")
print("Total tickets:", len(df))
print("Date range:", df["created_at"].min(), "to", df["created_at"].max())
print("Number of days:", daily_volume.shape[0])


# ==================================================
# 4. DAILY TICKET VOLUME STATISTICS
# ==================================================

print("\nDAILY TICKET VOLUME")
print("-------------------")
print(daily_volume.describe().round(2))


# ==================================================
# 5. DAILY VOLUME BY TOPIC
# ==================================================

print("\nDAILY VOLUME BY TOPIC")
print("---------------------")
print(daily_topic_volume.describe().round(2))


# ==================================================
# 6. FIRST 10 DAYS
# ==================================================

print("\nFIRST 10 DAYS")
print("-------------")
print(daily_volume.head(10))


# ==================================================
# 7. AVAILABLE TOPICS
# ==================================================

print("\nTOPICS")
print("------")
print(daily_topic_volume.columns.tolist())


# ==================================================
# 8. VISUALIZE DAILY TICKET VOLUME
# ==================================================

plt.figure(figsize=(15, 5))

plt.plot(
    daily_volume.index,
    daily_volume.values,
    linewidth=1
)

plt.title("Daily Support Ticket Volume")
plt.xlabel("Date")
plt.ylabel("Number of Tickets")
plt.grid(True)
plt.xticks(rotation=45)

plt.tight_layout()

# Save chart
plt.savefig("daily_ticket_volume.png", dpi=150)

# Display chart
plt.show()

print("\nChart saved as daily_ticket_volume.png")
print("\nINSPECTION COMPLETED")
