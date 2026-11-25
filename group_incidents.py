
import pandas as pd

# ==================================================
# 1. LOAD DETECTED ANOMALIES
# ==================================================

incidents = pd.read_csv(
    "detected_incidents.csv",
    parse_dates=["date"]
)

incidents = incidents.sort_values("date")

# ==================================================
# 2. IDENTIFY CONSECUTIVE INCIDENT DAYS
# ==================================================

# Calculate the gap between consecutive anomaly dates
incidents["date_gap"] = incidents["date"].diff().dt.days

# A new incident starts when the gap is greater than one day
incidents["new_episode"] = (
    incidents["date_gap"].isna() |
    (incidents["date_gap"] > 1)
)

# Assign an incident ID to each episode
incidents["incident_id"] = (
    incidents["new_episode"].cumsum()
    .map(lambda x: f"INC-{x:03d}")
)

# ==================================================
# 3. SUMMARIZE INCIDENT EPISODES
# ==================================================

episodes = incidents.groupby("incident_id").agg(
    start_date=("date", "min"),
    end_date=("date", "max"),
    duration_days=("date", "count"),
    total_tickets=("daily_tickets", "sum"),
    peak_tickets=("daily_tickets", "max"),
    average_tickets=("daily_tickets", "mean")
).reset_index()

# ==================================================
# 4. DISPLAY RESULTS
# ==================================================

print("SUPPORTIQ - INCIDENT EPISODES")
print("-----------------------------")

print("Total anomalous days:", len(incidents))
print("Total incident episodes:", len(episodes))

print("\nINCIDENT SUMMARY")
print("----------------")

print(episodes.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# ==================================================
# 5. SAVE RESULTS
# ==================================================

episodes.to_csv("incident_episodes.csv", index=False)

print("\nResults saved to incident_episodes.csv")
