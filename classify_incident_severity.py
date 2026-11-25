
import pandas as pd

# ==========================================
# 1. LOAD INCIDENT EPISODES
# ==========================================

episodes = pd.read_csv("incident_episodes.csv")

# ==========================================
# 2. CLASSIFY INCIDENT SEVERITY
# ==========================================

def classify_severity(row):

    peak = row["peak_tickets"]
    duration = row["duration_days"]

    # Critical: extremely high ticket volume
    if peak >= 200:
        return "Critical"

    # High: high ticket volume or long duration
    elif peak >= 100 or duration >= 4:
        return "High"

    # Medium: moderate ticket volume
    elif peak >= 50:
        return "Medium"

    # Low: relatively small incident
    else:
        return "Low"


episodes["severity"] = episodes.apply(
    classify_severity,
    axis=1
)

# ==========================================
# 3. DISPLAY RESULTS
# ==========================================

print("SUPPORTIQ - INCIDENT SEVERITY")
print("-----------------------------")

print(episodes[
    [
        "incident_id",
        "start_date",
        "end_date",
        "duration_days",
        "peak_tickets",
        "severity"
    ]
].to_string(index=False))

# ==========================================
# 4. SEVERITY SUMMARY
# ==========================================

print("\nSEVERITY DISTRIBUTION")
print("---------------------")

print(episodes["severity"].value_counts())

# ==========================================
# 5. SAVE RESULTS
# ==========================================

episodes.to_csv("classified_incidents.csv", index=False)

print("\nResults saved to classified_incidents.csv")
