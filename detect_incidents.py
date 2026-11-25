
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==================================================
# 1. LOAD DATA
# ==================================================

df = pd.read_csv("data/processed/prepared_tickets.csv")

df["created_at"] = pd.to_datetime(df["created_at"])
df["date"] = df["created_at"].dt.floor("D")

# ==================================================
# 2. CALCULATE DAILY TICKET VOLUME
# ==================================================

daily_volume = df.groupby("date").size()

# Ensure a continuous daily time series
daily_volume = daily_volume.asfreq("D", fill_value=0)

# ==================================================
# 3. CALCULATE ROLLING BASELINE
# ==================================================

WINDOW = 28

# Use only the previous 28 days
previous_volume = daily_volume.shift(1)

# Rolling median
rolling_median = previous_volume.rolling(WINDOW).median()

# Rolling Median Absolute Deviation (MAD)
rolling_mad = previous_volume.rolling(WINDOW).apply(
    lambda x: np.median(np.abs(x - np.median(x))),
    raw=True
)

# Convert MAD into a robust estimate of standard deviation
robust_std = 1.4826 * rolling_mad

# Anomaly threshold
threshold = rolling_median + (3 * robust_std)

# ==================================================
# 4. DETECT POTENTIAL INCIDENTS
# ==================================================

results = pd.DataFrame({
    "daily_tickets": daily_volume,
    "rolling_median": rolling_median,
    "threshold": threshold
})

results["is_anomaly"] = (
    results["daily_tickets"] > results["threshold"]
)

# Remove the initial days without a complete baseline
results = results.dropna()

incidents = results[results["is_anomaly"]].copy()

# ==================================================
# 5. DISPLAY RESULTS
# ==================================================

print("INCIDENT DETECTION RESULTS")
print("--------------------------")

print("Days evaluated:", len(results))
print("Potential incident days:", len(incidents))

print("\nDETECTED ANOMALIES")
print("------------------")

if len(incidents) > 0:
    print(incidents.round(2).to_string())
else:
    print("No anomalies detected.")

# ==================================================
# 6. SAVE RESULTS
# ==================================================

incidents.to_csv(
    "detected_incidents.csv",
    index_label="date"
)

# ==================================================
# 7. VISUALIZE DETECTED INCIDENTS
# ==================================================

plt.figure(figsize=(15, 6))

plt.plot(
    results.index,
    results["daily_tickets"],
    label="Daily ticket volume",
    linewidth=1
)

plt.plot(
    results.index,
    results["threshold"],
    label="Anomaly threshold",
    linestyle="--"
)

plt.scatter(
    incidents.index,
    incidents["daily_tickets"],
    label="Potential incidents",
    marker="o"
)

plt.title("SupportIQ - Emerging Incident Detection")
plt.xlabel("Date")
plt.ylabel("Number of Tickets")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("incident_detection_results.png", dpi=150)
plt.show()

print("\nResults saved to detected_incidents.csv")
print("Chart saved to incident_detection_results.png")
