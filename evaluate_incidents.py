
import pandas as pd

# --------------------------------------------------
# 1. Load the raw dataset (contains ground-truth labels)
# --------------------------------------------------
raw = pd.read_csv("data/raw/polaris_tickets_v2.csv")
raw["created_at"] = pd.to_datetime(raw["created_at"])

# Keep only tickets belonging to known outages
outage_tickets = raw[raw["event_type"] == "outage"].copy()

# Reconstruct each outage's date interval
outage_events = (
    outage_tickets.groupby("event_id")
    .agg(
        start_date=("created_at", "min"),
        end_date=("created_at", "max")
    )
    .reset_index()
)

outage_events["start_date"] = outage_events["start_date"].dt.normalize()
outage_events["end_date"] = outage_events["end_date"].dt.normalize()


# --------------------------------------------------
# 2. Load detected anomaly days and incident episodes
# --------------------------------------------------
detected = pd.read_csv("detected_incidents.csv", parse_dates=["date"])
episodes = pd.read_csv(
    "incident_episodes.csv",
    parse_dates=["start_date", "end_date"]
)

detected_days = set(detected["date"].dt.normalize())


# --------------------------------------------------
# 3. Daily-level evaluation
# --------------------------------------------------
ground_truth_days = set()

for _, event in outage_events.iterrows():
    dates = pd.date_range(
        event["start_date"],
        event["end_date"],
        freq="D"
    )
    ground_truth_days.update(dates)

tp_days = detected_days & ground_truth_days
fp_days = detected_days - ground_truth_days
fn_days = ground_truth_days - detected_days

daily_precision = len(tp_days) / len(detected_days) if detected_days else 0
daily_recall = len(tp_days) / len(ground_truth_days) if ground_truth_days else 0

daily_f1 = (
    2 * daily_precision * daily_recall /
    (daily_precision + daily_recall)
    if daily_precision + daily_recall else 0
)


# --------------------------------------------------
# 4. Event-level evaluation
# --------------------------------------------------
event_matches = []

for _, event in outage_events.iterrows():
    matched_days = [
        day for day in detected_days
        if event["start_date"] <= day <= event["end_date"]
    ]

    event_matches.append({
        "event_id": event["event_id"],
        "start_date": event["start_date"],
        "end_date": event["end_date"],
        "detected": len(matched_days) > 0,
        "matched_anomaly_days": len(matched_days)
    })

event_results = pd.DataFrame(event_matches)

# Check which detected episodes overlap a known outage
episode_matches = []

for _, episode in episodes.iterrows():
    matching_events = []

    for _, event in outage_events.iterrows():
        overlaps = (
            episode["start_date"] <= event["end_date"]
            and episode["end_date"] >= event["start_date"]
        )

        if overlaps:
            matching_events.append(event["event_id"])

    episode_matches.append({
        "incident_id": episode["incident_id"],
        "start_date": episode["start_date"],
        "end_date": episode["end_date"],
        "matched_outages": ", ".join(matching_events) if matching_events else "None",
        "matched": len(matching_events) > 0
    })

episode_results = pd.DataFrame(episode_matches)

event_tp = int(event_results["detected"].sum())
event_fn = len(event_results) - event_tp
event_fp = int((~episode_results["matched"]).sum())

event_precision = (
    event_tp / (event_tp + event_fp)
    if event_tp + event_fp else 0
)

event_recall = (
    event_tp / (event_tp + event_fn)
    if event_tp + event_fn else 0
)

event_f1 = (
    2 * event_precision * event_recall /
    (event_precision + event_recall)
    if event_precision + event_recall else 0
)


# --------------------------------------------------
# 5. Display and save evaluation results
# --------------------------------------------------
print("\n========== DAILY-LEVEL EVALUATION ==========")
print(f"True positive days:  {len(tp_days)}")
print(f"False positive days: {len(fp_days)}")
print(f"False negative days: {len(fn_days)}")
print(f"Precision: {daily_precision:.2%}")
print(f"Recall:    {daily_recall:.2%}")
print(f"F1-score:  {daily_f1:.2%}")

print("\n========== EVENT-LEVEL EVALUATION ==========")
print(f"Known outage events:       {len(outage_events)}")
print(f"Detected outage events:    {event_tp}")
print(f"Missed outage events:      {event_fn}")
print(f"Unmatched detected episodes: {event_fp}")
print(f"Precision: {event_precision:.2%}")
print(f"Recall:    {event_recall:.2%}")
print(f"F1-score:  {event_f1:.2%}")

print("\n========== OUTAGE MATCHING DETAILS ==========")
print(event_results.to_string(index=False))

print("\n========== DETECTED EPISODE MATCHING ==========")
print(episode_results.to_string(index=False))

event_results.to_csv("incident_evaluation_event_matches.csv", index=False)
episode_results.to_csv("incident_evaluation_episode_matches.csv", index=False)

print("\nEvaluation files saved successfully.")
