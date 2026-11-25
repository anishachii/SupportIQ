
import pandas as pd

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

tickets = pd.read_csv("data/processed/prepared_tickets.csv")
incidents = pd.read_csv("incident_episodes.csv")

tickets["created_at"] = pd.to_datetime(tickets["created_at"])
tickets["ticket_date"] = tickets["created_at"].dt.normalize()

incidents["start_date"] = pd.to_datetime(incidents["start_date"])
incidents["end_date"] = pd.to_datetime(incidents["end_date"])


# --------------------------------------------------
# 2. Enrich every incident
# --------------------------------------------------

summary_results = []
breakdown_results = []

categories = ["topic", "priority", "sentiment", "routing"]

for _, incident in incidents.iterrows():

    incident_id = incident["incident_id"]
    start_date = incident["start_date"].normalize()
    end_date = incident["end_date"].normalize()

    # Select tickets created during this incident
    incident_tickets = tickets[
        (tickets["ticket_date"] >= start_date) &
        (tickets["ticket_date"] <= end_date)
    ].copy()

    ticket_count = len(incident_tickets)

    if ticket_count == 0:
        print(f"Warning: No tickets found for {incident_id}")
        continue

    # --------------------------------------------------
    # 3. Analyze each categorical variable
    # --------------------------------------------------

    distributions = {}

    for category in categories:

        counts = incident_tickets[category].value_counts()
        percentages = incident_tickets[category].value_counts(
            normalize=True
        ) * 100

        distributions[category] = counts

        for value, count in counts.items():

            breakdown_results.append({
                "incident_id": incident_id,
                "category": category,
                "value": value,
                "ticket_count": int(count),
                "percentage": round(percentages[value], 2)
            })

    # --------------------------------------------------
    # 4. Extract important incident characteristics
    # --------------------------------------------------

    topic_counts = distributions["topic"]
    priority_counts = distributions["priority"]
    routing_counts = distributions["routing"]

    high_critical = (
        priority_counts.get("high", 0) +
        priority_counts.get("critical", 0)
    )

    summary_results.append({
        "incident_id": incident_id,
        "start_date": start_date.date(),
        "end_date": end_date.date(),
        "duration_days": incident["duration_days"],
        "ticket_count": ticket_count,
        "detector_ticket_count": incident["total_tickets"],
        "most_affected_topic": topic_counts.idxmax(),
        "most_affected_topic_count": int(topic_counts.max()),
        "high_critical_tickets": int(high_critical),
        "high_critical_percentage": round(
            high_critical / ticket_count * 100, 2
        ),
        "most_affected_routing": routing_counts.idxmax(),
        "most_affected_routing_count": int(routing_counts.max()),
        "dominant_sentiment": distributions["sentiment"].idxmax()
    })


# --------------------------------------------------
# 5. Save enrichment results
# --------------------------------------------------

summary = pd.DataFrame(summary_results)
breakdown = pd.DataFrame(breakdown_results)

summary.to_csv("incident_enrichment_summary.csv", index=False)
breakdown.to_csv("incident_enrichment_breakdown.csv", index=False)


# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

print("\n========== INCIDENT ENRICHMENT SUMMARY ==========")
print(summary.to_string(index=False))

print("\n========== TICKET COUNT VALIDATION ==========")

summary["ticket_count_difference"] = (
    summary["ticket_count"] - summary["detector_ticket_count"]
)

print(summary[[
    "incident_id",
    "ticket_count",
    "detector_ticket_count",
    "ticket_count_difference"
]].to_string(index=False))

print("\n========== ENRICHMENT COMPLETE ==========")
print("Files saved:")
print("- incident_enrichment_summary.csv")
print("- incident_enrichment_breakdown.csv")
