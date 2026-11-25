
import pandas as pd

# Load datasets
tickets = pd.read_csv("data/processed/prepared_tickets.csv")
incidents = pd.read_csv("classified_incidents.csv")

# Prepare dates
tickets["created_at"] = pd.to_datetime(tickets["created_at"])
tickets["ticket_date"] = tickets["created_at"].dt.normalize()

incidents["start_date"] = pd.to_datetime(incidents["start_date"]).dt.normalize()
incidents["end_date"] = pd.to_datetime(incidents["end_date"]).dt.normalize()

# Normalize text columns
for col in ["priority", "topic", "routing", "sentiment"]:
    tickets[col] = tickets[col].fillna("").astype(str).str.strip().str.lower()

priority_order = {
    "critical": 0,
    "high": 1,
    "medium": 2,
    "low": 3
}

evidence = []

for _, incident in incidents.iterrows():

    incident_id = incident["incident_id"]

    # Select tickets within the incident period
    incident_tickets = tickets[
        (tickets["ticket_date"] >= incident["start_date"]) &
        (tickets["ticket_date"] <= incident["end_date"])
    ].copy()

    if incident_tickets.empty:
        print(f"Warning: No tickets found for {incident_id}")
        continue

    incident_tickets["priority_rank"] = (
        incident_tickets["priority"].map(priority_order).fillna(4)
    )

    # Identify the dominant topic
    dominant_topic = (
        incident_tickets["topic"].replace("", pd.NA).mode()
    )

    dominant_topic = (
        dominant_topic.iloc[0] if not dominant_topic.empty else "unknown"
    )

    selected = []

    def add_evidence(candidate, reason):
        if len(selected) >= 3:
            return

        ticket_id = candidate["ticket_id"]

        if ticket_id in [item["ticket_id"] for item in selected]:
            return

        selected.append({
            "incident_id": incident_id,
            "incident_severity": incident["severity"],
            "dominant_topic": dominant_topic,
            "evidence_reason": reason,
            "ticket_id": ticket_id,
            "created_at": candidate["created_at"],
            "topic": candidate["topic"],
            "priority": candidate["priority"],
            "sentiment": candidate["sentiment"],
            "routing": candidate["routing"],
            "text": candidate["text"]
        })

    # 1. Preserve security-related tickets first
    security_tickets = incident_tickets[
        incident_tickets["routing"].str.contains(
            "security_incident", na=False
        )
    ].sort_values(["priority_rank", "created_at"])

    for _, ticket in security_tickets.iterrows():
        add_evidence(ticket, "Security-related exception")

    # 2. Include a critical ticket outside the dominant topic
    critical_outliers = incident_tickets[
        (incident_tickets["priority"] == "critical") &
        (incident_tickets["topic"] != dominant_topic)
    ].sort_values(["priority_rank", "created_at"])

    for _, ticket in critical_outliers.iterrows():
        add_evidence(ticket, "Critical ticket outside dominant topic")
        break

    # 3. Prioritize tickets from the dominant topic
    dominant_tickets = incident_tickets[
        incident_tickets["topic"] == dominant_topic
    ].sort_values(["priority_rank", "created_at"])

    for _, ticket in dominant_tickets.iterrows():
        add_evidence(ticket, "Dominant topic; prioritized by severity")

    # 4. Fill remaining places with other high-priority tickets
    remaining_tickets = incident_tickets.sort_values(
        ["priority_rank", "created_at"]
    )

    for _, ticket in remaining_tickets.iterrows():
        add_evidence(ticket, "Additional incident evidence")

    evidence.extend(selected)

# Create output
evidence_df = pd.DataFrame(evidence)

print("IMPROVED INCIDENT EVIDENCE EXTRACTION")
print("=" * 50)
print(f"Incidents processed: {incidents['incident_id'].nunique()}")
print(f"Evidence tickets: {len(evidence_df)}")

if not evidence_df.empty:
    print("\nEvidence per incident:")
    print(evidence_df.groupby("incident_id").size())

    print("\nEvidence selection reasons:")
    print(evidence_df["evidence_reason"].value_counts())

    evidence_df.to_csv("incident_ticket_evidence.csv", index=False)
    print("\nSaved: incident_ticket_evidence.csv")
else:
    print("\nERROR: No evidence was extracted. Check incident dates and ticket dates.")
