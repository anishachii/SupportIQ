
import pandas as pd

# --------------------------------------------------
# 1. Load incident data
# --------------------------------------------------

incidents = pd.read_csv("classified_incidents.csv")
summary = pd.read_csv("incident_enrichment_summary.csv")

reports = []

# --------------------------------------------------
# 2. Generate one report per incident
# --------------------------------------------------

for _, incident in incidents.iterrows():

    incident_id = incident["incident_id"]

    details = summary[
        summary["incident_id"] == incident_id
    ]

    if details.empty:
        print(f"Warning: Missing enrichment for {incident_id}")
        continue

    details = details.iloc[0]

    # Incident characteristics
    severity = incident["severity"]
    ticket_count = int(details["ticket_count"])
    duration = int(details["duration_days"])

    topic = details["most_affected_topic"]
    topic_count = int(details["most_affected_topic_count"])

    priority_count = int(details["high_critical_tickets"])
    priority_percentage = details["high_critical_percentage"]

    routing = details["most_affected_routing"]
    routing_count = int(details["most_affected_routing_count"])

    sentiment = details["dominant_sentiment"]

    # --------------------------------------------------
    # 3. Build a factual incident report
    # --------------------------------------------------

    overview = (
        f"{ticket_count} support tickets were recorded "
        f"over {duration} day(s), from "
        f"{details['start_date']} to {details['end_date']}."
    )

    impact = (
        f"The most affected topic was {topic}, "
        f"representing {topic_count} tickets. "
        f"There were {priority_count} high or critical "
        f"priority tickets ({priority_percentage:.2f}%). "
        f"The dominant customer sentiment was {sentiment}."
    )

    operations = (
        f"The most frequent routing destination was "
        f"{routing}, receiving {routing_count} tickets."
    )

    # --------------------------------------------------
    # 4. Generate a recommended action
    # --------------------------------------------------

    if priority_count > 0:
        recommendation = (
            f"Prioritize investigation of {topic}-related "
            f"tickets, starting with high and critical cases. "
            f"The {routing} team should review the affected tickets."
        )
    else:
        recommendation = (
            f"Review the increase in {topic}-related tickets "
            f"and investigate whether it represents a recurring "
            f"support issue."
        )

    # --------------------------------------------------
    # 5. Store the report
    # --------------------------------------------------

    reports.append({
        "incident_id": incident_id,
        "severity": severity,
        "start_date": details["start_date"],
        "end_date": details["end_date"],
        "overview": overview,
        "impact_analysis": impact,
        "operational_analysis": operations,
        "recommended_action": recommendation
    })


# --------------------------------------------------
# 6. Save reports
# --------------------------------------------------

reports_df = pd.DataFrame(reports)

reports_df.to_csv(
    "incident_reports.csv",
    index=False
)

# Also create a readable Markdown report
with open("incident_reports.md", "w", encoding="utf-8") as file:

    file.write("# SupportIQ Incident Reports\n\n")

    for _, report in reports_df.iterrows():

        file.write(f"## {report['incident_id']}\n\n")
        file.write(f"**Severity:** {report['severity']}\n\n")
        file.write(f"**Period:** {report['start_date']} to {report['end_date']}\n\n")

        file.write("### Overview\n")
        file.write(report["overview"] + "\n\n")

        file.write("### Impact Analysis\n")
        file.write(report["impact_analysis"] + "\n\n")

        file.write("### Operational Analysis\n")
        file.write(report["operational_analysis"] + "\n\n")

        file.write("### Recommended Action\n")
        file.write(report["recommended_action"] + "\n\n")

        file.write("---\n\n")


# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

print(f"Generated reports: {len(reports_df)}")

for _, report in reports_df.iterrows():

    print(f"\n========== {report['incident_id']} ==========")
    print("Severity:", report["severity"])
    print("Overview:", report["overview"])
    print("Impact:", report["impact_analysis"])
    print("Operations:", report["operational_analysis"])
    print("Recommended action:", report["recommended_action"])

print("\nFiles saved:")
print("- incident_reports.csv")
print("- incident_reports.md")
