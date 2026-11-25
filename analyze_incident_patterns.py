
import pandas as pd
import re
from collections import Counter

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

tickets = pd.read_csv("data/processed/prepared_tickets.csv")
incidents = pd.read_csv("classified_incidents.csv")

tickets["created_at"] = pd.to_datetime(tickets["created_at"])
tickets["ticket_date"] = tickets["created_at"].dt.normalize()

incidents["start_date"] = pd.to_datetime(incidents["start_date"]).dt.normalize()
incidents["end_date"] = pd.to_datetime(incidents["end_date"]).dt.normalize()

# Normalize categorical columns
for col in ["topic", "priority", "routing", "sentiment"]:
    tickets[col] = tickets[col].fillna("unknown").astype(str).str.strip().str.lower()

tickets["text"] = tickets["text"].fillna("").astype(str)

# --------------------------------------------------
# 2. Keyword extraction
# --------------------------------------------------

stopwords = {
    "the", "and", "for", "with", "this", "that", "from",
    "have", "has", "had", "was", "were", "are", "is",
    "not", "but", "our", "your", "their", "they", "them",
    "you", "can", "could", "would", "should", "will",
    "when", "where", "what", "why", "how", "into",
    "after", "before", "again", "please", "need", "unable",
    "issue", "problem", "help", "support", "ticket"
}

def extract_keywords(texts, limit=8):
    words = []

    for text in texts:
        tokens = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())

        for word in tokens:
            if word not in stopwords:
                words.append(word)

    return Counter(words).most_common(limit)


def top_category(series):
    counts = series[series != "unknown"].value_counts()

    if counts.empty:
        return "unknown", 0

    return counts.index[0], int(counts.iloc[0])


# --------------------------------------------------
# 3. Analyze every incident
# --------------------------------------------------

results = []

for _, incident in incidents.iterrows():

    incident_id = incident["incident_id"]

    incident_tickets = tickets[
        (tickets["ticket_date"] >= incident["start_date"]) &
        (tickets["ticket_date"] <= incident["end_date"])
    ].copy()

    if incident_tickets.empty:
        print(f"Warning: No tickets found for {incident_id}")
        continue

    total = len(incident_tickets)

    # Main categories
    dominant_topic, topic_count = top_category(incident_tickets["topic"])
    dominant_routing, routing_count = top_category(incident_tickets["routing"])
    dominant_sentiment, sentiment_count = top_category(
        incident_tickets["sentiment"]
    )

    # Priority distribution
    priority_counts = incident_tickets["priority"].value_counts()

    critical_count = int(priority_counts.get("critical", 0))
    high_count = int(priority_counts.get("high", 0))

    # Repeated keywords in ticket descriptions
    keywords = extract_keywords(incident_tickets["text"])

    keyword_summary = ", ".join(
        [f"{word} ({count})" for word, count in keywords]
    )

    # Calculate percentages
    topic_share = round(topic_count / total * 100, 1)
    routing_share = round(routing_count / total * 100, 1)

    # Build a cautious investigation hypothesis
    hypothesis = (
        f"Tickets are primarily associated with {dominant_topic} "
        f"({topic_share}% of incident tickets). "
        f"The most common routing category is {dominant_routing} "
        f"({routing_share}%)."
    )

    if keywords:
        hypothesis += (
            f" Frequently repeated terms include: "
            f"{', '.join([word for word, count in keywords[:5]])}."
        )

    hypothesis += (
        " These patterns suggest an area for technical investigation; "
        "they do not establish the underlying technical cause."
    )

    results.append({
        "incident_id": incident_id,
        "severity": incident["severity"],
        "start_date": incident["start_date"].date(),
        "end_date": incident["end_date"].date(),
        "total_tickets": total,
        "dominant_topic": dominant_topic,
        "topic_share_pct": topic_share,
        "dominant_routing": dominant_routing,
        "routing_share_pct": routing_share,
        "dominant_sentiment": dominant_sentiment,
        "critical_tickets": critical_count,
        "high_tickets": high_count,
        "repeated_keywords": keyword_summary,
        "suspected_root_cause": hypothesis
    })


# --------------------------------------------------
# 4. Save investigation results
# --------------------------------------------------

analysis_df = pd.DataFrame(results)

analysis_df.to_csv(
    "incident_root_cause_analysis.csv",
    index=False
)

# Create a readable Markdown report
with open("incident_root_cause_report.md", "w", encoding="utf-8") as file:

    file.write("# Incident Root-Cause Investigation\n\n")

    file.write(
        "This report identifies recurring patterns and investigation "
        "hypotheses from support tickets. These are not confirmed "
        "technical root causes.\n\n"
    )

    for _, row in analysis_df.iterrows():

        file.write(f"## {row['incident_id']} — {row['severity']}\n\n")
        file.write(
            f"- **Period:** {row['start_date']} to {row['end_date']}\n"
        )
        file.write(f"- **Total tickets:** {row['total_tickets']}\n")
        file.write(
            f"- **Dominant topic:** {row['dominant_topic']} "
            f"({row['topic_share_pct']}%)\n"
        )
        file.write(
            f"- **Most common routing:** {row['dominant_routing']} "
            f"({row['routing_share_pct']}%)\n"
        )
        file.write(
            f"- **Dominant sentiment:** {row['dominant_sentiment']}\n"
        )
        file.write(f"- **Critical tickets:** {row['critical_tickets']}\n")
        file.write(f"- **High tickets:** {row['high_tickets']}\n")
        file.write(
            f"- **Repeated keywords:** {row['repeated_keywords']}\n\n"
        )
        file.write(
            f"**Investigation hypothesis:** "
            f"{row['suspected_root_cause']}\n\n"
        )
        file.write("---\n\n")


# --------------------------------------------------
# 5. Display summary
# --------------------------------------------------

print("INCIDENT ROOT-CAUSE INVESTIGATION")
print("=" * 55)

print(f"Incidents analyzed: {len(analysis_df)}")
print(f"Total tickets analyzed: {analysis_df['total_tickets'].sum()}")

print("\nIncident analysis:")
print(
    analysis_df[
        [
            "incident_id",
            "severity",
            "total_tickets",
            "dominant_topic",
            "topic_share_pct",
            "dominant_routing"
        ]
    ].to_string(index=False)
)

print("\nSaved files:")
print("- incident_root_cause_analysis.csv")
print("- incident_root_cause_report.md")
