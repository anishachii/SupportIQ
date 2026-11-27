
import pandas as pd
import requests
import json
import os
import sys

from rag_retrieval import retrieve_solutions

# --------------------------------------------------
# Configuration
# --------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3:latest"

INCIDENT_ID = sys.argv[1] if len(sys.argv) > 1 else "INC-011"

# --------------------------------------------------
# 1. Load incident data
# --------------------------------------------------

analysis_df = pd.read_csv("incident_root_cause_analysis.csv")
evidence_df = pd.read_csv("incident_ticket_evidence.csv")

incident_analysis = analysis_df[
    analysis_df["incident_id"] == INCIDENT_ID
]

incident_evidence = evidence_df[
    evidence_df["incident_id"] == INCIDENT_ID
]

if incident_analysis.empty:
    raise ValueError(f"Incident {INCIDENT_ID} not found.")

if incident_evidence.empty:
    raise ValueError(f"No evidence found for {INCIDENT_ID}.")

incident = incident_analysis.iloc[0].to_dict()

# --------------------------------------------------
# 2. Prepare representative ticket evidence
# --------------------------------------------------

evidence = []

for _, ticket in incident_evidence.iterrows():

    evidence.append({
        "ticket_id": str(ticket["ticket_id"]),
        "topic": str(ticket["topic"]),
        "priority": str(ticket["priority"]),
        "sentiment": str(ticket["sentiment"]),
        "routing": str(ticket["routing"]),
        "evidence_reason": str(ticket["evidence_reason"]),
        "description": str(ticket["text"])[:1200]
    })

# --------------------------------------------------
# 3. Retrieve relevant knowledge using RAG
# --------------------------------------------------

print(f"\nRetrieving internal knowledge for {INCIDENT_ID}...")

ticket_text = "\n".join(
    item["description"] for item in evidence
)

retrieved_articles = retrieve_solutions(
    ticket_text,
    top_k=3
)

print(f"Knowledge articles retrieved: {len(retrieved_articles)}")

for article in retrieved_articles:
    print(
        f"- {article['title']} "
        f"(distance: {article['cosine_distance']})"
    )

# --------------------------------------------------
# 4. Prepare complete incident context
# --------------------------------------------------

incident_context = {
    "incident_id": INCIDENT_ID,
    "severity": str(incident["severity"]),
    "total_tickets": int(incident["total_tickets"]),
    "period": {
        "start": str(incident["start_date"]),
        "end": str(incident["end_date"])
    },
    "dominant_topic": str(incident["dominant_topic"]),
    "topic_share_pct": float(incident["topic_share_pct"]),
    "dominant_routing": str(incident["dominant_routing"]),
    "dominant_sentiment": str(incident["dominant_sentiment"]),
    "critical_tickets": int(incident["critical_tickets"]),
    "high_tickets": int(incident["high_tickets"]),
    "existing_hypothesis": str(incident["suspected_root_cause"]),
    "representative_tickets": evidence,
    "retrieved_knowledge": retrieved_articles
}

# --------------------------------------------------
# 5. Construct grounded investigation prompt
# --------------------------------------------------

prompt = f"""
You are an AI Support Incident Investigator.

Analyze the incident using the supplied ticket statistics,
representative ticket evidence, and retrieved internal knowledge.

INCIDENT DATA:
{json.dumps(incident_context, indent=2, ensure_ascii=False, default=str)}

IMPORTANT RULES:

1. Separate observed facts from hypotheses.
2. Use ticket IDs when discussing ticket evidence.
3. Use retrieved knowledge articles to generate specific
   troubleshooting recommendations.
4. Explain why each recommendation is relevant.
5. Do not claim that a knowledge-base article proves the
   actual root cause.
6. Do not invent technical errors, logs, or system failures.
7. If evidence is insufficient, explicitly state that the
   root cause remains undetermined.
8. Prioritize the most relevant knowledge articles.
9. Distinguish confirmed customer impact from inferred impact.
10. Use only the supplied ticket evidence and retrieved articles.
11. Never claim financial loss, revenue loss, or business damage
    unless explicitly supported by the supplied ticket evidence.
12. Customer impact must describe only what customers explicitly
    report or what can be directly established from the evidence.
13. Recommendations must be prioritized according to the actual
    symptoms described in the representative tickets.
14. Do not recommend troubleshooting steps from an article
    addressing symptoms that are not present in the evidence,
    unless clearly identified as a secondary diagnostic check.
15. Never invent missing technical information such as API errors,
    server failures, logs, or infrastructure problems.
16. The limitations field must never be empty. Identify at least
    two relevant limitations when technical evidence is missing,
    such as unavailable application logs, API responses,
    infrastructure metrics, or connector synchronization logs.
17. Clearly distinguish between confirmed facts, suspected causes,
    and technical information that still needs investigation.

For recommended_actions:
- Provide 2 to 4 relevant investigation steps.
- Prioritize actions addressing symptoms explicitly reported.
- Include secondary checks only when justified by the evidence.
- Each step must include:
  * action
  * reason
  * supporting_knowledge_article
- Base these actions on the retrieved article solutions.
- Do not imply that these checks have already been performed.

For supporting_ticket_evidence:
- Preserve the actual ticket IDs.
- Describe what each ticket explicitly reports.
- Do not invent additional ticket details.

For relevant_knowledge:
- Include the article ID and title.
- Explain why the article is relevant.

For limitations:
- Never return an empty list.
- Identify missing evidence that prevents confirmation of the root cause.
- Do not invent missing information.

Return ONLY valid JSON with these fields:

{{
    "incident_summary": "...",
    "observed_facts": [
        {{"fact": "..."}}
    ],
    "suspected_root_cause": "...",
    "supporting_ticket_evidence": [
        {{
            "ticket_id": "...",
            "description": "..."
        }}
    ],
    "relevant_knowledge": [
        {{
            "id": "...",
            "title": "...",
            "reason": "..."
        }}
    ],
    "customer_impact": "...",
    "recommended_actions": [
        {{
            "action": "...",
            "reason": "...",
            "supporting_knowledge_article": "..."
        }}
    ],
    "confidence": "Low/Medium/High",
    "confidence_explanation": "...",
    "limitations": []
}}
"""

# --------------------------------------------------
# 6. Call Ollama
# --------------------------------------------------

print(f"\nInvestigating {INCIDENT_ID} with {MODEL}...")

response = requests.post(
    OLLAMA_URL,
    json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.1,
            "num_ctx": 4096
        }
    },
    timeout=300
)

response.raise_for_status()

llm_response = response.json()["response"]
investigation = json.loads(llm_response)

# --------------------------------------------------
# 7. Validate investigation output
# --------------------------------------------------

required_fields = [
    "incident_summary",
    "observed_facts",
    "suspected_root_cause",
    "supporting_ticket_evidence",
    "relevant_knowledge",
    "customer_impact",
    "recommended_actions",
    "confidence",
    "confidence_explanation",
    "limitations"
]

missing_fields = [
    field for field in required_fields
    if field not in investigation
]

if missing_fields:
    raise ValueError(
        f"Investigation output is missing fields: {missing_fields}"
    )

# --------------------------------------------------
# 8. Save investigation results
# --------------------------------------------------

os.makedirs("ai_investigations", exist_ok=True)

json_path = f"ai_investigations/{INCIDENT_ID}_investigation.json"
md_path = f"ai_investigations/{INCIDENT_ID}_investigation.md"

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(
        investigation,
        file,
        indent=4,
        ensure_ascii=False
    )

# --------------------------------------------------
# 9. Generate Markdown investigation report
# --------------------------------------------------

with open(md_path, "w", encoding="utf-8") as file:

    file.write(f"# AI Incident Investigation: {INCIDENT_ID}\n\n")

    # Incident summary
    file.write("## Incident Summary\n\n")
    file.write(
        str(investigation.get("incident_summary", "Not available"))
        + "\n\n"
    )

    # Observed facts
    file.write("## Observed Facts\n\n")

    for item in investigation.get("observed_facts", []):

        if isinstance(item, dict):
            fact = item.get("fact", "No description available")
        else:
            fact = str(item)

        file.write(f"- {fact}\n")

    # Suspected root cause
    file.write("\n## Suspected Root Cause\n\n")
    file.write(
        str(investigation.get("suspected_root_cause", "Not established"))
        + "\n\n"
    )

    # Supporting ticket evidence
    file.write("## Supporting Ticket Evidence\n\n")

    for item in investigation.get("supporting_ticket_evidence", []):

        if isinstance(item, dict):
            ticket_id = item.get("ticket_id", "Unknown ticket")
            description = item.get(
                "description",
                item.get("observation", "No description available")
            )

            file.write(f"- **{ticket_id}:** {description}\n")

        else:
            file.write(f"- {item}\n")

    # Relevant internal knowledge
    file.write("\n## Relevant Internal Knowledge\n\n")

    for item in investigation.get("relevant_knowledge", []):

        if isinstance(item, dict):
            article_id = item.get("id", "")
            title = item.get(
                "title",
                item.get("article_title", "Untitled article")
            )
            reason = item.get(
                "reason",
                item.get("relevance", "No explanation available")
            )

            file.write(
                f"- **{article_id} - {title}:** {reason}\n"
            )

        else:
            file.write(f"- {item}\n")

    # Customer impact
    file.write("\n## Customer Impact\n\n")
    file.write(
        str(investigation.get("customer_impact", "Not established"))
        + "\n\n"
    )

    # Recommended actions
    file.write("## Recommended Actions\n\n")

    for index, item in enumerate(
        investigation.get("recommended_actions", []),
        start=1
    ):

        if isinstance(item, dict):

            action = item.get("action", "No action specified")
            reason = item.get("reason", "No explanation provided")
            article = item.get(
                "supporting_knowledge_article",
                "Not specified"
            )

            file.write(f"{index}. **{action}**\n")
            file.write(f"   - Reason: {reason}\n")
            file.write(f"   - Knowledge source: {article}\n\n")

        else:
            file.write(f"{index}. {item}\n")

    # Confidence
    file.write(
        f"\n## Confidence: "
        f"{investigation.get('confidence', 'Not specified')}\n\n"
    )

    file.write(
        str(investigation.get(
            "confidence_explanation",
            "No explanation provided"
        )) + "\n"
    )

    # Limitations
    file.write("\n## Limitations\n\n")

    limitations = investigation.get("limitations", [])

    if not limitations:
        file.write(
            "- Technical evidence is incomplete; the actual root cause "
            "cannot be confirmed from the available information.\n"
        )

    else:
        for item in limitations:

            if isinstance(item, dict):
                limitation = item.get("limitation", str(item))
            else:
                limitation = str(item)

            file.write(f"- {limitation}\n")

# --------------------------------------------------
# 10. Display investigation summary
# --------------------------------------------------

print("\nRAG-POWERED INVESTIGATION COMPLETED")
print("=" * 50)

print("Incident:", INCIDENT_ID)
print("Knowledge articles:", len(retrieved_articles))

print(
    "Confidence:",
    investigation.get("confidence", "Not specified")
)

print(
    "Suspected cause:",
    investigation.get("suspected_root_cause", "Not established")
)

print(
    "Limitations:",
    len(investigation.get("limitations", []))
)

print("\nSaved reports:")
print(json_path)
print(md_path)
