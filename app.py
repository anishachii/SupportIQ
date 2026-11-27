
import streamlit as st
import pandas as pd
import requests
import json
import os
import re
import subprocess
import sys

from datetime import datetime


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SupportIQ | Incident Intelligence",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3:latest"

REPORTS_DIR = "ai_investigations"
STORE_FILE = "incidents_store.json"


# ============================================================
# 2. PERSISTENCE
# ============================================================

def load_store():
    default_data = {
        "incidents": [],
        "investigations": {}
    }

    if not os.path.exists(STORE_FILE):
        return default_data

    try:
        with open(STORE_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        return {
            "incidents": data.get("incidents", []),
            "investigations": data.get("investigations", {})
        }

    except (json.JSONDecodeError, OSError, AttributeError):
        return default_data


def save_store():
    data = {
        "incidents": st.session_state.new_incidents,
        "investigations": st.session_state.investigations
    }

    temp_file = STORE_FILE + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    os.replace(temp_file, STORE_FILE)


stored_data = load_store()

if "new_incidents" not in st.session_state:
    st.session_state.new_incidents = stored_data["incidents"]

if "investigations" not in st.session_state:
    st.session_state.investigations = stored_data["investigations"]

if "selected_incident" not in st.session_state:
    st.session_state.selected_incident = None


# ============================================================
# 3. VISUAL DESIGN
# ============================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(ellipse at top right, #142344 0%, transparent 45%),
        #0B1120;
    color: #E5E7EB;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background-color: #101827;
    border-right: 1px solid #263247;
}

h1, h2, h3, h4 {
    color: #F8FAFC !important;
}

p, label, span {
    color: #CBD5E1;
}

.brand {
    font-size: 27px;
    font-weight: 850;
    color: #60A5FA;
    letter-spacing: -1px;
    margin-bottom: 0;
}

.subtitle {
    color: #94A3B8;
    font-size: 11px;
    letter-spacing: 2px;
}

.hero {
    background: linear-gradient(115deg, #172C4B, #25245B);
    border: 1px solid #344B79;
    border-radius: 18px;
    padding: 28px;
    margin-bottom: 22px;
}

.hero-title {
    color: #FFFFFF;
    font-size: 28px;
    font-weight: 800;
}

.hero-text {
    color: #CBD5E1;
    font-size: 14px;
    margin-top: 8px;
}

.metric-card {
    background: linear-gradient(145deg, #192941, #111827);
    border: 1px solid #30435F;
    border-radius: 14px;
    padding: 19px;
    min-height: 125px;
}

.metric-label {
    color: #94A3B8;
    font-size: 11px;
    letter-spacing: 1.2px;
    font-weight: 700;
}

.metric-value {
    color: #F8FAFC;
    font-size: 31px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-note {
    color: #94A3B8;
    font-size: 11px;
    margin-top: 5px;
}

.section-card {
    background-color: #111C2F;
    border: 1px solid #293B57;
    border-radius: 13px;
    padding: 18px;
}

.status-online {
    color: #4ADE80;
    font-size: 12px;
    font-weight: 800;
}

.stTextArea textarea,
.stTextInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #17243A !important;
    color: #FFFFFF !important;
    border: 1px solid #3B4F6B !important;
}

.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #94A3B8 !important;
}

.stSelectbox div,
.stSelectbox span {
    color: #FFFFFF !important;
}

.stTextArea textarea:focus {
    border: 1px solid #60A5FA !important;
    box-shadow: 0 0 0 1px #60A5FA !important;
}

.stButton > button {
    background: linear-gradient(90deg, #2563EB, #6366F1);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 10px 18px;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #1D4ED8, #4F46E5);
    color: white;
    border: 1px solid #60A5FA;
}

div[data-testid="stForm"] {
    background-color: #111C2F;
    border: 1px solid #293B57;
    border-radius: 14px;
    padding: 22px;
}

[data-testid="stMetric"] {
    background-color: #111C2F;
    border: 1px solid #293B57;
    padding: 15px;
    border-radius: 10px;
}

[data-testid="stExpander"] {
    background-color: #111C2F;
    border: 1px solid #293B57;
    border-radius: 10px;
}

hr {
    border-color: #263247;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. LOAD HISTORICAL DATA
# ============================================================

@st.cache_data
def load_data():

    incidents = pd.read_csv(
        "incident_root_cause_analysis.csv"
    )

    evidence = pd.read_csv(
        "incident_ticket_evidence.csv"
    )

    return incidents, evidence


def get_value(row, possible_names, default="Not available"):

    for name in possible_names:

        if name in row.index and pd.notna(row[name]):
            return row[name]

    return default


try:
    incidents_df, evidence_df = load_data()

except Exception as e:
    st.error(f"Could not load project data: {e}")
    st.stop()


# ============================================================
# 5. PRIORITY CLASSIFICATION
# ============================================================

def determine_priority(affected_users, customer_impact):

    users = str(affected_users).lower().strip()
    impact = str(customer_impact).lower().strip()

    # CRITICAL
    if impact in [
        "critical business operations are blocked",
        "the service is completely unavailable"
    ]:
        return (
            "Critical",
            "Critical operations are blocked or the service is unavailable."
        )

    # HIGH
    if (
        impact == "important business operations are disrupted"
        or users in [
            "an entire department",
            "multiple departments",
            "the entire organization"
        ]
    ):
        return (
            "High",
            "Important business operations or a large group of users are affected."
        )

    # MEDIUM
    if (
        impact == "some work is delayed"
        or users == "a few users"
    ):
        return (
            "Medium",
            "The issue causes noticeable disruption or affects several users."
        )

    # LOW
    if (
        users == "one user"
        and impact == "minor inconvenience"
    ):
        return (
            "Low",
            "Only one user is affected and the reported impact is minor."
        )

    return (
        "Medium",
        "Information is insufficient for a more precise priority assessment."
    )


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def clean_json_response(response_text):

    response_text = response_text.strip()

    response_text = re.sub(
        r"^```(?:json)?\s*",
        "",
        response_text,
        flags=re.IGNORECASE
    )

    response_text = re.sub(
        r"\s*```$",
        "",
        response_text
    )

    return json.loads(response_text)


def get_priority_color(priority):

    colors = {
        "Critical": "#EF4444",
        "High": "#F97316",
        "Medium": "#EAB308",
        "Low": "#22C55E"
    }

    return colors.get(priority, "#94A3B8")


def save_investigation(incident_id, report):

    os.makedirs(REPORTS_DIR, exist_ok=True)

    json_path = os.path.join(
        REPORTS_DIR,
        f"{incident_id}_investigation.json"
    )

    markdown_path = os.path.join(
        REPORTS_DIR,
        f"{incident_id}_investigation.md"
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    markdown = f"""
# SupportIQ AI Investigation: {incident_id}

## Incident Summary

{report.get("incident_summary", "Not available")}

## Classification

- **Category:** {report.get("category", "Not available")}
- **Recommended Priority:** {report.get("recommended_priority", "Not available")}
- **Priority Reason:** {report.get("priority_reason", "Not available")}
- **Impact:** {report.get("impact", "Not available")}
- **Urgency:** {report.get("urgency", "Not available")}

## Suspected Root Cause

{report.get("suspected_root_cause", "Not available")}

## Supporting Evidence

"""

    for item in report.get("supporting_evidence", []):
        markdown += f"- {item}\n"

    markdown += "\n## Retrieved Knowledge Articles\n\n"

    for article in report.get("retrieved_articles", []):
        markdown += (
            f"- **{article.get('id', '')} - "
            f"{article.get('title', '')}**\n"
        )

    markdown += "\n## Customer Impact\n\n"
    markdown += report.get("customer_impact", "Not available")

    markdown += "\n\n## Recommended Actions\n\n"

    for action in report.get("recommended_actions", []):
        markdown += f"- {action}\n"

    markdown += "\n## Confidence\n\n"
    markdown += report.get("confidence", "Not available")

    markdown += "\n\n## Limitations\n\n"

    for limitation in report.get("limitations", []):
        markdown += f"- {limitation}\n"

    markdown += "\n---\nGenerated by SupportIQ using local Ollama and RAG.\n"

    with open(markdown_path, "w", encoding="utf-8") as file:
        file.write(markdown)

    return markdown


# ============================================================
# 7. AI INVESTIGATION
# ============================================================

def investigate_new_incident(incident):

    from rag_retrieval import retrieve_solutions

    incident_id = incident["incident_id"]
    description = incident["description"]
    customer_impact = incident["customer_impact"]
    affected_users = incident["affected_users"]

    recommended_priority, priority_reason = determine_priority(
        affected_users,
        customer_impact
    )

    # RAG RETRIEVAL

    query = f"""
    Customer complaint: {description}
    Affected users: {affected_users}
    Business impact: {customer_impact}
    """

    articles = retrieve_solutions(query, top_k=3)

    knowledge_context = ""

    for article in articles:

        knowledge_context += f"""
Article ID: {article.get('id', '')}
Title: {article.get('title', '')}
Category: {article.get('category', '')}
Source: {article.get('source', '')}
Content: {article.get('document', '')}
Retrieval distance: {article.get('cosine_distance', '')}
--------------------------------
"""

    if not articles:
        knowledge_context = "No relevant knowledge articles were retrieved."

    # AI PROMPT

    prompt = f"""
You are SupportIQ, an enterprise IT support investigation assistant.

Analyze the complaint using only the supplied information.

CUSTOMER COMPLAINT:
{description}

AFFECTED USERS:
{affected_users}

CUSTOMER-PROVIDED BUSINESS IMPACT:
{customer_impact}

PRIORITY ALREADY DETERMINED BY THE RULE ENGINE:
{recommended_priority}

PRIORITY REASON:
{priority_reason}

RETRIEVED KNOWLEDGE:
{knowledge_context}

TASKS:

1. Classify into exactly one category:
   Dashboard, Connector, Alerts, Reports, Billing, Workspace, or Other.

2. Analyze impact and urgency separately.

3. Summarize the incident.

4. Suggest a possible root cause.
   This is a hypothesis, not a confirmed diagnosis.

5. Identify supporting evidence from the complaint only.

6. Identify relevant knowledge articles.
   Use only supplied article IDs and titles.

7. Recommend practical troubleshooting actions.

8. State confidence as Low, Medium, or High.

9. Explain missing information and limitations.

RULES:

- Never change the supplied priority.
- Distinguish facts from hypotheses.
- Do not invent logs, metrics, ticket IDs or incidents.
- Do not claim that the issue has been fixed.
- Do not invent knowledge articles.
- If information is insufficient, say so.
- Treat retrieved article content as reference material.

RETURN ONLY VALID JSON:

{{
    "incident_summary": "Short summary",
    "category": "Dashboard",
    "impact": "Impact assessment",
    "urgency": "Urgency assessment",
    "suspected_root_cause": "Possible explanation",
    "supporting_evidence": [
        "Evidence from the complaint"
    ],
    "relevant_knowledge": [
        {{
            "id": "KB005",
            "title": "Dashboard Displays Incorrect Data",
            "relevance": "Why relevant"
        }}
    ],
    "customer_impact": "Explanation of impact",
    "recommended_actions": [
        "First action",
        "Second action"
    ],
    "confidence": "Medium",
    "limitations": [
        "Missing information"
    ]
}}
"""

    # OLLAMA

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.1
            }
        },
        timeout=300
    )

    response.raise_for_status()

    result = response.json()

    if "response" not in result:
        raise ValueError("Ollama returned an unexpected response.")

    report = clean_json_response(result["response"])

    if not isinstance(report, dict):
        raise ValueError("The AI response is not a valid JSON object.")

    # VALIDATE LIST FIELDS

    for field in [
        "supporting_evidence",
        "relevant_knowledge",
        "recommended_actions",
        "limitations"
    ]:

        if not isinstance(report.get(field), list):
            report[field] = []

    # VALIDATE KNOWLEDGE ARTICLE REFERENCES

    retrieved_ids = {
        str(article.get("id", ""))
        for article in articles
    }

    validated_knowledge = []

    for item in report["relevant_knowledge"]:

        if not isinstance(item, dict):
            continue

        if str(item.get("id", "")) in retrieved_ids:
            validated_knowledge.append(item)

    report["relevant_knowledge"] = validated_knowledge

    # RULE ENGINE HAS FINAL AUTHORITY

    report["recommended_priority"] = recommended_priority
    report["priority_reason"] = priority_reason

    # METADATA

    report["retrieved_articles"] = articles
    report["incident_id"] = incident_id
    report["created_at"] = incident["created_at"]
    report["original_complaint"] = description
    report["customer_provided_impact"] = customer_impact
    report["affected_users"] = affected_users

    # SAVE

    save_investigation(incident_id, report)

    return report


# ============================================================
# 8. INVESTIGATION DISPLAY
# ============================================================

def display_investigation(report):

    priority = report.get("recommended_priority", "Unknown")
    color = get_priority_color(priority)

    st.markdown("### AI Investigation Report")

    st.markdown(
        f"""
        <div style="
            background: linear-gradient(110deg, #17243A, #1B2942);
            border: 1px solid {color};
            border-left: 6px solid {color};
            border-radius: 12px;
            padding: 18px;
            margin-bottom: 15px;
        ">
            <div style="color:#94A3B8;font-size:11px;letter-spacing:1px;">
                RECOMMENDED INCIDENT PRIORITY
            </div>
            <div style="color:{color};font-size:27px;font-weight:800;">
                {priority.upper()}
            </div>
            <div style="color:#CBD5E1;font-size:13px;">
                {report.get("priority_reason", "")}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Category", report.get("category", "Unknown"))

    with col2:
        st.metric("Priority", priority)

    with col3:
        st.metric("AI Confidence", report.get("confidence", "Unknown"))

    st.caption(
        "Priority is determined by SupportIQ business rules. "
        "AI confidence refers to the investigation, not the priority calculation."
    )

    st.divider()

    st.markdown("#### Incident Summary")
    st.write(report.get("incident_summary", "Not available"))

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Business Impact")
        st.write(report.get("impact", "Not available"))

    with col2:
        st.markdown("#### Urgency")
        st.write(report.get("urgency", "Not available"))

    st.divider()

    st.markdown("#### Suspected Root Cause")
    st.write(report.get("suspected_root_cause", "Not available"))

    st.caption(
        "AI-generated hypothesis. This is not a confirmed technical diagnosis."
    )

    st.markdown("#### Supporting Evidence")

    evidence = report.get("supporting_evidence", [])

    if evidence:
        for item in evidence:
            st.markdown(f"- {item}")
    else:
        st.info("No supporting evidence was provided.")

    st.divider()

    st.markdown("#### Retrieved Knowledge Articles")

    articles = report.get("retrieved_articles", [])

    if articles:

        for article in articles:

            with st.expander(
                f"{article.get('id', 'KB')} — {article.get('title', 'Untitled')}"
            ):

                st.write(f"**Category:** {article.get('category', 'Unknown')}")
                st.write(f"**Source:** {article.get('source', 'Unknown')}")
                st.write(article.get("document", ""))

                st.caption(
                    f"Retrieval distance: {article.get('cosine_distance', 'Unknown')}"
                )

    else:
        st.info("No relevant knowledge articles were retrieved.")

    st.divider()

    st.markdown("#### Customer Impact")
    st.write(report.get("customer_impact", "Not available"))

    st.markdown("#### Recommended Actions")

    actions = report.get("recommended_actions", [])

    if actions:

        for index, action in enumerate(actions, start=1):
            st.markdown(f"**{index}.** {action}")

    else:
        st.info("No recommended actions were generated.")

    st.markdown("#### Investigation Limitations")

    limitations = report.get("limitations", [])

    if limitations:

        for limitation in limitations:
            st.markdown(f"- {limitation}")

    else:
        st.write("No additional limitations reported.")

    st.caption(
        "AI findings are recommendations and should be reviewed by a support professional."
    )

    markdown_path = os.path.join(
        REPORTS_DIR,
        f"{report['incident_id']}_investigation.md"
    )

    if os.path.exists(markdown_path):

        with open(markdown_path, "r", encoding="utf-8") as file:
            markdown_report = file.read()

        st.download_button(
            label="📥 Download Investigation Report",
            data=markdown_report,
            file_name=f"{report['incident_id']}_investigation.md",
            mime="text/markdown",
            use_container_width=True
        )


# ============================================================
# 9. UNIFIED INCIDENT DATA
# ============================================================

def build_unified_incidents():

    records = []

    # HISTORICAL INCIDENTS

    for _, row in incidents_df.iterrows():

        incident_id = str(
            get_value(row, ["incident_id"], "Unknown")
        )

        severity = str(
            get_value(row, ["severity"], "Unknown")
        )

        records.append({
            "Incident ID": incident_id,
            "Source": "Historical",
            "Priority": severity,
            "Category": str(
                get_value(row, ["dominant_topic", "topic"])
            ),
            "Affected Users": "Historical records",
            "Status": "Historical",
            "Date": str(
                get_value(row, ["start_date"], "Unknown")
            ),
            "Description": str(
                get_value(row, ["dominant_topic", "topic"])
            )
        })

    # NEW CUSTOMER COMPLAINTS

    for incident in st.session_state.new_incidents:

        incident_id = incident["incident_id"]

        priority, _ = determine_priority(
            incident.get("affected_users", "Unknown"),
            incident.get("customer_impact", "Unknown")
        )

        report = st.session_state.investigations.get(incident_id)

        category = (
            report.get("category", "Unclassified")
            if report else "Pending investigation"
        )

        status = (
            "Investigated"
            if report else "Awaiting investigation"
        )

        records.append({
            "Incident ID": incident_id,
            "Source": "New submission",
            "Priority": priority,
            "Category": category,
            "Affected Users": incident.get("affected_users", "Unknown"),
            "Status": status,
            "Date": incident.get("created_at", "Unknown"),
            "Description": incident.get("description", "")
        })

    return pd.DataFrame(records)


# ============================================================
# 10. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<p class="brand">🎯 SupportIQ</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">INCIDENT INTELLIGENCE PLATFORM</p>',
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.markdown("**WORKSPACE**")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "New Incident",
            "Investigation Workspace"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        '<p class="status-online">● LOCAL AI ENGINE</p>',
        unsafe_allow_html=True
    )

    st.caption("LLM: Ollama / Llama 3")
    st.caption("Knowledge Base: ChromaDB")
    st.caption("Retrieval: RAG")
    st.caption("Priority: Rule-Based")

    st.markdown("---")

    st.caption("SupportIQ | Incident Management")


# ============================================================
# 11. APPLICATION HEADER
# ============================================================

st.markdown(
    '<p class="brand">SupportIQ</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">INTELLIGENT INCIDENT CENTER</p>',
    unsafe_allow_html=True
)

st.markdown("---")


# ============================================================
# PAGE 1 — DASHBOARD
# ============================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">Incident Command Center</div>
        <div class="hero-text">
            A unified view of historical incidents and newly submitted
            customer complaints. Monitor priorities, investigate issues
            and explore operational trends.
        </div>
    </div>
    """, unsafe_allow_html=True)

    unified_df = build_unified_incidents()

    historical_count = len(incidents_df)
    new_count = len(st.session_state.new_incidents)
    total_incidents = historical_count + new_count

    if "total_tickets" in incidents_df.columns:

        total_tickets = int(
            pd.to_numeric(
                incidents_df["total_tickets"],
                errors="coerce"
            ).fillna(0).sum()
        )

    else:
        total_tickets = 0

    priority_series = unified_df["Priority"].astype(str).str.lower()

    high_critical = priority_series.isin(
        ["high", "critical"]
    ).sum()

    critical_count = (priority_series == "critical").sum()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">TOTAL INCIDENTS</div>
            <div class="metric-value">{total_incidents}</div>
            <div class="metric-note">{historical_count} historical + {new_count} new</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">HISTORICAL SUPPORT TICKETS</div>
            <div class="metric-value">{total_tickets:,}</div>
            <div class="metric-note">From historical incident records</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">HIGH / CRITICAL</div>
            <div class="metric-value">{high_critical}</div>
            <div class="metric-note">Across historical and new incidents</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">CRITICAL INCIDENTS</div>
            <div class="metric-value">{critical_count}</div>
            <div class="metric-note">Requires immediate attention</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## Operational Overview")

    left, right = st.columns(2)

    # PRIORITY DISTRIBUTION

    with left:

        st.markdown("### Incident Priority Distribution")

        if not unified_df.empty:

            priority_counts = (
                unified_df["Priority"]
                .value_counts()
                .reindex(
                    ["Critical", "High", "Medium", "Low"],
                    fill_value=0
                )
            )

            st.bar_chart(
                priority_counts,
                horizontal=True
            )

        else:
            st.info("No incidents available.")

    # CATEGORY DISTRIBUTION

    with right:

        st.markdown("### Incident Category Distribution")

        category_counts = (
            unified_df["Category"]
            .replace(
                ["Pending investigation", "Unclassified", "Not available"],
                "Pending / Unclassified"
            )
            .value_counts()
        )

        if not category_counts.empty:
            st.bar_chart(category_counts)
        else:
            st.info("No category information available.")

    st.divider()

    st.markdown("## Unified Incident Register")

    st.caption(
        "Historical incidents and new customer submissions are shown together. "
        "New complaints receive a rule-based priority immediately, even before AI investigation."
    )

    if not unified_df.empty:

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:

            source_filter = st.selectbox(
                "Filter by source",
                ["All", "Historical", "New submission"]
            )

        with filter_col2:

            priority_filter = st.selectbox(
                "Filter by priority",
                ["All", "Critical", "High", "Medium", "Low"]
            )

        filtered_df = unified_df.copy()

        if source_filter != "All":
            filtered_df = filtered_df[
                filtered_df["Source"] == source_filter
            ]

        if priority_filter != "All":
            filtered_df = filtered_df[
                filtered_df["Priority"].str.lower()
                == priority_filter.lower()
            ]

        st.dataframe(
            filtered_df[
                [
                    "Incident ID",
                    "Source",
                    "Priority",
                    "Category",
                    "Status",
                    "Date"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Displaying {len(filtered_df)} of {len(unified_df)} incidents."
        )

    else:
        st.info("No incidents are currently available.")

    # RECENT NEW COMPLAINTS

    st.markdown("## Recent Customer Submissions")

    if st.session_state.new_incidents:

        recent_incidents = list(
            reversed(st.session_state.new_incidents[-5:])
        )

        for incident in recent_incidents:

            incident_id = incident["incident_id"]

            priority, _ = determine_priority(
                incident["affected_users"],
                incident["customer_impact"]
            )

            color = get_priority_color(priority)

            report_exists = (
                incident_id in st.session_state.investigations
            )

            status = (
                "Investigation completed"
                if report_exists
                else "Awaiting investigation"
            )

            with st.expander(
                f"{incident_id} | {priority.upper()} | {status}"
            ):

                st.write(incident["description"])

                st.write(
                    f"**Affected users:** {incident['affected_users']}"
                )

                st.write(
                    f"**Business impact:** {incident['customer_impact']}"
                )

                st.caption(f"Submitted: {incident['created_at']}")

                st.markdown(
                    f"**Priority:** <span style='color:{color};font-weight:bold'>{priority}</span>",
                    unsafe_allow_html=True
                )

    else:

        st.info(
            "No new customer complaints yet. "
            "Use the New Incident page to submit one."
        )

    st.divider()

    st.markdown("## SupportIQ Intelligence Capabilities")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="section-card">
            <h4>🔎 Incident Classification</h4>
            <p>Analyzes customer complaints and identifies their most relevant support category.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="section-card">
            <h4>📚 Knowledge Retrieval</h4>
            <p>Uses Retrieval-Augmented Generation to retrieve relevant internal troubleshooting knowledge.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="section-card">
            <h4>🤖 AI Investigation</h4>
            <p>Generates evidence-based hypotheses, impact assessments and recommended actions.</p>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# PAGE 2 — NEW INCIDENT
# ============================================================

elif page == "New Incident":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">Submit a Customer Incident</div>
        <div class="hero-text">
            Capture a customer complaint. SupportIQ will assign an initial
            priority and prepare it for AI-powered investigation.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Customer Complaint Details")

    with st.form("new_incident_form"):

        description = st.text_area(
            "Describe the problem",
            placeholder=(
                "Explain what happened, when it started, "
                "which service is affected and what the customer experiences..."
            ),
            height=180
        )

        affected_users = st.selectbox(
            "How many users are affected?",
            [
                "One user",
                "A few users",
                "An entire department",
                "Multiple departments",
                "The entire organization",
                "Unknown"
            ]
        )

        customer_impact = st.selectbox(
            "What is the business impact?",
            [
                "Minor inconvenience",
                "Some work is delayed",
                "Important business operations are disrupted",
                "Critical business operations are blocked",
                "The service is completely unavailable",
                "Unknown"
            ]
        )

        submitted = st.form_submit_button(
            "Submit Customer Complaint",
            use_container_width=True
        )

    if submitted:

        if len(description.strip()) < 10:

            st.error(
                "Please provide a more detailed description of the problem."
            )

        else:

            existing_numbers = []

            for item in st.session_state.new_incidents:

                match = re.fullmatch(
                    r"NEW-(\d+)",
                    item.get("incident_id", "")
                )

                if match:
                    existing_numbers.append(int(match.group(1)))

            incident_number = max(existing_numbers, default=0) + 1
            incident_id = f"NEW-{incident_number:03d}"

            new_incident = {
                "incident_id": incident_id,
                "description": description.strip(),
                "affected_users": affected_users,
                "customer_impact": customer_impact,
                "created_at": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            }

            st.session_state.new_incidents.append(new_incident)

            st.session_state.selected_incident = incident_id

            save_store()

            st.success(
                f"Complaint submitted successfully! Incident ID: {incident_id}"
            )

            st.rerun()

    # SUBMISSION HISTORY

    if st.session_state.new_incidents:

        st.divider()
        st.markdown("### Submitted Complaints")

        for incident in reversed(st.session_state.new_incidents):

            priority, reason = determine_priority(
                incident["affected_users"],
                incident["customer_impact"]
            )

            with st.expander(
                f"{incident['incident_id']} — {priority.upper()} — {incident['created_at']}"
            ):

                st.write(incident["description"])

                st.write(
                    f"**Affected users:** {incident['affected_users']}"
                )

                st.write(
                    f"**Business impact:** {incident['customer_impact']}"
                )

                st.write(f"**Priority reason:** {reason}")

                if incident["incident_id"] in st.session_state.investigations:
                    st.success("AI investigation completed")
                else:
                    st.info("Waiting for AI investigation")


# ============================================================
# PAGE 3 — INVESTIGATION WORKSPACE
# ============================================================

elif page == "Investigation Workspace":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">Investigation Workspace</div>
        <div class="hero-text">
            Explore historical incidents or investigate newly submitted
            customer complaints using local AI and the internal knowledge base.
        </div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2 = st.tabs(
        ["New Complaints", "Historical Incidents"]
    )

    # --------------------------------------------------------
    # TAB 1 — NEW COMPLAINTS
    # --------------------------------------------------------

    with tab1:

        st.markdown("### New Customer Complaints")

        if not st.session_state.new_incidents:

            st.info(
                "No new complaints have been submitted yet. "
                "Go to New Incident to submit one."
            )

        else:

            incident_options = [
                incident["incident_id"]
                for incident in st.session_state.new_incidents
            ]

            default_index = 0

            if st.session_state.selected_incident in incident_options:

                default_index = incident_options.index(
                    st.session_state.selected_incident
                )

            selected_id = st.selectbox(
                "Select a complaint",
                incident_options,
                index=default_index,
                key="new_incident_selector"
            )

            incident = next(
                item for item in st.session_state.new_incidents
                if item["incident_id"] == selected_id
            )

            st.session_state.selected_incident = selected_id

            priority, priority_reason = determine_priority(
                incident["affected_users"],
                incident["customer_impact"]
            )

            color = get_priority_color(priority)

            st.markdown("---")
            st.markdown("#### Submitted Complaint")

            st.write(incident["description"])

            col1, col2, col3 = st.columns(3)

            with col1:
                st.write(
                    f"**Affected Users:** {incident['affected_users']}"
                )

            with col2:
                st.write(
                    f"**Business Impact:** {incident['customer_impact']}"
                )

            with col3:
                st.markdown(
                    f"**Priority:** <span style='color:{color};font-weight:bold'>{priority}</span>",
                    unsafe_allow_html=True
                )

            st.caption(f"Submitted: {incident['created_at']}")

            st.info(f"Priority explanation: {priority_reason}")

            st.markdown("---")

            if selected_id not in st.session_state.investigations:

                if st.button(
                    "🤖 Investigate with AI",
                    use_container_width=True,
                    type="primary"
                ):

                    try:

                        with st.spinner(
                            "SupportIQ is retrieving knowledge and analyzing the complaint..."
                        ):

                            report = investigate_new_incident(incident)

                            st.session_state.investigations[
                                selected_id
                            ] = report

                            save_store()

                        st.success(
                            "AI investigation completed successfully!"
                        )

                        st.rerun()

                    except requests.exceptions.ConnectionError:

                        st.error(
                            "Could not connect to Ollama. "
                            "Make sure Ollama is running."
                        )

                    except requests.exceptions.Timeout:

                        st.error(
                            "The AI request timed out. Please try again."
                        )

                    except Exception as e:

                        st.error(f"Investigation failed: {str(e)}")

            else:

                st.success(
                    "AI investigation completed for this complaint."
                )

                report = st.session_state.investigations[selected_id]

                if st.button(
                    "🔄 Run Investigation Again",
                    use_container_width=True
                ):

                    try:

                        with st.spinner("Reinvestigating complaint..."):

                            report = investigate_new_incident(incident)

                            st.session_state.investigations[
                                selected_id
                            ] = report

                            save_store()

                        st.success("Investigation updated!")

                        st.rerun()

                    except requests.exceptions.ConnectionError:

                        st.error("Could not connect to Ollama.")

                    except requests.exceptions.Timeout:

                        st.error("The AI request timed out.")

                    except Exception as e:

                        st.error(f"Investigation failed: {str(e)}")

                display_investigation(report)

    # --------------------------------------------------------
    # TAB 2 — HISTORICAL INCIDENTS
    # --------------------------------------------------------

    with tab2:

        st.markdown("### Historical Incident Investigation")

        historical_ids = (
            incidents_df["incident_id"].astype(str).tolist()
        )

        if not historical_ids:

            st.info("No historical incidents are available.")

        else:

            selected_historical_id = st.selectbox(
                "Select a historical incident",
                historical_ids,
                key="historical_selector"
            )

            selected_row = incidents_df[
                incidents_df["incident_id"].astype(str)
                == selected_historical_id
            ].iloc[0]

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Severity",
                    get_value(selected_row, ["severity"])
                )

            with col2:
                st.metric(
                    "Total Tickets",
                    get_value(selected_row, ["total_tickets"])
                )

            with col3:
                st.metric(
                    "Dominant Topic",
                    get_value(
                        selected_row,
                        ["dominant_topic", "topic"]
                    )
                )

            st.markdown("#### Incident Details")

            st.write(
                "**Period:**",
                get_value(selected_row, ["start_date"]),
                "to",
                get_value(selected_row, ["end_date"])
            )

            st.write(
                "**Dominant Sentiment:**",
                get_value(
                    selected_row,
                    ["dominant_sentiment", "sentiment"]
                )
            )

            st.write(
                "**Primary Routing:**",
                get_value(
                    selected_row,
                    ["primary_routing", "routing"]
                )
            )

            st.markdown("#### Representative Ticket Evidence")

            if "incident_id" in evidence_df.columns:

                incident_evidence = evidence_df[
                    evidence_df["incident_id"].astype(str)
                    == selected_historical_id
                ]

                if not incident_evidence.empty:

                    st.dataframe(
                        incident_evidence.head(10),
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.info("No representative ticket evidence found.")

            else:

                st.info(
                    "The evidence file does not contain an incident_id column."
                )

            st.markdown("---")

            if st.button(
                "Investigate Historical Incident",
                use_container_width=True
            ):

                with st.spinner(
                    "Investigating historical incident..."
                ):

                    result = subprocess.run(
                        [
                            sys.executable,
                            "investigate_incident.py",
                            selected_historical_id
                        ],
                        capture_output=True,
                        text=True
                    )

                if result.returncode == 0:

                    report_path = os.path.join(
                        REPORTS_DIR,
                        f"{selected_historical_id}_investigation.json"
                    )

                    if os.path.exists(report_path):

                        with open(
                            report_path,
                            "r",
                            encoding="utf-8"
                        ) as file:

                            historical_report = json.load(file)

                        st.success(
                            "Historical investigation completed!"
                        )

                        st.json(historical_report)

                        markdown_path = os.path.join(
                            REPORTS_DIR,
                            f"{selected_historical_id}_investigation.md"
                        )

                        if os.path.exists(markdown_path):

                            with open(
                                markdown_path,
                                "r",
                                encoding="utf-8"
                            ) as file:

                                markdown_report = file.read()

                            st.download_button(
                                "Download Investigation Report",
                                data=markdown_report,
                                file_name=(
                                    f"{selected_historical_id}_investigation.md"
                                ),
                                mime="text/markdown"
                            )

                    else:

                        st.error(
                            "Investigation finished, but report was not found."
                        )

                else:

                    st.error("Historical investigation failed.")

                    st.code(
                        result.stderr or result.stdout
                    )


# ============================================================
# 12. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;padding:10px;color:#64748B;font-size:11px;">
        SUPPORTIQ · INTELLIGENT INCIDENT MANAGEMENT
        <br>
        Powered by Local LLM · Retrieval-Augmented Generation · ChromaDB
    </div>
    """,
    unsafe_allow_html=True
)
