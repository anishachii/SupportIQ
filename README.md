# SupportIQ — AI-Powered IT Support Incident Management

SupportIQ is an AI-powered IT support incident management platform designed to detect abnormal increases in support tickets, group related anomalies into incident episodes, assess their severity, investigate potential root causes, and recommend solutions.

The project combines statistical anomaly detection, machine learning experimentation, Retrieval-Augmented Generation (RAG), and a locally hosted Large Language Model (LLM) to support IT teams in understanding and investigating incidents.

The application is built around a fictional Polaris support environment and provides an interactive Streamlit interface for historical incident analysis and new customer complaint investigations.

---

## 1. Project Objectives

The main objectives of SupportIQ are to:

- Detect unusual increases in daily support ticket volumes.
- Identify and group consecutive anomalous days into incident episodes.
- Classify incidents according to their severity.
- Enrich incidents using ticket-level information.
- Explore machine learning approaches for incident analysis.
- Retrieve relevant troubleshooting knowledge using RAG.
- Generate AI-assisted incident investigations using a locally hosted LLM.
- Provide an interactive dashboard for incident monitoring and investigation.

---

## 2. Application Screenshots

### Dashboard

The dashboard provides a unified overview of historical incidents and new customer submissions, including incident statistics, severity distribution, and recent activity.

![SupportIQ Dashboard 1](assets/dashboard1.png)

![SupportIQ Dashboard 2](assets/dashboard2.png)

![SupportIQ Dashboard 3](assets/dashboard3.png)

### New Incident Submission

Users can submit new customer complaints by providing the issue description, affected users, priority information, and business impact.

![New Incident Submission](assets/newIncident.png)

### AI Investigation Workspace

The investigation workspace uses retrieved knowledge articles, incident evidence, and a locally hosted LLM to generate investigation reports and recommended actions.

![AI Investigation 1](assets/inves1.png)

![AI Investigation 2](assets/inves2.png)

![AI Investigation 3](assets/inves3.png)

---

## 3. System Architecture

SupportIQ follows a modular architecture composed of five main stages:

1. **Data Preparation:** Clean and prepare historical support ticket data.
2. **Incident Detection:** Detect abnormal ticket-volume increases and group anomalies into incidents.
3. **Incident Analysis:** Classify severity and enrich incidents with ticket-level evidence.
4. **AI Investigation:** Retrieve relevant knowledge articles and generate investigation reports using RAG and Ollama.
5. **Application Layer:** Present historical incidents and new complaint investigations through Streamlit.

```mermaid
flowchart TD
    A["Historical Support Tickets"] --> B["Data Preparation"]
    B --> C["Daily Ticket Volume"]
    C --> D["Anomaly Detection"]
    D --> E["Incident Grouping"]
    E --> F["Severity Classification"]
    F --> G["Incident Enrichment"]
    G --> H["Incident Reports"]

    H --> I["Streamlit Dashboard"]

    J["New Customer Complaint"] --> K["Priority Assessment"]
    K --> L["RAG Retrieval"]
    M["Knowledge Base"] --> L
    L --> N["Ollama - Llama 3"]
    O["Incident Evidence"] --> N
    N --> P["AI Investigation Report"]
    P --> I
```

---

## 4. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning / NLP Experiments | Transformers, Sentence Transformers |
| Anomaly Detection | Rolling Median, Median Absolute Deviation |
| Vector Database | ChromaDB |
| Embeddings | all-MiniLM-L6-v2 |
| Large Language Model | Llama 3 |
| Local LLM Runtime | Ollama |
| Application Interface | Streamlit |
| Experiment Tracking | MLflow |
| Data Version Control | DVC |
| Source Control | Git and GitHub |

---

## 5. Data Preparation

The project uses historical support ticket data from a fictional IT support environment.

The preparation stage produces a structured dataset used by the incident detection and analysis pipeline.

The prepared data includes information such as:

- Ticket creation date.
- Ticket topic.
- Priority.
- Customer sentiment.
- Routing information.
- Ticket identifiers.

The main prepared dataset is:

`data/processed/prepared_tickets.csv`

---

## 6. Incident Detection Pipeline

### 6.1 Anomaly Detection

SupportIQ analyzes daily ticket volumes to identify unusual increases in support activity.

It uses a robust statistical approach based on:

- A rolling 28-day median baseline.
- Median Absolute Deviation (MAD).
- A robust standard deviation estimate.
- A threshold of three robust standard deviations above the baseline.

The robust standard deviation is calculated as:

\[
\sigma_{robust} = 1.4826 \times MAD
\]

The anomaly threshold is:

\[
Threshold = Median_{28d} + 3 \times \sigma_{robust}
\]

The rolling baseline uses previous observations through a one-day shift, avoiding the use of the current day's ticket count when calculating its expected baseline.

Days exceeding the threshold are identified as potential anomalies.

**Main script:** `detect_incidents.py`

**Outputs:**
- `detected_incidents.csv`
- `incident_detection_results.png`

### 6.2 Incident Grouping

Consecutive anomalous days are grouped into incident episodes.

A new incident is created when anomalous days are separated by more than one day.

Each incident receives a unique identifier, such as `INC-001`.

Incident information includes:

- Start date.
- End date.
- Duration.
- Total ticket volume.
- Peak daily ticket volume.
- Average daily ticket volume.

**Main script:** `group_incidents.py`

**Output:** `incident_episodes.csv`

### 6.3 Severity Classification

Incidents are classified using a rule-based severity system.

| Severity | Classification Rule |
|---|---|
| Critical | Peak daily ticket volume >= 200 |
| High | Peak daily ticket volume >= 100 OR duration >= 4 days |
| Medium | Peak daily ticket volume >= 50 |
| Low | Otherwise |

**Main script:** `classify_incident_severity.py`

**Output:** `classified_incidents.csv`

Severity classification is rule-based and should not be confused with a trained machine learning classification model.

### 6.4 Incident Enrichment

After incidents are identified, SupportIQ analyzes the tickets associated with each incident period.

The enrichment stage examines:

- Most affected support topic.
- Ticket volume.
- High and critical ticket counts.
- High and critical ticket percentage.
- Most affected routing category.
- Dominant customer sentiment.

This helps support teams understand the nature and potential impact of each incident.

**Main script:** `enrich_incidents.py`

**Outputs:**
- `incident_enrichment_summary.csv`
- `incident_enrichment_breakdown.csv`

---

## 7. Machine Learning Experiments

The project also includes machine learning experimentation for incident analysis.

The implementation contains scripts for:

- Baseline model training.
- DistilBERT experimentation.
- Incident evaluation.
- Confidence-based review.

The objective is to explore how machine learning and NLP can support automated incident analysis and classification.

Relevant scripts include:

- `train_baselines.py`
- `train_distilbert.py`
- `evaluate_incidents.py`
- `confidence_review.py`

These experiments complement the statistical incident detection pipeline. They are not the same as the rule-based