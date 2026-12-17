# SupportIQ – Technical Architecture and Evaluation

## 1. Project Overview

SupportIQ is an AI-powered technical support assistant designed to help support teams classify customer tickets, detect incidents, retrieve relevant documentation, and generate troubleshooting recommendations.

The system combines machine learning, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs).

## 2. System Architecture

The main workflow is:

1. Customer submits a support ticket.
2. The classification component identifies ticket characteristics.
3. The incident detection component identifies potential incidents.
4. The RAG system searches the knowledge base using semantic similarity.
5. LangGraph coordinates retrieval, analysis, and answer generation.
6. Ollama generates a response using retrieved knowledge.
7. The system presents the results through the Streamlit interface.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data preparation and analysis |
| Scikit-learn | Machine learning |
| ChromaDB | Vector database |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Semantic embedding model |
| Ollama (Llama 3) | Local answer generation |
| LangGraph | Workflow orchestration |
| MCP | Exposing application functions as tools |
| Ragas | RAG evaluation |
| Streamlit | Web interface |
| MLflow | Experiment tracking and model management |
| DVC | Data and model versioning |

## 4. Document Management

The document management module is implemented in `document_manager.py`.

It supports:
- Listing knowledge-base documents.
- Adding new documents.
- Updating existing documents.
- Deleting documents.
- Searching documents by category.
- Synchronizing document changes with ChromaDB.

The knowledge base initially contains 15 support articles.

Documents are stored in JSON format, while their vector representations and metadata are stored in ChromaDB.

## 5. Retrieval-Augmented Generation

The RAG pipeline uses:

- Embedding model: all-MiniLM-L6-v2.
- Vector database: ChromaDB.
- Collection: support_knowledge.
- Retrieval: Top-3 most similar articles.
- Generation: Llama 3 through Ollama.

The system converts a support ticket into an embedding and retrieves relevant knowledge-base documents.

The retrieved documents provide context for the language model, helping it generate evidence-based troubleshooting recommendations.

## 6. LangGraph Workflow

Implemented in `langgraph_workflow.py`.

The workflow contains three nodes:

1. Retrieve: retrieves relevant articles from ChromaDB.
2. Analyze: prepares the retrieved information as context.
3. Generate: uses Ollama to generate a support response.

Workflow:

Retrieve → Analyze → Generate → End

LangGraph provides structured orchestration of the RAG process.

## 7. MCP Tool Integration

Implemented in `mcp_server.py`.

The MCP server exposes three tools:

- `search_knowledge`: searches the knowledge base.
- `list_knowledge_articles`: lists available articles.
- `get_incident_details`: retrieves stored incident information.

These tools allow compatible MCP clients to access SupportIQ functionality.

The tools were tested locally for registration and execution. External MCP client integration remains a possible extension.

## 8. Retrieval Benchmark

Implemented in `rag_benchmark.py`.

Eight manually prepared test questions were used to evaluate retrieval performance.

| Metric | Result |
|---|---:|
| Hit@1 | 87.5% |
| Hit@3 | 100% |
| MRR | 93.75% |
| Average retrieval time | 0.023 seconds |

The results indicate that the expected knowledge-base article was retrieved within the top three results for all eight test questions.

## 9. RAG Evaluation with Ragas

Implemented in `ragas_benchmark.py`.

Eight test questions were evaluated using four Ragas metrics.

| Metric | Result |
|---|---:|
| Faithfulness | 87.50% |
| Answer Relevancy | 76.50% |
| Context Precision | 97.92% |
| Context Recall | 100% |
| Overall Average | 90.48% |

### Interpretation

- Faithfulness measures whether generated answers are supported by retrieved information.
- Answer Relevancy measures whether answers address the user's question.
- Context Precision measures the relevance of retrieved documents.
- Context Recall measures whether the retrieved context contains the expected information.

These results are preliminary because the benchmark contains only eight manually prepared questions.

## 10. Web Interface

The project uses Streamlit for its web interface.

The application provides:
- Incident dashboard.
- New incident investigation.
- Investigation workspace.
- AI-generated troubleshooting recommendations.
- Retrieved knowledge-base evidence.

## 11. Limitations and Future Improvements

Possible improvements include:

- Increasing the size and diversity of evaluation datasets.
- Improving answer relevancy and faithfulness.
- Integrating the MCP server with an external MCP client or agent.
- Adding more knowledge-base documents.
- Evaluating different embedding and language models.
- Developing a mobile-friendly interface.
- Exploring fine-tuning of smaller language models.

## 12. Conclusion

SupportIQ combines traditional machine learning with modern generative AI technologies.

The project demonstrates document management, semantic retrieval, RAG, workflow orchestration, MCP tool exposure, and systematic evaluation.

The initial evaluation results demonstrate promising retrieval performance, while also identifying opportunities to improve answer generation quality.