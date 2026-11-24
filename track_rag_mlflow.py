
import mlflow
import dagshub

from evaluate_rag import test_cases
from rag_retrieval import retrieve_solutions

# Connect to the existing DagsHub MLflow repository
dagshub.init(
    repo_owner="anishachii",
    repo_name="SupportIQ",
    mlflow=True
)

mlflow.set_experiment("SupportIQ-RAG-Retrieval")

hit_at_1 = 0
hit_at_3 = 0

for test in test_cases:
    results = retrieve_solutions(test["query"], top_k=3)

    retrieved_ids = [item["id"] for item in results]

    hit_at_1 += int(retrieved_ids[0] == test["expected_id"])
    hit_at_3 += int(test["expected_id"] in retrieved_ids)

total = len(test_cases)

with mlflow.start_run(run_name="MiniLM-ChromaDB-Retrieval"):

    mlflow.log_param("embedding_model", "all-MiniLM-L6-v2")
    mlflow.log_param("vector_database", "ChromaDB")
    mlflow.log_param("similarity_metric", "cosine")
    mlflow.log_param("knowledge_articles", 15)
    mlflow.log_param("test_queries", total)
    mlflow.log_param("top_k", 3)

    mlflow.log_metric("hit_at_1", hit_at_1 / total)
    mlflow.log_metric("hit_at_3", hit_at_3 / total)

print("RAG evaluation logged to MLflow successfully.")
