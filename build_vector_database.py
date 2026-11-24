
import json
import chromadb
from pathlib import Path

# Load knowledge base articles
with open(
    "knowledge_base/sample_articles.json",
    "r",
    encoding="utf-8"
) as file:
    articles = json.load(file)

# Create a persistent ChromaDB database
client = chromadb.PersistentClient(
    path="artifacts/rag/chroma_db"
)

# Create or retrieve the collection
collection = client.get_or_create_collection(
    name="support_knowledge",
    metadata={"hnsw:space": "cosine"}
)

# Prepare article data
ids = []
documents = []
metadatas = []

for article in articles:
    ids.append(article["id"])

    documents.append(
        f"Title: {article['title']}\n"
        f"Category: {article['category']}\n"
        f"Problem: {article['problem']}\n"
        f"Solution: {article['solution']}"
    )

    metadatas.append({
        "title": article["title"],
        "category": article["category"],
        "source": article["source"]
    })

# Load previously generated embeddings
import numpy as np

embeddings = np.load(
    "artifacts/rag/knowledge_embeddings.npy"
)

# Insert articles and embeddings into ChromaDB
collection.upsert(
    ids=ids,
    documents=documents,
    metadatas=metadatas,
    embeddings=embeddings.tolist()
)

print("ChromaDB database created successfully.")
print("Articles stored:", collection.count())
print("Collection name:", collection.name)
