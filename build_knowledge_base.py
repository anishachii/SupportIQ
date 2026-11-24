
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Load the sample support articles
input_path = Path("knowledge_base/sample_articles.json")

with open(input_path, "r", encoding="utf-8") as file:
    articles = json.load(file)

# Load a pretrained sentence embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Combine article information into searchable text
documents = []

for article in articles:
    document = (
        f"Title: {article['title']}\n"
        f"Category: {article['category']}\n"
        f"Problem: {article['problem']}\n"
        f"Solution: {article['solution']}"
    )
    documents.append(document)

# Generate embeddings
print("Generating embeddings...")
embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    show_progress_bar=True
)

print("Embedding generation completed.")
print("Number of embeddings:", len(embeddings))
print("Embedding dimensions:", embeddings.shape[1])

# Save embeddings for inspection and reproducibility
output_path = Path("artifacts/rag/knowledge_embeddings.npy")
output_path.parent.mkdir(parents=True, exist_ok=True)

import numpy as np
np.save(output_path, embeddings)

print("Embeddings saved to:", output_path)
