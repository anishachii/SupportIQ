
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# Configuration
KB_FILE = Path("knowledge_base/sample_articles.json")
DB_PATH = "artifacts/rag/chroma_db"
COLLECTION_NAME = "support_knowledge"

# Reuse the existing embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def load_articles():
    with open(KB_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def save_articles(articles):
    with open(KB_FILE, "w", encoding="utf-8") as file:
        json.dump(articles, file, indent=4, ensure_ascii=False)


def format_document(article):
    return (
        f"Title: {article['title']}\n"
        f"Category: {article['category']}\n"
        f"Problem: {article['problem']}\n"
        f"Solution: {article['solution']}"
    )


def list_documents():
    return load_articles()


def add_document(article):
    articles = load_articles()

    if any(a["id"] == article["id"] for a in articles):
        raise ValueError("Document ID already exists.")

    articles.append(article)
    save_articles(articles)
    sync_document(article)

    return article


def update_document(article_id, updates):
    articles = load_articles()

    for article in articles:
        if article["id"] == article_id:
            article.update(updates)
            save_articles(articles)
            sync_document(article)
            return article

    raise ValueError("Document not found.")


def delete_document(article_id):
    articles = load_articles()

    updated = [
        article for article in articles
        if article["id"] != article_id
    ]

    if len(updated) == len(articles):
        raise ValueError("Document not found.")

    collection.delete(ids=[article_id])
    save_articles(updated)

    return True


def sync_document(article):
    document = format_document(article)

    embedding = model.encode(
        [document]
    ).tolist()

    metadata = {
        "title": article["title"],
        "category": article["category"],
        "source": article["source"]
    }

    collection.upsert(
        ids=[article["id"]],
        documents=[document],
        metadatas=[metadata],
        embeddings=embedding
    )

def search_by_category(category):
    articles = load_articles()

    return [
        article for article in articles
        if article["category"].lower() == category.lower()
    ]


if __name__ == "__main__":
    print("DOCUMENT MANAGEMENT")
    print("===================")
    print("JSON articles:", len(list_documents()))
    print("ChromaDB documents:", collection.count())

    for article in list_documents():
        print(article["id"], "-", article["title"])
