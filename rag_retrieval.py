
import chromadb
from sentence_transformers import SentenceTransformer

# Load the same embedding model used for the knowledge base
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to the persistent ChromaDB database
client = chromadb.PersistentClient(
    path="artifacts/rag/chroma_db"
)

collection = client.get_collection(
    name="support_knowledge"
)


def retrieve_solutions(ticket_text, top_k=3):

    # Convert the incoming ticket into an embedding
    query_embedding = model.encode(
        [ticket_text]
    ).tolist()

    # Search for the most similar knowledge-base articles
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    # Display retrieved articles
    retrieved_articles = []

    for i in range(len(results["ids"][0])):

        document = results["documents"][0][i]
        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        retrieved_articles.append({
            "id": results["ids"][0][i],
            "title": metadata["title"],
            "category": metadata["category"],
            "source": metadata["source"],
            "document": document,
            "cosine_distance": round(distance, 4)
        })

    return retrieved_articles


# Test with a realistic support ticket
if __name__ == "__main__":

    test_ticket = (
        "My data connector stopped synchronizing. "
        "The dashboard still displays old information."
    )

    results = retrieve_solutions(test_ticket)

    print("\nCUSTOMER TICKET:")
    print(test_ticket)

    print("\nRETRIEVED KNOWLEDGE BASE ARTICLES:")

    for article in results:
        print("\n------------------------------")
        print("ID:", article["id"])
        print("Title:", article["title"])
        print("Category:", article["category"])
        print("Source:", article["source"])
        print("Cosine distance:", article["cosine_distance"])
        print("Document:", article["document"])
