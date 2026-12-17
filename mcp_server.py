
from mcp.server.fastmcp import FastMCP

from rag_retrieval import retrieve_solutions
from document_manager import list_documents

mcp = FastMCP("SupportIQ")


@mcp.tool()
def search_knowledge(query: str) -> str:
    """Search the SupportIQ knowledge base for relevant solutions."""

    articles = retrieve_solutions(query, top_k=3)

    if not articles:
        return "No relevant articles found."

    results = []

    for article in articles:
        results.append(
            f"ID: {article['id']}\n"
            f"Title: {article['title']}\n"
            f"Category: {article['category']}\n"
            f"Content: {article['document']}\n"
            f"Distance: {article['cosine_distance']}"
        )

    return "\n\n".join(results)


@mcp.tool()
def list_knowledge_articles() -> str:
    """List all articles in the SupportIQ knowledge base."""

    articles = list_documents()

    return "\n".join(
        f"{article['id']} - {article['title']} "
        f"({article['category']})"
        for article in articles
    )


@mcp.tool()
def get_incident_details(incident_id: str) -> str:
    """Retrieve a stored SupportIQ incident by its ID."""

    import json
    from pathlib import Path

    store_path = Path("incidents_store.json")

    if not store_path.exists():
        return "Incident store not found."

    with open(store_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    incidents = data.get("new_incidents", [])

    for incident in incidents:
        if str(incident.get("id")) == incident_id:
            return json.dumps(incident, indent=2)

    return f"Incident {incident_id} was not found."


if __name__ == "__main__":
    mcp.run()
