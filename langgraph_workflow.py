
import requests
from typing import TypedDict

import re

from langgraph.graph import StateGraph, END
from rag_retrieval import retrieve_solutions


# Ollama configuration
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "llama3:latest"


# Workflow state
class SupportState(TypedDict):
    ticket: str
    articles: list
    context: str
    answer: str


# Stage 1: Retrieve relevant knowledge articles
def retrieve_node(state: SupportState):
    articles = retrieve_solutions(
        state["ticket"],
        top_k=3
    )

    return {"articles": articles}


# Stage 2: Analyze retrieved evidence
def analyze_node(state: SupportState):
    articles = state["articles"]

    if not articles:
        return {"context": "No relevant articles found."}

    context = "\n\n".join(
        f"""
Article ID: {article['id']}
Title: {article['title']}
Category: {article['category']}
Distance: {article['cosine_distance']}
Content: {article['document']}
"""
        for article in articles
    )

    return {"context": context}


# Stage 3: Generate a grounded answer using Ollama
def generate_node(state: SupportState):

    context = state.get("context", "")
    print("\nDEBUG - KNOWLEDGE SENT TO OLLAMA:")
    print(context)

    if not state["articles"]:
        return {
            "answer": (
                "I could not find relevant knowledge-base articles. "
                "Please provide more details about the issue."
            )
        }

    prompt = f"""
You are SupportIQ, a technical support assistant.

CUSTOMER TICKET:
{state['ticket']}

RETRIEVED KNOWLEDGE:
{context}

INSTRUCTIONS:
1. Identify the customer's actual problem.
2. Prioritize the most relevant retrieved article.
3. A lower cosine distance indicates a closer match.
4. Do not confuse synchronization with authentication.
5. Do not invent solutions or information.
6. Use only evidence supported by the retrieved articles.
7. Cite the article ID used, such as (KB002).
8. If evidence is insufficient, clearly say so.

Provide a concise and accurate technical support answer.
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2
            }
        },
        timeout=180
    )

    response.raise_for_status()

    answer = response.json()["response"].strip()

    return {"answer": answer}


# Build the LangGraph workflow
workflow = StateGraph(SupportState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("analyze", analyze_node)
workflow.add_node("generate", generate_node)

workflow.set_entry_point("retrieve")

workflow.add_edge("retrieve", "analyze")
workflow.add_edge("analyze", "generate")
workflow.add_edge("generate", END)

support_graph = workflow.compile()


# Public function to run the workflow
def run_support_workflow(ticket):

    result = support_graph.invoke({
        "ticket": ticket,
        "articles": [],
        "answer": ""
    })

    return result


def validate_citations(answer, articles):
    valid_ids = {article["id"] for article in articles}

    cited_ids = set(re.findall(r"KB\d+", answer))

    invalid_ids = cited_ids - valid_ids

    if invalid_ids:
        return (
            "The generated answer contained invalid citations: "
            + ", ".join(sorted(invalid_ids))
            + ". Please regenerate the answer using only these valid articles: "
            + ", ".join(sorted(valid_ids))
        )

    return answer


# Test
if __name__ == "__main__":

    ticket = (
        "My connector stopped synchronizing "
        "and my dashboard shows old data."
    )

    print("\nSUPPORTIQ LANGGRAPH WORKFLOW")
    print("=" * 45)

    result = run_support_workflow(ticket)

    print("\nRETRIEVED ARTICLES:")

    for article in result["articles"]:
        print(
            article["id"],
            "-",
            article["title"],
            "| Distance:",
            article["cosine_distance"]
        )

    print("\nAI GENERATED ANSWER:")
    print(result["answer"])
