
import asyncio
import re
import requests
import instructor

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)

from rag_retrieval import retrieve_solutions


# ==========================================
# 1. TEST QUESTION AND REFERENCE
# ==========================================

question = "The connector is not synchronizing and the data is outdated."

reference = (
    "Check the connector status and last synchronization time. "
    "Verify network connectivity and API permissions. "
    "Restart synchronization and inspect error logs for failed requests."
)


# ==========================================
# 2. RETRIEVE DOCUMENTS FROM CHROMADB
# ==========================================

print("\nRetrieving documents from ChromaDB...")

articles = retrieve_solutions(question, top_k=3)

if not articles:
    raise RuntimeError("No articles retrieved from ChromaDB.")

contexts = [article["document"] for article in articles]

print("\nRetrieved articles:")

for article in articles:
    print(f"- {article['id']}: {article['title']}")

# Best retrieved article
best_article = articles[0]


# ==========================================
# 3. GENERATE ANSWER USING OLLAMA
# ==========================================

print("\nGenerating answer with Ollama...")

prompt = f"""
You are SupportIQ, a technical support assistant.

Answer the user's question using ONLY the knowledge provided.

Question:
{question}

Knowledge:
{chr(10).join(contexts)}

Rules:
- Give only the practical solution.
- Use short, direct sentences.
- Avoid greetings and unnecessary introductions.
- Do not repeat the user's question.
- Do not invent troubleshooting steps.
- Do not generate article IDs or citations.
- Maximum 80 words.
"""

response = requests.post(
    "http://127.0.0.1:11434/api/generate",
    json={
        "model": "llama3:latest",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2
        }
    },
    timeout=180
)

response.raise_for_status()

answer = response.json()["response"]


# ==========================================
# 4. CLEAN ANSWER AND ENFORCE CITATION
# ==========================================

# Remove model-generated citations and placeholders
answer = re.sub(
    r"(?im)^.*(?:Source:|ID:)\s*.*$",
    "",
    answer
)

answer = re.sub(
    r"\[insert ID here\]|\[No specific ID provided\]",
    "",
    answer,
    flags=re.IGNORECASE
)

# Remove excessive whitespace
answer = re.sub(r"\n{3,}", "\n\n", answer)
answer = answer.strip()

# Add verified citation from ChromaDB
answer += (
    f"\n\nSource: {best_article['id']} "
    f"- {best_article['title']}"
)

print("\nGenerated answer:")
print(answer)


# ==========================================
# 5. CONFIGURE RAGAS WITH LOCAL OLLAMA
# ==========================================

print("\nConfiguring Ragas evaluator...")

client = AsyncOpenAI(
    api_key="ollama",
    base_url="http://127.0.0.1:11434/v1",
    timeout=180
)

evaluator_llm = llm_factory(
    "llama3:latest",
    client=client,
    mode=instructor.Mode.MD_JSON
)

evaluator_embeddings = HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)


# ==========================================
# 6. EVALUATE RAG PIPELINE
# ==========================================

async def evaluate():

    metrics = {
        "Faithfulness": (
            Faithfulness(llm=evaluator_llm),
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts
            }
        ),

        "Answer Relevancy": (
            AnswerRelevancy(
                llm=evaluator_llm,
                embeddings=evaluator_embeddings
            ),
            {
                "user_input": question,
                "response": answer
            }
        ),

        "Context Precision": (
            ContextPrecision(llm=evaluator_llm),
            {
                "user_input": question,
                "reference": reference,
                "retrieved_contexts": contexts
            }
        ),

        "Context Recall": (
            ContextRecall(llm=evaluator_llm),
            {
                "user_input": question,
                "retrieved_contexts": contexts,
                "reference": reference
            }
        )
    }

    results = {}

    for name, (metric, arguments) in metrics.items():

        print(f"\nEvaluating {name}...")

        try:
            result = await metric.ascore(**arguments)

            results[name] = result.value

            print(f"{name}: {result.value:.4f}")

        except Exception as error:
            print(f"{name} failed: {error}")

    # ======================================
    # 7. DISPLAY RESULTS
    # ======================================

    print("\n========== RAGAS RESULTS ==========")

    if results:
        for name, score in results.items():
            print(f"{name}: {score:.4f}")

        average = sum(results.values()) / len(results)

        print(f"\nAverage score: {average:.4f}")

    else:
        print("No metrics were successfully calculated.")

    print("==================================")

    await client.close()


# ==========================================
# 8. RUN EVALUATION
# ==========================================

if __name__ == "__main__":
    asyncio.run(evaluate())
