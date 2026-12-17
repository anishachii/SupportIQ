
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
# 1. EIGHT TEST QUESTIONS
# ==========================================

TEST_CASES = [
    {
        "question": "My connector is not synchronizing and the data is outdated.",
        "reference": "Check synchronization status, network connectivity and API permissions. Restart synchronization and inspect error logs."
    },
    {
        "question": "My API key is invalid and the connector cannot authenticate.",
        "reference": "Verify the API key and authentication credentials, then reconnect the connector."
    },
    {
        "question": "My dashboard is blank and does not load.",
        "reference": "Check dashboard loading issues and verify that the dashboard service and data source are available."
    },
    {
        "question": "I receive the same alert notification multiple times.",
        "reference": "Check alert configuration and notification rules to identify duplicate notifications."
    },
    {
        "question": "My invoice contains an unexpected charge.",
        "reference": "Review invoice details and subscription billing information to identify the discrepancy."
    },
    {
        "question": "I invited a colleague but they never received the invitation.",
        "reference": "Verify the invitation email address and check the user invitation status."
    },
    {
        "question": "I cannot export my report.",
        "reference": "Check report export settings and verify that the report generation and export process completed correctly."
    },
    {
        "question": "A user cannot access our workspace.",
        "reference": "Check workspace permissions, user access settings and the assigned role."
    }
]


# ==========================================
# 2. GENERATE ANSWER USING OLLAMA
# ==========================================

def generate_answer(question, contexts):

    prompt = f"""
You are SupportIQ, a technical support assistant.

Answer using ONLY the knowledge provided.

Question:
{question}

Knowledge:
{chr(10).join(contexts)}

Rules:
- Give only practical solutions.
- Use short, direct sentences.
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
            "options": {"temperature": 0.2}
        },
        timeout=180
    )

    response.raise_for_status()

    answer = response.json()["response"]

    answer = re.sub(
        r"(?im)^.*(?:Source:|ID:)\s*.*$",
        "",
        answer
    )

    return answer.strip()


# ==========================================
# 3. EVALUATE ALL QUESTIONS
# ==========================================

async def evaluate():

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

    metrics = {
        "Faithfulness": Faithfulness(llm=evaluator_llm),

        "Answer Relevancy": AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings
        ),

        "Context Precision": ContextPrecision(llm=evaluator_llm),

        "Context Recall": ContextRecall(llm=evaluator_llm)
    }

    scores = {name: [] for name in metrics}

    for index, test in enumerate(TEST_CASES, start=1):

        question = test["question"]
        reference = test["reference"]

        print(f"\n{'=' * 50}")
        print(f"TEST {index}/8")
        print(question)

        # Retrieve documents
        articles = retrieve_solutions(question, top_k=3)

        if not articles:
            print("No documents retrieved. Skipping.")
            continue

        contexts = [article["document"] for article in articles]

        print("Retrieved:", [a["id"] for a in articles])

        # Generate answer
        answer = generate_answer(question, contexts)

        # Attach verified source
        answer += (
            f"\n\nSource: {articles[0]['id']} "
            f"- {articles[0]['title']}"
        )

        print("Answer:", answer)

        # Evaluate four metrics
        arguments = {
            "Faithfulness": {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts
            },
            "Answer Relevancy": {
                "user_input": question,
                "response": answer
            },
            "Context Precision": {
                "user_input": question,
                "reference": reference,
                "retrieved_contexts": contexts
            },
            "Context Recall": {
                "user_input": question,
                "retrieved_contexts": contexts,
                "reference": reference
            }
        }

        for name, metric in metrics.items():

            try:
                result = await metric.ascore(**arguments[name])
                score = float(result.value)

                scores[name].append(score)

                print(f"{name}: {score:.4f}")

            except Exception as error:
                print(f"{name} failed: {error}")

    # ======================================
    # 4. FINAL AVERAGES
    # ======================================

    print("\n========== FINAL RAGAS BENCHMARK ==========")

    for name, values in scores.items():

        if values:
            average = sum(values) / len(values)
            print(f"{name}: {average:.4f} ({len(values)} tests)")
        else:
            print(f"{name}: No scores")

    all_scores = [
        score
        for values in scores.values()
        for score in values
    ]

    if all_scores:
        print(f"\nOverall average: {sum(all_scores) / len(all_scores):.4f}")

    print("===========================================")

    await client.close()


if __name__ == "__main__":
    asyncio.run(evaluate())
