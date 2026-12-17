
import time
from rag_retrieval import retrieve_solutions


test_cases = [
    {
        "query": "My integration stopped syncing and data is outdated.",
        "expected": "KB002"
    },
    {
        "query": "The API key is invalid and I cannot connect my account.",
        "expected": "KB001"
    },
    {
        "query": "My dashboard is blank and refuses to load.",
        "expected": "KB004"
    },
    {
        "query": "I receive repeated notifications for the same alert.",
        "expected": "KB008"
    },
    {
        "query": "My invoice contains an unexpected charge.",
        "expected": "KB012"
    },
    {
        "query": "I cannot invite a new user to my workspace.",
        "expected": "KB015"
    },
    {
        "query": "My report export is failing.",
        "expected": "KB011"
    },
    {
        "query": "I cannot access my workspace.",
        "expected": "KB014"
    }
]


hit_at_1 = 0
hit_at_3 = 0
reciprocal_ranks = []
retrieval_times = []

print("\nSUPPORTIQ RAG BENCHMARK")
print("=" * 45)

for test in test_cases:

    start = time.perf_counter()

    results = retrieve_solutions(test["query"], top_k=3)

    elapsed = time.perf_counter() - start
    retrieval_times.append(elapsed)

    retrieved_ids = [a["id"] for a in results]
    expected = test["expected"]

    if retrieved_ids and retrieved_ids[0] == expected:
        hit_at_1 += 1

    if expected in retrieved_ids:
        hit_at_3 += 1
        rank = retrieved_ids.index(expected) + 1
        reciprocal_ranks.append(1 / rank)
    else:
        reciprocal_ranks.append(0)

    print("\nQuery:", test["query"])
    print("Expected:", expected)
    print("Retrieved:", retrieved_ids)


total = len(test_cases)

print("\n" + "=" * 45)
print("BENCHMARK RESULTS")
print("=" * 45)

print("Hit@1:", round(hit_at_1 / total, 4))
print("Hit@3:", round(hit_at_3 / total, 4))
print("MRR:", round(sum(reciprocal_ranks) / total, 4))
print(
    "Average retrieval time:",
    round(sum(retrieval_times) / total, 4),
    "seconds"
)
