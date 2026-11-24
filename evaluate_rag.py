
from rag_retrieval import retrieve_solutions

# Test questions and their expected knowledge-base articles
test_cases = [
    {
        "query": "My integration stopped syncing and data is outdated.",
        "expected_id": "KB002"
    },
    {
        "query": "The API key is invalid and I cannot connect my account.",
        "expected_id": "KB001"
    },
    {
        "query": "My dashboard is blank and refuses to load.",
        "expected_id": "KB004"
    },
    {
        "query": "I receive repeated notifications for the same alert.",
        "expected_id": "KB008"
    },
    {
        "query": "My invoice contains an unexpected charge.",
        "expected_id": "KB012"
    }
]

hit_at_1 = 0
hit_at_3 = 0

print("RAG RETRIEVAL EVALUATION")
print("=" * 50)

for test in test_cases:

    results = retrieve_solutions(test["query"], top_k=3)

    retrieved_ids = [article["id"] for article in results]
    expected_id = test["expected_id"]

    top_1_hit = retrieved_ids[0] == expected_id
    top_3_hit = expected_id in retrieved_ids

    hit_at_1 += int(top_1_hit)
    hit_at_3 += int(top_3_hit)

    print("\nQuery:", test["query"])
    print("Expected:", expected_id)
    print("Retrieved:", retrieved_ids)
    print("Hit@1:", top_1_hit)
    print("Hit@3:", top_3_hit)

total = len(test_cases)

print("\n" + "=" * 50)
print("FINAL RESULTS")
print("Hit@1:", round(hit_at_1 / total, 4))
print("Hit@3:", round(hit_at_3 / total, 4))
print("Total test queries:", total)
