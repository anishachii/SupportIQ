
import pandas as pd
import torch
import numpy as np

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    classification_report
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

MODEL_PATH = "artifacts/distilbert_sentiment"
TEST_PATH = "data/processed/splits/sentiment_test.csv"

CONFIDENCE_THRESHOLD = 0.90
BATCH_SIZE = 8


# =====================================================
# 2. LOAD MODEL AND TOKENIZER
# =====================================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

device = torch.device("cpu")
model.to(device)
model.eval()

print("DistilBERT model loaded successfully.")


# =====================================================
# 3. LOAD TEST DATA
# =====================================================

test_df = pd.read_csv(TEST_PATH)

print("\nTest dataset:", test_df.shape)


# =====================================================
# 4. PREDICTION FUNCTION
# =====================================================

def predict_with_confidence(texts):

    predictions = []
    confidences = []

    for i in range(0, len(texts), BATCH_SIZE):

        batch = texts[i:i + BATCH_SIZE].tolist()

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

        predictions.extend(prediction.cpu().numpy())
        confidences.extend(confidence.cpu().numpy())

    return np.array(predictions), np.array(confidences)


# =====================================================
# 5. GENERATE PREDICTIONS
# =====================================================

predictions, confidences = predict_with_confidence(
    test_df["text"]
)

id_to_label = model.config.id2label

predicted_labels = [
    id_to_label[int(pred)]
    for pred in predictions
]


# =====================================================
# 6. CREATE RESULTS
# =====================================================

results = test_df.copy()

results["predicted_sentiment"] = predicted_labels
results["confidence"] = confidences

results["needs_human_review"] = (
    results["confidence"] < CONFIDENCE_THRESHOLD
)


# =====================================================
# 7. OVERALL TEST PERFORMANCE
# =====================================================

overall_accuracy = accuracy_score(
    results["sentiment"],
    results["predicted_sentiment"]
)

print("\n" + "=" * 60)
print("OVERALL TEST PERFORMANCE")
print("=" * 60)

print(f"Test tickets: {len(results)}")
print(f"Overall accuracy: {overall_accuracy:.4f}")

print("\nClassification report:")

print(
    classification_report(
        results["sentiment"],
        results["predicted_sentiment"],
        zero_division=0
    )
)


# =====================================================
# 8. HUMAN REVIEW PERFORMANCE
# =====================================================

accepted = results["confidence"] >= CONFIDENCE_THRESHOLD
reviewed = ~accepted

accepted_count = accepted.sum()
review_count = reviewed.sum()

coverage = accepted_count / len(results)

review_rate = review_count / len(results)

if accepted_count > 0:

    accepted_accuracy = accuracy_score(
        results.loc[accepted, "sentiment"],
        results.loc[accepted, "predicted_sentiment"]
    )

else:
    accepted_accuracy = 0


if review_count > 0:

    flagged_accuracy = accuracy_score(
        results.loc[reviewed, "sentiment"],
        results.loc[reviewed, "predicted_sentiment"]
    )

else:
    flagged_accuracy = 0


print("\n" + "=" * 60)
print("HUMAN REVIEW EVALUATION")
print("=" * 60)

print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")

print(f"Automatically accepted: {accepted_count}")
print(f"Sent for human review: {review_count}")

print(f"Automatic coverage: {coverage:.2%}")
print(f"Human review rate: {review_rate:.2%}")

print(f"Accepted tickets accuracy: {accepted_accuracy:.2%}")
print(f"Flagged tickets accuracy: {flagged_accuracy:.2%}")


# =====================================================
# 9. SAVE TEST RESULTS
# =====================================================

OUTPUT_PATH = (
    "data/processed/sentiment_confidence_test.csv"
)

results.to_csv(OUTPUT_PATH, index=False)

print("\nTest predictions saved to:", OUTPUT_PATH)
print("TEST EVALUATION COMPLETED SUCCESSFULLY.")
