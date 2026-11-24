
import pandas as pd
import torch
import numpy as np

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score


# =====================================================
# 1. LOAD MODEL AND TOKENIZER
# =====================================================

MODEL_PATH = "artifacts/distilbert_sentiment"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

device = torch.device("cpu")
model.to(device)
model.eval()

print("DistilBERT model loaded successfully.")


# =====================================================
# 2. LOAD VALIDATION DATA
# =====================================================

val_df = pd.read_csv(
    "data/processed/splits/sentiment_validation.csv"
)

print("\nValidation dataset:", val_df.shape)


# =====================================================
# 3. PREDICTION FUNCTION
# =====================================================

def predict_with_confidence(texts):

    predictions = []
    confidences = []

    for i in range(0, len(texts), 8):

        batch = texts[i:i + 8].tolist()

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
# 4. GENERATE PREDICTIONS
# =====================================================

predictions, confidences = predict_with_confidence(
    val_df["text"]
)

id_to_label = model.config.id2label

predicted_labels = [
    id_to_label[int(pred)]
    for pred in predictions
]


# =====================================================
# 5. CREATE RESULTS DATAFRAME
# =====================================================

results = val_df.copy()

results["predicted_sentiment"] = predicted_labels
results["confidence"] = confidences

# Temporary example threshold
INITIAL_THRESHOLD = 0.90

results["needs_human_review"] = (
    results["confidence"] < INITIAL_THRESHOLD
)


# =====================================================
# 6. DISPLAY EXAMPLE PREDICTIONS
# =====================================================

print("\nEXAMPLE PREDICTIONS")

print(
    results[
        [
            "text",
            "sentiment",
            "predicted_sentiment",
            "confidence",
            "needs_human_review"
        ]
    ].head(10).to_string(index=False)
)


# =====================================================
# 7. CONFIDENCE STATISTICS
# =====================================================

print("\nCONFIDENCE STATISTICS")

print(results["confidence"].describe())

print("\nHUMAN REVIEW SUMMARY")

print(results["needs_human_review"].value_counts())

review_count = results["needs_human_review"].sum()

review_percentage = (
    review_count / len(results)
) * 100

print(f"\nTickets requiring human review: {review_count}")
print(f"Human review rate: {review_percentage:.2f}%")


# =====================================================
# 8. VALIDATION ACCURACY
# =====================================================

validation_accuracy = accuracy_score(
    results["sentiment"],
    results["predicted_sentiment"]
)

print(f"\nValidation accuracy: {validation_accuracy:.4f}")


# =====================================================
# 9. COMPARE CONFIDENCE THRESHOLDS
# =====================================================

print("\n" + "=" * 75)
print("THRESHOLD COMPARISON")
print("=" * 75)

for threshold in [
    0.50,
    0.70,
    0.80,
    0.90,
    0.95,
    0.99,
    0.999
]:

    accepted = results["confidence"] >= threshold

    accepted_count = accepted.sum()
    review_count = (~accepted).sum()

    coverage = accepted_count / len(results)

    if accepted_count > 0:

        accepted_accuracy = accuracy_score(
            results.loc[accepted, "sentiment"],
            results.loc[accepted, "predicted_sentiment"]
        )

    else:
        accepted_accuracy = 0

    print(
        f"Threshold: {threshold:.3f} | "
        f"Accepted: {accepted_count:4d} | "
        f"Human review: {review_count:4d} | "
        f"Coverage: {coverage:.2%} | "
        f"Accepted accuracy: {accepted_accuracy:.2%}"
    )


# =====================================================
# 10. SAVE VALIDATION RESULTS
# =====================================================

results.to_csv(
    "data/processed/sentiment_confidence_validation.csv",
    index=False
)

print("\nValidation results saved successfully.")
