
import json
import numpy as np
import pandas as pd
import torch
import mlflow
import dagshub

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MODEL_NAME = "distilbert-base-uncased"
TARGET = "sentiment"
SPLITS_DIR = Path("data/processed/splits")
OUTPUT_DIR = Path("artifacts/distilbert_sentiment")

MAX_LENGTH = 128
BATCH_SIZE = 4
EPOCHS = 2
LEARNING_RATE = 2e-5

# Use CPU
device = torch.device("cpu")
print("Training device:", device)

# --------------------------------------------------
# 2. Load grouped train / validation / test data
# --------------------------------------------------

train_df = pd.read_csv(SPLITS_DIR / "sentiment_train.csv")
val_df = pd.read_csv(SPLITS_DIR / "sentiment_validation.csv")
test_df = pd.read_csv(SPLITS_DIR / "sentiment_test.csv")

labels = sorted(train_df[TARGET].unique())

label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for label, i in label2id.items()}

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Testing samples:", len(test_df))
print("Labels:", labels)

# --------------------------------------------------
# 3. Load tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# --------------------------------------------------
# 4. Tokenize ticket text
# --------------------------------------------------

class TicketDataset(torch.utils.data.Dataset):

    def __init__(self, dataframe):
        self.texts = dataframe["text"].fillna("").tolist()
        self.labels = [
            label2id[label] for label in dataframe[TARGET]
        ]

        self.encodings = tokenizer(
            self.texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: torch.tensor(value[index])
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(self.labels[index])
        return item


train_dataset = TicketDataset(train_df)
val_dataset = TicketDataset(val_df)
test_dataset = TicketDataset(test_df)

# --------------------------------------------------
# 5. Load pretrained DistilBERT
# --------------------------------------------------

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
)

# --------------------------------------------------
# 6. Define evaluation metrics
# --------------------------------------------------

def compute_metrics(eval_pred):

    logits, true_labels = eval_pred
    predictions = np.argmax(logits, axis=1)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            true_labels,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    accuracy = accuracy_score(true_labels, predictions)

    return {
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1
    }

# --------------------------------------------------
# 7. Configure training
# --------------------------------------------------

training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=100,
    report_to="none",
    use_cpu=True,
    seed=42
)

# --------------------------------------------------
# 8. Connect MLflow to DagsHub
# --------------------------------------------------

dagshub.init(
    repo_owner="anishachii",
    repo_name="SupportIQ",
    mlflow=True
)

mlflow.set_experiment("SupportIQ-DistilBERT-Sentiment")

# --------------------------------------------------
# 9. Train and evaluate
# --------------------------------------------------

with mlflow.start_run(run_name="DistilBERT_Sentiment"):

    mlflow.log_params({
        "model": MODEL_NAME,
        "target": TARGET,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "max_length": MAX_LENGTH,
        "training_samples": len(train_df)
    })

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )

    print("\nSTARTING DISTILBERT TRAINING")
    trainer.train()

    print("\nEVALUATING ON TEST DATA")
    predictions = trainer.predict(test_dataset)

    predicted_ids = np.argmax(
        predictions.predictions,
        axis=1
    )

    true_ids = predictions.label_ids

    report = classification_report(
        true_ids,
        predicted_ids,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0
    )

    print("\nTEST RESULTS")
    print(json.dumps(report, indent=2))

    # Log test metrics
    mlflow.log_metrics({
        "test_accuracy": report["accuracy"],
        "test_precision_macro": report["macro avg"]["precision"],
        "test_recall_macro": report["macro avg"]["recall"],
        "test_f1_macro": report["macro avg"]["f1-score"]
    })

    # Save and log classification report
    with open("distilbert_classification_report.json", "w") as file:
        json.dump(report, file, indent=2)

    mlflow.log_artifact("distilbert_classification_report.json")

    # Save trained model and tokenizer locally
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    print("\nDISTILBERT TRAINING COMPLETED")
