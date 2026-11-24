
import json
import tempfile
from pathlib import Path

import dagshub
import mlflow
import mlflow.sklearn

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. CONNECT TO DAGSHUB AND MLFLOW
# --------------------------------------------------

dagshub.init(
    repo_owner="anishachii",
    repo_name="SupportIQ",
    mlflow=True
)

mlflow.set_experiment("SupportIQ-Baseline-Classification-Grouped")


# --------------------------------------------------
# 2. DEFINE CLASSIFICATION TASKS
# --------------------------------------------------

targets = ["topic", "priority", "sentiment", "routing"]

splits_dir = Path("data/processed/splits")


# --------------------------------------------------
# 3. TRAIN AND EVALUATE EACH MODEL
# --------------------------------------------------

for target in targets:

    print("\n" + "=" * 55)
    print("TRAINING MODEL FOR:", target.upper())
    print("=" * 55)

    # Load training, validation and testing datasets
    train_df = pd.read_csv(splits_dir / f"{target}_train.csv")
    val_df = pd.read_csv(splits_dir / f"{target}_validation.csv")
    test_df = pd.read_csv(splits_dir / f"{target}_test.csv")

    X_train = train_df["text"]
    y_train = train_df[target]

    X_val = val_df["text"]
    y_val = val_df[target]

    X_test = test_df["text"]
    y_test = test_df[target]

    # Build the machine-learning pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=50000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                stop_words="english"
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    # Start an MLflow experiment run
    with mlflow.start_run(run_name=f"LogisticRegression_{target}"):

        # Log model parameters
        mlflow.log_params({
            "model": "Logistic Regression",
            "vectorizer": "TF-IDF",
            "target": target,
            "max_features": 50000,
            "ngram_range": "(1, 2)",
            "max_iter": 1000,
            "class_weight": "balanced",
            "training_samples": len(train_df)
        })

        # Train the model
        model.fit(X_train, y_train)

        # Predictions
        val_predictions = model.predict(X_val)
        test_predictions = model.predict(X_test)

        # Calculate evaluation metrics
        results = {}

        for split_name, actual, predicted in [
            ("validation", y_val, val_predictions),
            ("test", y_test, test_predictions)
        ]:

            metrics = {
                f"{split_name}_accuracy": accuracy_score(actual, predicted),
                f"{split_name}_precision_macro": precision_score(
                    actual, predicted, average="macro", zero_division=0
                ),
                f"{split_name}_recall_macro": recall_score(
                    actual, predicted, average="macro", zero_division=0
                ),
                f"{split_name}_f1_macro": f1_score(
                    actual, predicted, average="macro", zero_division=0
                )
            }

            results.update(metrics)

        # Log metrics in MLflow
        mlflow.log_metrics(results)

        # Print test results
        print("\nTEST RESULTS")
        print("-----------------------------")

        for metric_name, value in results.items():
            if metric_name.startswith("test_"):
                print(f"{metric_name}: {value:.4f}")

        # Generate confusion matrix and classification report
        report = classification_report(
            y_test,
            test_predictions,
            output_dict=True,
            zero_division=0
        )

        matrix = confusion_matrix(
            y_test,
            test_predictions,
            labels=model.classes_
        )

        with tempfile.TemporaryDirectory() as temp_dir:

            # Save confusion matrix
            display = ConfusionMatrixDisplay(
                confusion_matrix=matrix,
                display_labels=model.classes_
            )

            display.plot(xticks_rotation="vertical")
            plt.title(f"Confusion Matrix - {target}")
            plt.tight_layout()

            matrix_path = Path(temp_dir) / "confusion_matrix.png"
            plt.savefig(matrix_path, dpi=150)
            plt.close()

            # Save classification report
            report_path = Path(temp_dir) / "classification_report.json"

            with open(report_path, "w", encoding="utf-8") as file:
                json.dump(report, file, indent=4)

            # Upload evaluation artifacts to MLflow
            mlflow.log_artifact(str(matrix_path))
            mlflow.log_artifact(str(report_path))

        # Save trained model in MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model"
        )

        print("\nModel and evaluation artifacts logged to MLflow.")

    print("\nCOMPLETED:", target.upper())


print("\n" + "=" * 55)
print("ALL FOUR BASELINE MODELS COMPLETED")
print("=" * 55)
