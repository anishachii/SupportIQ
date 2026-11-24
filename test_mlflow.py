
import dagshub
import mlflow

# Connect to our DagsHub repository
dagshub.init(
    repo_owner="anishachii",
    repo_name="SupportIQ",
    mlflow=True
)

# Create an experiment
mlflow.set_experiment("SupportIQ-Setup-Test")

# Record a test run
with mlflow.start_run(run_name="first_connection_test"):

    mlflow.log_param("project", "SupportIQ")
    mlflow.log_param("model_type", "connection_test")

    mlflow.log_metric("test_accuracy", 0.95)

    mlflow.log_text(
        "MLflow connection successful!",
        "connection_test.txt"
    )

print("MLFLOW CONNECTION SUCCESSFUL")
