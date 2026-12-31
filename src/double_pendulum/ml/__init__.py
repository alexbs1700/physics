"""Machine learning models of the double pendulum and their evaluation."""

import os

# MLflow sends usage statistics by default. It reads this variable when imported.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
