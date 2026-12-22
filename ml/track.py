"""MLflow experiment tracking (falls back to printing if mlflow is not installed)."""
import os
from contextlib import contextmanager

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # local file store; use a server URI in production
try:
    import mlflow
except ImportError:
    mlflow = None


@contextmanager
def run(name, params=None):
    if mlflow is None:
        yield lambda **m: print("metrics:", m)
        return
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment("domain-extractor")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params or {})
        yield lambda **m: mlflow.log_metrics(m)


def artifact(path):
    if mlflow is not None:
        mlflow.log_artifacts(path)
