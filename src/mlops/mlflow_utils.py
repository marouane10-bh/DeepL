from __future__ import annotations

from pathlib import Path

import mlflow


def log_run_metrics(metrics):
    for k, v in metrics.items():
        mlflow.log_metric(k, float(v))


def log_run_artifacts(model):
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "weights.h5"
    model.save(weights_path)
    mlflow.log_artifact(str(weights_path))
