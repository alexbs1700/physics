"""Experiment tracking with MLflow, in a local database outside git."""

import json
import math
import time
from typing import Any

import mlflow
import pandas as pd
from mlflow.entities import Metric

from double_pendulum.config import PROJECT_ROOT


def set_up_tracking(config: dict[str, Any]) -> None:
    """Select the local MLflow database and experiment, and create them if needed.

    Args:
        config: Full project configuration.
    """
    tracking = config["ml"]["tracking"]
    directory = PROJECT_ROOT / tracking["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{directory / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(tracking["experiment_name"]) is None:
        mlflow.create_experiment(
            tracking["experiment_name"], (directory / "artifacts").as_uri()
        )
    mlflow.set_experiment(tracking["experiment_name"])


def log_finite_metrics(metrics: dict[str, float]) -> None:
    """Log the finite metrics to the active run.

    MLflow would store an infinite horizon as 1.8e308, so it is left out.

    Args:
        metrics: Value of each metric.
    """
    mlflow.log_metrics(
        {name: value for name, value in metrics.items() if math.isfinite(value)}
    )


def log_loss_history(
    run_id: str, metric_name: str, losses: list[float], interval: int
) -> None:
    """Log a loss curve in a single write.

    Args:
        run_id: Identifier of the MLflow run.
        metric_name: Name of the curve.
        losses: Dimensionless loss at steps 0, interval, 2 interval...
        interval: Optimizer steps or trees between values.
    """
    timestamp = int(time.time() * 1000)
    metrics = [
        Metric(metric_name, loss, timestamp, index * interval)
        for index, loss in enumerate(losses)
    ]
    mlflow.MlflowClient().log_batch(run_id, metrics=metrics)


def log_training_runs(df_runs: pd.DataFrame, config: dict[str, Any]) -> None:
    """Log one MLflow run per training.

    The trainings are parallel processes, so the main process logs them when they
    finish. This avoids simultaneous writes to the database.

    Args:
        df_runs: One row per training, as saved by `train.py`.
        config: Full project configuration.
    """
    set_up_tracking(config)
    ml = config["ml"]
    for run in df_runs.to_dict("records"):
        is_xgboost = run["model"].startswith("xgboost")
        training = ml["xgboost"] if is_xgboost else ml["training"]
        fixed_settings = {
            name: value for name, value in training.items() if name != "seeds"
        }
        tags = {name: str(run[name]) for name in ("model", "seed", "selected")}
        with mlflow.start_run(run_name=run["file_stem"], tags=tags) as active_run:
            mlflow.log_params(
                {"model": run["model"], "seed": run["seed"], "lambda_energy": 0}
                | fixed_settings
                | json.loads(run["settings"])
            )
            log_finite_metrics(
                {
                    "training_time": run["training_time"],
                    "validation/mean_horizon": run["mean_horizon"],
                    "validation/derivative_error": run["derivative_error"],
                    "validation/energy_drift": run["energy_drift"],
                }
            )
            log_loss_history(
                active_run.info.run_id,
                "loss/validation_rmse" if is_xgboost else "loss/training",
                run["loss_history"],
                training["history_interval"],
            )
            mlflow.log_dict(config, "config.json")


def find_selected_run(model_name: str, seed: int) -> str | None:
    """Find the latest run of a selected model in the active experiment.

    Args:
        model_name: Value of the tag `model`.
        seed: Value of the tag `seed`.

    Returns:
        Run identifier, or None if the model was never logged.
    """
    runs = mlflow.search_runs(
        filter_string=(
            f"tags.model = '{model_name}' and tags.seed = '{seed}' "
            "and tags.selected = 'True'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
        output_format="list",
    )
    return runs[0].info.run_id if runs else None


def log_evaluation(
    df_summary: pd.DataFrame, split: str, config: dict[str, Any]
) -> None:
    """Add the metrics of one split to the run of each evaluated model.

    The reference models have no training, so their run is created here.

    Args:
        df_summary: Output of `summarize_metrics`.
        split: validation or test, used as a prefix of the metrics.
        config: Full project configuration.
    """
    set_up_tracking(config)
    for (model_name, seed), df_model in df_summary.groupby(["model", "seed"]):
        tags = {"model": model_name, "seed": str(seed), "selected": "True"}
        run_id = find_selected_run(model_name, seed)
        run_name = None if run_id else model_name
        with mlflow.start_run(run_id=run_id, run_name=run_name, tags=tags):
            for (energy_group, _, _), row in df_model.iterrows():
                log_finite_metrics(
                    {
                        f"{split}_{energy_group}/{metric}": value
                        for metric, value in row.items()
                    }
                )
