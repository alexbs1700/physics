"""Training and hyperparameter search of the models."""

import itertools
import json
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from xgboost import XGBRegressor

from double_pendulum.config import PROJECT_ROOT, load_config
from double_pendulum.ml.evaluate import evaluate_model
from double_pendulum.ml.features import (
    compute_exact_derivatives,
    compute_scales,
    encode_states,
    load_split_states,
)
from double_pendulum.ml.losses import (
    build_xgboost_objective,
    compute_data_loss,
    compute_energy_loss,
    compute_power_scale,
)
from double_pendulum.ml.models import (
    NETWORK_CLASSES,
    DerivativeFunction,
    save_network,
    wrap_network,
    wrap_xgboost,
)
from double_pendulum.ml.tracking import log_training_runs


def train_network(
    network: nn.Module,
    states: np.ndarray,
    physics: dict[str, float],
    settings: dict[str, Any],
    training: dict[str, Any],
) -> list[float]:
    """Train a network in place on random batches of states.

    Args:
        network: Network that maps states `(n, 4)` to dz/dt `(n, 4)`.
        states: Training states with shape `(n, 4)`.
        physics: `physics` section of the configuration.
        settings: Hyperparameters, with `learning_rate` and optionally `lambda_energy`,
            the weight of the energy loss.
        training: `ml.training` section of the configuration.

    Returns:
        Loss of one batch every `history_interval` steps [-].
    """
    state_tensor = torch.from_numpy(states).float()
    target_tensor = torch.from_numpy(compute_exact_derivatives(states, physics)).float()
    power_scale = float(compute_power_scale(target_tensor))
    lambda_energy = settings.get("lambda_energy", 0)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, training["step_count"]
    )
    loss_history = []
    for step in range(training["step_count"]):
        batch = torch.randint(len(state_tensor), (training["batch_size"],))
        predictions, targets = network(state_tensor[batch]), target_tensor[batch]
        loss = compute_data_loss(predictions, targets, network.derivative_scales)
        if lambda_energy > 0:
            loss = loss + lambda_energy * compute_energy_loss(
                predictions, targets, power_scale
            )
        if step % training["history_interval"] == 0:
            loss_history.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return loss_history


def fit_network(
    model_name: str, settings: dict[str, Any], seed: int, config: dict[str, Any]
) -> tuple[nn.Module, list[float]]:
    """Create and train one network.

    Args:
        model_name: Key of `NETWORK_CLASSES`.
        settings: Hyperparameters `width`, `depth`, `learning_rate` and optionally
            `lambda_energy`.
        seed: Seed of the initial weights and the batches.
        config: Full project configuration.

    Returns:
        Trained network and its loss history.
    """
    # Runs are parallel processes, so each one uses a single thread.
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    states = load_split_states(config, "train").reshape(-1, 4)
    network = NETWORK_CLASSES[model_name](
        settings["width"],
        settings["depth"],
        *compute_scales(states, config["physics"]),
    )
    loss_history = train_network(
        network,
        states,
        config["physics"],
        settings,
        config["ml"]["training"],
    )
    return network, loss_history


def fit_xgboost(
    settings: dict[str, Any], config: dict[str, Any]
) -> tuple[XGBRegressor, list[float]]:
    """Fit XGBoost to the scaled derivatives.

    The number of trees is chosen with early stopping on the validation derivatives.

    Args:
        settings: Hyperparameters of `XGBRegressor`, and optionally `lambda_energy`,
            which replaces the squared error with the custom objective.
        config: Full project configuration.

    Returns:
        Fitted model, and the root mean square error of the scaled validation
        derivatives every `history_interval` trees [-].
    """
    physics, xgboost = config["physics"], config["ml"]["xgboost"]
    train_states = load_split_states(config, "train").reshape(-1, 4)
    validation_states = load_split_states(config, "validation").reshape(-1, 4)
    momentum_scales, derivative_scales = compute_scales(train_states, physics)
    tree_settings = dict(settings)
    if "lambda_energy" in settings:
        tree_settings["objective"] = build_xgboost_objective(
            compute_exact_derivatives(train_states, physics),
            derivative_scales,
            tree_settings.pop("lambda_energy"),
        )
    regressor = XGBRegressor(
        n_estimators=xgboost["tree_count"],
        early_stopping_rounds=xgboost["early_stopping_rounds"],
        n_jobs=1,
        eval_metric="rmse",
        **tree_settings,
    )
    (train_inputs, train_targets), (validation_inputs, validation_targets) = (
        (
            encode_states(states, momentum_scales),
            compute_exact_derivatives(states, physics) / derivative_scales,
        )
        for states in (train_states, validation_states)
    )
    regressor.fit(
        train_inputs,
        train_targets,
        eval_set=[(validation_inputs, validation_targets)],
        verbose=False,
    )
    validation_errors = regressor.evals_result()["validation_0"]["rmse"]
    return regressor, validation_errors[:: xgboost["history_interval"]]


def score_on_validation(
    compute_derivatives: DerivativeFunction, config: dict[str, Any]
) -> dict[str, float]:
    """Compute the validation scores used to choose hyperparameters.

    Args:
        compute_derivatives: Function that maps states `(n, 4)` to dz/dt `(n, 4)`.
        config: Full project configuration.

    Returns:
        `mean_horizon` [s], where unreached horizons count as the simulated time,
        `derivative_error` [-], the mean over the trajectories, and `energy_drift` [-],
        the median over the trajectories.
    """
    validation_states = load_split_states(config, "validation")
    train_states = load_split_states(config, "train").reshape(-1, 4)
    derivative_scales = compute_scales(train_states, config["physics"])[1]
    df_metrics, _ = evaluate_model(
        compute_derivatives, validation_states, derivative_scales, config
    )
    duration = config["integration"]["duration"]
    return {
        "mean_horizon": df_metrics["horizon"].clip(upper=duration).mean(),
        "derivative_error": df_metrics["derivative_error"].mean(),
        "energy_drift": df_metrics["energy_drift"].median(),
    }


def fit_model(
    model_name: str, settings: dict[str, Any], seed: int, config: dict[str, Any]
) -> dict[str, Any]:
    """Train one model, save it and score it on the validation trajectories.

    Args:
        model_name: `xgboost` or a key of `NETWORK_CLASSES`.
        settings: Hyperparameters of the model. The models with `lambda_energy` are
            named with the suffix `_energy`.
        seed: Seed of the networks. XGBoost is deterministic here and ignores it.
        config: Full project configuration.

    Returns:
        Settings, training time [s], loss history and validation scores.
    """
    models_directory = PROJECT_ROOT / config["ml"]["output_directory"] / "models"
    models_directory.mkdir(parents=True, exist_ok=True)
    settings_label = "_".join(f"{name}={value}" for name, value in settings.items())
    file_stem = f"{model_name}_{settings_label}_seed={seed}"
    start_time = time.perf_counter()
    if model_name == "xgboost":
        regressor, loss_history = fit_xgboost(settings, config)
        training_time = time.perf_counter() - start_time
        regressor.save_model(models_directory / f"{file_stem}.ubj")
        train_states = load_split_states(config, "train").reshape(-1, 4)
        compute_derivatives = wrap_xgboost(
            regressor, *compute_scales(train_states, config["physics"])
        )
    else:
        network, loss_history = fit_network(model_name, settings, seed, config)
        training_time = time.perf_counter() - start_time
        save_network(models_directory / f"{file_stem}.pt", network, settings)
        compute_derivatives = wrap_network(network)
    return {
        "model": f"{model_name}_energy" if "lambda_energy" in settings else model_name,
        "seed": seed,
        "file_stem": file_stem,
        "settings": json.dumps(settings),
        "training_time": training_time,
        "loss_history": loss_history,
        **score_on_validation(compute_derivatives, config),
    }


def iterate_grid(grid: dict[str, list]) -> Iterator[dict[str, Any]]:
    """Iterate over every combination of a search grid.

    Args:
        grid: Candidate values of each hyperparameter.

    Yields:
        One value per hyperparameter.
    """
    for values in itertools.product(*grid.values()):
        yield dict(zip(grid, values, strict=True))


def search_and_train(
    model_name: str, config: dict[str, Any], executor: ProcessPoolExecutor
) -> pd.DataFrame:
    """Search the grid of one model and train the best settings with every seed.

    Args:
        model_name: Key of the `ml.search` section of the configuration.
        config: Full project configuration.
        executor: Pool that runs the trainings.

    Returns:
        One row per training, with its scores. `selected` marks the final models, the
        only ones kept on disk.
    """
    first_seed, *other_seeds = config["ml"]["training"]["seeds"]
    fit = partial(fit_model, model_name, config=config)
    grid = list(iterate_grid(config["ml"]["search"][model_name]))
    df_search = pd.DataFrame(executor.map(partial(fit, seed=first_seed), grid))
    df_search = df_search.sort_values(
        ["mean_horizon", "derivative_error"], ascending=[False, True]
    )
    best_settings = json.loads(df_search.iloc[0]["settings"])
    if model_name == "xgboost":
        other_seeds = []
    df_repeats = pd.DataFrame(executor.map(partial(fit, best_settings), other_seeds))
    df_runs = pd.concat([df_search, df_repeats], ignore_index=True)
    return mark_selected(df_runs, json.dumps(best_settings), config)


def mark_selected(
    df_runs: pd.DataFrame, best_settings: str, config: dict[str, Any]
) -> pd.DataFrame:
    """Mark the final models and delete the files of the others.

    Args:
        df_runs: One row per training.
        best_settings: Chosen settings, as written in the `settings` column.
        config: Full project configuration.

    Returns:
        The table with the boolean column `selected`.
    """
    df_runs["selected"] = df_runs["settings"] == best_settings
    models_directory = PROJECT_ROOT / config["ml"]["output_directory"] / "models"
    for file_stem in df_runs.loc[~df_runs["selected"], "file_stem"]:
        for path in models_directory.glob(f"{file_stem}.*"):
            path.unlink()
    return df_runs


def train_energy_variants(
    model_name: str,
    df_base_runs: pd.DataFrame,
    config: dict[str, Any],
    executor: ProcessPoolExecutor,
) -> pd.DataFrame:
    """Train the chosen settings of one model with several energy penalties.

    Args:
        model_name: `xgboost` or a key of `NETWORK_CLASSES`.
        df_base_runs: Output of `search_and_train` for the same model.
        config: Full project configuration.
        executor: Pool that runs the trainings.

    Returns:
        One row per training. `selected` marks every seed of the penalty with the
        largest mean horizon.
    """
    base_settings = json.loads(
        df_base_runs[df_base_runs["selected"]].iloc[0]["settings"]
    )
    seeds = config["ml"]["training"]["seeds"]
    runs = [
        (base_settings | {"lambda_energy": lambda_energy}, seed)
        for lambda_energy in config["ml"]["energy_loss"]["lambda_values"]
        for seed in (seeds[:1] if model_name == "xgboost" else seeds)
    ]
    fit = partial(fit_model, model_name, config=config)
    settings_list, seed_list = zip(*runs, strict=True)
    df_runs = pd.DataFrame(executor.map(fit, settings_list, seed_list))
    best_settings = df_runs.groupby("settings")["mean_horizon"].mean().idxmax()
    return mark_selected(df_runs, best_settings, config)


def main() -> None:
    """Search and train every model, and save and track the validation scores."""
    config = load_config()
    output_directory = PROJECT_ROOT / config["ml"]["output_directory"]
    output_directory.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(config["ml"]["worker_count"]) as executor:
        for model_name in config["ml"]["search"]:
            df_runs = search_and_train(model_name, config, executor)
            df_energy_runs = train_energy_variants(
                model_name, df_runs, config, executor
            )
            for df_table, suffix in ((df_runs, ""), (df_energy_runs, "_energy")):
                df_table.to_parquet(
                    output_directory / f"runs_{model_name}{suffix}.parquet"
                )
                log_training_runs(df_table, config)
                df_printed = df_table.drop(columns=["file_stem", "loss_history"])
                print(df_printed.to_string(), flush=True)


if __name__ == "__main__":
    main()
