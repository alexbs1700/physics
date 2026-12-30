"""Training and hyperparameter search of the models."""

import itertools
import json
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
from double_pendulum.ml.losses import compute_data_loss
from double_pendulum.ml.models import (
    NETWORK_CLASSES,
    DerivativeFunction,
    save_network,
    wrap_network,
    wrap_xgboost,
)


def train_network(
    network: nn.Module,
    states: np.ndarray,
    physics: dict[str, float],
    learning_rate: float,
    training: dict[str, Any],
) -> None:
    """Train a network in place on random batches of states.

    Args:
        network: Network that maps states `(n, 4)` to dz/dt `(n, 4)`.
        states: Training states with shape `(n, 4)`.
        physics: `physics` section of the configuration.
        learning_rate: Initial learning rate.
        training: `ml.training` section of the configuration.
    """
    state_tensor = torch.from_numpy(states).float()
    target_tensor = torch.from_numpy(compute_exact_derivatives(states, physics)).float()
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, training["step_count"]
    )
    for _ in range(training["step_count"]):
        batch = torch.randint(len(state_tensor), (training["batch_size"],))
        loss = compute_data_loss(
            network(state_tensor[batch]),
            target_tensor[batch],
            network.derivative_scales,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()


def fit_network(
    model_name: str, settings: dict[str, Any], seed: int, config: dict[str, Any]
) -> nn.Module:
    """Create and train one network.

    Args:
        model_name: Key of `NETWORK_CLASSES`.
        settings: Hyperparameters `width`, `depth` and `learning_rate`.
        seed: Seed of the initial weights and the batches.
        config: Full project configuration.

    Returns:
        Trained network.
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
    train_network(
        network,
        states,
        config["physics"],
        settings["learning_rate"],
        config["ml"]["training"],
    )
    return network


def fit_xgboost(settings: dict[str, Any], config: dict[str, Any]) -> XGBRegressor:
    """Fit XGBoost to the scaled derivatives.

    The number of trees is chosen with early stopping on the validation derivatives.

    Args:
        settings: Hyperparameters of `XGBRegressor`.
        config: Full project configuration.

    Returns:
        Fitted model.
    """
    physics, xgboost = config["physics"], config["ml"]["xgboost"]
    train_states = load_split_states(config, "train").reshape(-1, 4)
    validation_states = load_split_states(config, "validation").reshape(-1, 4)
    momentum_scales, derivative_scales = compute_scales(train_states, physics)
    regressor = XGBRegressor(
        n_estimators=xgboost["tree_count"],
        early_stopping_rounds=xgboost["early_stopping_rounds"],
        n_jobs=1,
        **settings,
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
    return regressor


def score_on_validation(
    compute_derivatives: DerivativeFunction, config: dict[str, Any]
) -> dict[str, float]:
    """Compute the validation scores used to choose hyperparameters.

    Args:
        compute_derivatives: Function that maps states `(n, 4)` to dz/dt `(n, 4)`.
        config: Full project configuration.

    Returns:
        `mean_horizon` [s], where unreached horizons count as the simulated time, and
        `derivative_error` [-], the mean over the trajectories.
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
    }


def fit_model(
    model_name: str, settings: dict[str, Any], seed: int, config: dict[str, Any]
) -> dict[str, Any]:
    """Train one model, save it and score it on the validation trajectories.

    Args:
        model_name: `xgboost` or a key of `NETWORK_CLASSES`.
        settings: Hyperparameters of the model.
        seed: Seed of the networks. XGBoost is deterministic here and ignores it.
        config: Full project configuration.

    Returns:
        Settings and validation scores.
    """
    models_directory = PROJECT_ROOT / config["ml"]["output_directory"] / "models"
    models_directory.mkdir(parents=True, exist_ok=True)
    settings_label = "_".join(f"{name}={value}" for name, value in settings.items())
    file_stem = f"{model_name}_{settings_label}_seed={seed}"
    if model_name == "xgboost":
        regressor = fit_xgboost(settings, config)
        regressor.save_model(models_directory / f"{file_stem}.ubj")
        train_states = load_split_states(config, "train").reshape(-1, 4)
        compute_derivatives = wrap_xgboost(
            regressor, *compute_scales(train_states, config["physics"])
        )
    else:
        network = fit_network(model_name, settings, seed, config)
        save_network(models_directory / f"{file_stem}.pt", network, settings)
        compute_derivatives = wrap_network(network)
    return {
        "model": model_name,
        "seed": seed,
        "file_stem": file_stem,
        "settings": json.dumps(settings),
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
    df_runs["selected"] = df_runs["settings"] == json.dumps(best_settings)
    models_directory = PROJECT_ROOT / config["ml"]["output_directory"] / "models"
    for file_stem in df_runs.loc[~df_runs["selected"], "file_stem"]:
        for path in models_directory.glob(f"{file_stem}.*"):
            path.unlink()
    return df_runs


def main() -> None:
    """Search and train every model, and save the validation scores."""
    config = load_config()
    output_directory = PROJECT_ROOT / config["ml"]["output_directory"]
    with ProcessPoolExecutor(config["ml"]["worker_count"]) as executor:
        for model_name in config["ml"]["search"]:
            df_runs = search_and_train(model_name, config, executor)
            df_runs.to_parquet(output_directory / f"runs_{model_name}.parquet")
            print(df_runs.drop(columns=["model", "file_stem"]).to_string())


if __name__ == "__main__":
    main()
