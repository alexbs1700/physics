"""Rollouts, metrics and comparison of the models with the reference simulation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from double_pendulum.config import PROJECT_ROOT, load_config
from double_pendulum.lyapunov import (
    compute_block_standard_error,
    compute_local_exponents,
    compute_lyapunov_time,
    compute_phase_space_norm,
)
from double_pendulum.ml.features import (
    assign_splits,
    compute_exact_derivatives,
    compute_scales,
    load_split_states,
)
from double_pendulum.ml.models import (
    NETWORK_CLASSES,
    DerivativeFunction,
    load_network,
    wrap_network,
    wrap_xgboost,
)
from double_pendulum.ml.tracking import log_evaluation
from double_pendulum.physics import compute_energy, momenta_to_velocities


def rollout(
    compute_derivatives: DerivativeFunction,
    initial_states: np.ndarray,
    step: float,
    steps_per_sample: int,
    sample_count: int,
) -> np.ndarray:
    """Integrate a batch of trajectories with fixed-step RK4.

    Args:
        compute_derivatives: Function that maps states `(n, 4)` to dz/dt `(n, 4)`.
        initial_states: Canonical states with shape `(n, 4)`.
        step: Integration step [s].
        steps_per_sample: Integration steps between stored samples.
        sample_count: Number of stored samples, including the initial state.

    Returns:
        Canonical states with shape `(n, sample_count, 4)`. A rollout that diverges
        contains non-finite values.
    """
    state = initial_states
    samples = [state]
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(sample_count - 1):
            for _ in range(steps_per_sample):
                slope1 = compute_derivatives(state)
                slope2 = compute_derivatives(state + step / 2 * slope1)
                slope3 = compute_derivatives(state + step / 2 * slope2)
                slope4 = compute_derivatives(state + step * slope3)
                state = state + step / 6 * (slope1 + 2 * slope2 + 2 * slope3 + slope4)
            samples.append(state)
    return np.stack(samples, axis=1)


def compute_separation(
    predicted_states: np.ndarray,
    reference_states: np.ndarray,
    physics: dict[str, float],
) -> np.ndarray:
    """Measure the prediction error with the norm of the Lyapunov analysis.

    Momenta are converted to angular velocities, and angle differences are wrapped to
    [-pi, pi), so that full turns do not count as errors.

    Args:
        predicted_states: Canonical states with shape `(..., 4)`.
        reference_states: Canonical states with the same shape.
        physics: `physics` section of the configuration.

    Returns:
        Dimensionless separations with shape `(...)`. Diverged predictions give inf.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        displacement = momenta_to_velocities(
            np.moveaxis(predicted_states, -1, 0), physics
        ) - momenta_to_velocities(np.moveaxis(reference_states, -1, 0), physics)
        displacement[:2] = (displacement[:2] + np.pi) % (2 * np.pi) - np.pi
        separation = compute_phase_space_norm(displacement, physics)
    return np.where(np.isfinite(separation), separation, np.inf)


def find_prediction_horizon(
    separations: np.ndarray, sample_times: np.ndarray, delta_max: float
) -> np.ndarray:
    """Find the first time at which each separation exceeds the tolerable error.

    Args:
        separations: Dimensionless errors with shape `(n, time)`.
        sample_times: Sample times [s].
        delta_max: Tolerable error [-].

    Returns:
        Horizons [s] with shape `(n,)`, or inf where the error never exceeds
        `delta_max` during the simulation.
    """
    exceeds = separations > delta_max
    first_times = sample_times[np.argmax(exceeds, axis=1)]
    return np.where(exceeds.any(axis=1), first_times, np.inf)


def compute_relative_energy_drift(
    predicted_states: np.ndarray, physics: dict[str, float]
) -> np.ndarray:
    """Compute the drift of the true energy along each rollout.

    The drift is divided by the largest possible difference of potential energy, from
    both rods down to both rods up. Unlike the initial energy, it is never zero.

    Args:
        predicted_states: Canonical states with shape `(n, time, 4)`.
        physics: `physics` section of the configuration.

    Returns:
        |E(t) - E(0)| / energy scale [-], with shape `(n, time)`.
    """
    g, m1, m2 = physics["g"], physics["m1"], physics["m2"]
    energy_scale = 2 * g * ((m1 + m2) * physics["l1"] + m2 * physics["l2"])
    with np.errstate(over="ignore", invalid="ignore"):
        velocity_states = momenta_to_velocities(
            np.moveaxis(predicted_states, -1, 0), physics
        )
        energies = compute_energy(velocity_states, physics)
        drift = np.abs(energies - energies[:, :1]) / energy_scale
    return np.where(np.isfinite(drift), drift, np.inf)


def compute_derivative_error(
    compute_derivatives: DerivativeFunction,
    states: np.ndarray,
    derivative_scales: np.ndarray,
    physics: dict[str, float],
) -> np.ndarray:
    """Compute the error of dz/dt along the reference trajectories.

    Args:
        compute_derivatives: Function that maps states `(n, 4)` to dz/dt `(n, 4)`.
        states: Reference canonical states with shape `(n, time, 4)`.
        derivative_scales: Standard deviation of each derivative in the training data,
            in the units of dz/dt.
        physics: `physics` section of the configuration.

    Returns:
        Root mean square of the scaled error of each trajectory [-].
    """
    flat_states = states.reshape(-1, 4)
    errors = compute_derivatives(flat_states) - compute_exact_derivatives(
        flat_states, physics
    )
    squared_errors = ((errors / derivative_scales) ** 2).reshape(states.shape)
    return np.sqrt(squared_errors.mean(axis=(1, 2)))


def estimate_lyapunov_time(initial_state: np.ndarray, config: dict[str, Any]) -> float:
    """Estimate the Lyapunov time of one trajectory.

    Args:
        initial_state: Canonical state with shape `(4,)`.
        config: Full project configuration.

    Returns:
        Lyapunov time [s], or NaN if the trajectory is not clearly chaotic.
    """
    lyapunov = config["lyapunov"] | {"total_time": config["ml"]["lyapunov_total_time"]}
    local_exponents = compute_local_exponents(
        momenta_to_velocities(initial_state, config["physics"]),
        config["physics"],
        config["integration"],
        lyapunov,
    )
    standard_error = compute_block_standard_error(
        local_exponents, lyapunov["block_count"]
    )
    lyapunov_time = compute_lyapunov_time(
        float(local_exponents.mean()), standard_error, lyapunov
    )
    return np.nan if lyapunov_time is None else lyapunov_time


def evaluate_model(
    compute_derivatives: DerivativeFunction,
    reference_states: np.ndarray,
    derivative_scales: np.ndarray,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute the metrics of one model on some reference trajectories.

    Args:
        compute_derivatives: Function that maps states `(n, 4)` to dz/dt `(n, 4)`.
        reference_states: Reference canonical states with shape `(n, time, 4)`.
        derivative_scales: Standard deviation of each derivative in the training data.
        config: Full project configuration.

    Returns:
        A table with one row per trajectory (`horizon` [s], largest `energy_drift` [-]
        and `derivative_error` [-]), and the predicted states.
    """
    physics = config["physics"]
    sampling_interval = config["integration"]["sampling_interval"]
    step = config["ml"]["rollout_step"]
    sample_count = reference_states.shape[1]
    predicted_states = rollout(
        compute_derivatives,
        reference_states[:, 0],
        step,
        round(sampling_interval / step),
        sample_count,
    )
    df_metrics = pd.DataFrame(
        {
            "horizon": find_prediction_horizon(
                compute_separation(predicted_states, reference_states, physics),
                np.arange(sample_count) * sampling_interval,
                config["lyapunov"]["delta_max"],
            ),
            "energy_drift": compute_relative_energy_drift(
                predicted_states, physics
            ).max(axis=1),
            "derivative_error": compute_derivative_error(
                compute_derivatives, reference_states, derivative_scales, physics
            ),
        }
    )
    return df_metrics, predicted_states


def compute_median_curves(
    predicted_states: np.ndarray,
    reference_states: np.ndarray,
    energy_groups: pd.Series,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Compute the median error and energy drift of each group at each time.

    Args:
        predicted_states: Canonical states with shape `(n, time, 4)`.
        reference_states: Canonical states with the same shape.
        energy_groups: Energy group of each trajectory.
        config: Full project configuration.

    Returns:
        One row per group and time [s], with the dimensionless `separation` and
        `energy_drift`.
    """
    physics = config["physics"]
    separations = compute_separation(predicted_states, reference_states, physics)
    drifts = compute_relative_energy_drift(predicted_states, physics)
    sampling_interval = config["integration"]["sampling_interval"]
    group_tables = []
    for energy_group in energy_groups.unique():
        in_group = (energy_groups == energy_group).to_numpy()
        df_group = pd.DataFrame(
            {
                "energy_group": energy_group,
                "time": np.arange(separations.shape[1]) * sampling_interval,
                "separation": np.median(separations[in_group], axis=0),
                "energy_drift": np.median(drifts[in_group], axis=0),
            }
        )
        group_tables.append(df_group)
    return pd.concat(group_tables, ignore_index=True)


def summarize_metrics(df_metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize the metrics of each model, seed and energy group.

    Args:
        df_metrics: One row per model, seed and trajectory, with the columns `model`,
            `seed`, `energy_group`, `horizon`, `lyapunov_time`, `energy_drift` and
            `derivative_error`.

    Returns:
        Quartiles (q1, median, q3) of each metric, number of trajectories, how many
        never reach the tolerable error and how many are chaotic. Horizons in Lyapunov
        times only use chaotic trajectories. Quartiles are observed values, because
        interpolating is not possible with infinite horizons.
    """
    df_chaotic = df_metrics.assign(
        horizon_lyapunov=df_metrics["horizon"] / df_metrics["lyapunov_time"]
    )
    grouped = df_chaotic.groupby(["energy_group", "model", "seed"], sort=False)
    df_summary = grouped.agg(
        trajectories=("horizon", "size"),
        unreached=("horizon", lambda horizon: int(np.isinf(horizon).sum())),
        chaotic=("lyapunov_time", "count"),
    )
    for metric in ("horizon", "horizon_lyapunov", "energy_drift", "derivative_error"):
        for name, quantile in (("q1", 0.25), ("median", 0.5), ("q3", 0.75)):
            df_summary[f"{metric}_{name}"] = grouped[metric].agg(
                partial(compute_observed_quantile, quantile=quantile)
            )
    return df_summary


def compute_observed_quantile(values: pd.Series, quantile: float) -> float:
    """Compute a quantile that is always one of the observed values.

    Args:
        values: Observed values, possibly infinite. NaN values are ignored.
        quantile: Quantile between 0 and 1.

    Returns:
        Observed quantile, or NaN if there are no values.
    """
    valid_values = values.dropna()
    if valid_values.empty:
        return np.nan
    return float(np.quantile(valid_values, quantile, method="inverted_cdf"))


def get_reference_models(physics: dict[str, float]) -> dict[str, DerivativeFunction]:
    """Build the two reference models, which need no training.

    Args:
        physics: `physics` section of the configuration.

    Returns:
        Persistence, where the state never changes, and the exact equations, which show
        the limit set by the fixed-step integrator.
    """
    return {
        "Persistence": np.zeros_like,
        "Exact equations": partial(compute_exact_derivatives, physics=physics),
    }


def load_selected_models(
    config: dict[str, Any],
) -> list[tuple[str, int, DerivativeFunction]]:
    """Load every trained model chosen by the hyperparameter search.

    Args:
        config: Full project configuration.

    Returns:
        Name, seed and derivative function of each model.
    """
    output_directory = PROJECT_ROOT / config["ml"]["output_directory"]
    train_states = load_split_states(config, "train").reshape(-1, 4)
    scales = compute_scales(train_states, config["physics"])
    models = []
    for runs_path in sorted(output_directory.glob("runs_*.parquet")):
        df_runs = pd.read_parquet(runs_path)
        for run in df_runs[df_runs["selected"]].itertuples():
            model_path = output_directory / "models" / run.file_stem
            base_name = run.model.removesuffix("_energy")
            if base_name == "xgboost":
                regressor = XGBRegressor()
                regressor.load_model(f"{model_path}.ubj")
                compute_derivatives = wrap_xgboost(regressor, *scales)
            else:
                network_class = NETWORK_CLASSES[base_name]
                compute_derivatives = wrap_network(
                    load_network(f"{model_path}.pt", network_class)
                )
            models.append((run.model, run.seed, compute_derivatives))
    return models


def load_evaluated_trajectories(config: dict[str, Any], split: str) -> pd.DataFrame:
    """Load the energy group and Lyapunov time of the trajectories of one split.

    The Lyapunov times are slow to compute, so they are cached for each dataset.

    Args:
        config: Full project configuration.
        split: validation or test.

    Returns:
        One row per trajectory, ordered by `trajectory_id`.
    """
    ml = config["ml"]
    df_trajectories = pd.read_parquet(PROJECT_ROOT / config["dataset"]["output_path"])
    df_splits = assign_splits(df_trajectories, ml)
    df_evaluated = df_splits[df_splits["split"] == split].reset_index()

    cache_path = PROJECT_ROOT / ml["output_directory"] / f"lyapunov_{split}.parquet"
    if cache_path.exists():
        df_cached = pd.read_parquet(cache_path)
        if df_cached.drop(columns="lyapunov_time").equals(df_evaluated):
            return df_cached
    initial_states = load_split_states(config, split)[:, 0]
    with ProcessPoolExecutor(ml["worker_count"]) as executor:
        estimate = partial(estimate_lyapunov_time, config=config)
        df_evaluated["lyapunov_time"] = list(executor.map(estimate, initial_states))
    df_evaluated.to_parquet(cache_path, index=False)
    return df_evaluated


def summarize_seeds(df_summary: pd.DataFrame) -> pd.DataFrame:
    """Average the medians of the seeds of each model.

    Args:
        df_summary: Output of `summarize_metrics`.

    Returns:
        Mean and standard deviation over the seeds of the median of each metric and of
        the number of unreached horizons.
    """
    median_columns = [name for name in df_summary if name.endswith("_median")]
    grouped = df_summary.groupby(["energy_group", "model"], sort=False)
    return grouped[["unreached", *median_columns]].agg(["mean", "std"])


def main() -> None:
    """Evaluate the reference and trained models on one split."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    split = parser.parse_args().split
    config = load_config()
    physics = config["physics"]

    df_evaluated = load_evaluated_trajectories(config, split)
    reference_states = load_split_states(config, split)
    train_states = load_split_states(config, "train").reshape(-1, 4)
    derivative_scales = compute_scales(train_states, physics)[1]
    models = [
        (name, 0, compute_derivatives)
        for name, compute_derivatives in get_reference_models(physics).items()
    ] + load_selected_models(config)

    model_tables, curve_tables = [], []
    for name, seed, compute_derivatives in models:
        df_model, predicted_states = evaluate_model(
            compute_derivatives, reference_states, derivative_scales, config
        )
        df_model = pd.concat([df_evaluated, df_model], axis=1)
        model_tables.append(df_model.assign(model=name, seed=seed))
        df_curves = compute_median_curves(
            predicted_states, reference_states, df_evaluated["energy_group"], config
        )
        curve_tables.append(df_curves.assign(model=name, seed=seed))
    df_metrics = pd.concat(model_tables, ignore_index=True)

    output_directory = PROJECT_ROOT / config["ml"]["output_directory"]
    df_metrics.to_parquet(output_directory / f"{split}_metrics.parquet", index=False)
    pd.concat(curve_tables, ignore_index=True).to_parquet(
        output_directory / f"{split}_curves.parquet", index=False
    )
    df_summary = summarize_metrics(df_metrics)
    log_evaluation(df_summary, split, config)
    print(summarize_seeds(df_summary).T.to_string(float_format="{:.3g}".format))


if __name__ == "__main__":
    main()
