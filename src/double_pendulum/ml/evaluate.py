"""Rollouts, metrics and comparison of the models with the reference simulation."""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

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
    select_states,
)
from double_pendulum.physics import compute_energy, momenta_to_velocities

DerivativeFunction = Callable[[np.ndarray], np.ndarray]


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


def summarize_metrics(df_metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize the metrics of each model and energy group.

    Args:
        df_metrics: One row per model and trajectory, with the columns `model`,
            `energy_group`, `horizon`, `lyapunov_time`, `energy_drift` and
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
    grouped = df_chaotic.groupby(["energy_group", "model"], sort=False)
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


def main() -> None:
    """Evaluate the reference models on the validation trajectories."""
    config = load_config()
    physics, ml = config["physics"], config["ml"]
    df_trajectories = pd.read_parquet(PROJECT_ROOT / config["dataset"]["output_path"])
    df_splits = assign_splits(df_trajectories, ml)
    print(df_splits.groupby(["energy_group", "split"]).size().unstack(fill_value=0))

    train_states = select_states(
        df_trajectories, df_splits.index[df_splits["split"] == "train"]
    )
    derivative_scales = compute_exact_derivatives(
        train_states.reshape(-1, 4), physics
    ).std(axis=0)

    df_evaluated = df_splits[df_splits["split"] == "validation"].reset_index()
    reference_states = select_states(df_trajectories, df_evaluated["trajectory_id"])
    with ProcessPoolExecutor(ml["worker_count"]) as executor:
        df_evaluated["lyapunov_time"] = list(
            executor.map(
                partial(estimate_lyapunov_time, config=config), reference_states[:, 0]
            )
        )
    model_tables = []
    for name, compute_derivatives in get_reference_models(physics).items():
        df_model, _ = evaluate_model(
            compute_derivatives, reference_states, derivative_scales, config
        )
        model_tables.append(
            pd.concat([df_evaluated, df_model], axis=1).assign(model=name)
        )
    df_metrics = pd.concat(model_tables, ignore_index=True)

    output_directory = PROJECT_ROOT / ml["output_directory"]
    output_directory.mkdir(parents=True, exist_ok=True)
    df_metrics.to_parquet(output_directory / "validation_metrics.parquet", index=False)
    print(summarize_metrics(df_metrics).T.to_string(float_format="{:.3g}".format))


if __name__ == "__main__":
    main()
