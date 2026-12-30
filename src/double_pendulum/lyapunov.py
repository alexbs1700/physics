"""Largest Lyapunov exponent, Lyapunov time and prediction horizon."""

from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from double_pendulum.config import get_initial_state, load_config
from double_pendulum.physics import euler_lagrange_derivatives


def compute_phase_space_norm(
    displacement: np.ndarray, physics: dict[str, float]
) -> np.ndarray | np.float64:
    """Compute the dimensionless norm used to measure separations.

    Angular velocities are divided by omega_0 = sqrt(g / l1), so that every component
    is dimensionless and of comparable size.

    Args:
        displacement: Difference between two (theta1, theta2, omega1, omega2) states,
            in [rad, rad, rad/s, rad/s], with shape `(4,)` or `(4, ...)`.
        physics: `physics` section of the configuration.

    Returns:
        Euclidean norm of the scaled displacement along the first axis [-].
    """
    omega_0 = np.sqrt(physics["g"] / physics["l1"])
    scaled_displacement = (displacement.T / [1.0, 1.0, omega_0, omega_0]).T
    return np.linalg.norm(scaled_displacement, axis=0)


def pair_derivatives(
    time: float, pair_state: np.ndarray, physics: dict[str, float]
) -> np.ndarray:
    """Compute the time derivative of two trajectories stored in one flat vector.

    Args:
        time: Time [s].
        pair_state: Flattened array of shape `(4, 2)`, one trajectory per column, with
            (theta1, theta2, omega1, omega2) in [rad, rad, rad/s, rad/s].
        physics: `physics` section of the configuration.

    Returns:
        Flattened derivatives, in the units of `pair_state` per second.
    """
    return euler_lagrange_derivatives(time, pair_state.reshape(4, 2), physics).ravel()


def compute_local_exponents(
    initial_state: np.ndarray,
    physics: dict[str, float],
    integration: dict[str, Any],
    lyapunov: dict[str, Any],
) -> np.ndarray:
    """Measure the growth rate of a small separation with Benettin's method.

    Both trajectories are integrated as a single system. They share the time steps, so
    their integration errors nearly cancel in the difference.

    Args:
        initial_state: (theta1, theta2, omega1, omega2) in [rad, rad, rad/s, rad/s].
        physics: `physics` section of the configuration.
        integration: `integration` section of the configuration.
        lyapunov: `lyapunov` section of the configuration.

    Returns:
        Growth rate in each renormalization interval after the transient [1/s].

    Raises:
        RuntimeError: If the integration fails.
    """
    delta_0 = lyapunov["delta_0"]
    interval = lyapunov["renormalization_interval"]
    interval_count = round(lyapunov["total_time"] / interval)
    transient_count = round(lyapunov["transient_time"] / interval)

    reference_state = np.asarray(initial_state, dtype=float)
    # Any direction works: the transient aligns it with the fastest growing one.
    displacement = np.ones(4)
    displacement *= delta_0 / compute_phase_space_norm(displacement, physics)

    local_exponents = np.empty(interval_count)
    for index in range(interval_count):
        pair_state = np.column_stack([reference_state, reference_state + displacement])
        solution = solve_ivp(
            pair_derivatives,
            (0.0, interval),
            pair_state.ravel(),
            method=integration["method"],
            args=(physics,),
            rtol=integration["rtol"],
            atol=integration["atol"],
        )
        if not solution.success:
            raise RuntimeError(f"Integration failed: {solution.message}")
        reference_state, perturbed_state = solution.y[:, -1].reshape(4, 2).T
        displacement = perturbed_state - reference_state
        separation = compute_phase_space_norm(displacement, physics)
        local_exponents[index] = np.log(separation / delta_0) / interval
        displacement *= delta_0 / separation
    return local_exponents[transient_count:]


def compute_block_standard_error(values: np.ndarray, block_count: int) -> float:
    """Estimate the standard error of the mean of correlated values.

    Args:
        values: Time-ordered samples, in any unit.
        block_count: Number of consecutive blocks, assumed long enough to be
            independent of each other [-].

    Returns:
        Standard error of the mean, in the unit of `values`.
    """
    block_means = [block.mean() for block in np.array_split(values, block_count)]
    return float(np.std(block_means, ddof=1) / np.sqrt(block_count))


def compute_lyapunov_time(
    exponent: float, standard_error: float, lyapunov: dict[str, Any]
) -> float | None:
    """Compute the Lyapunov time, only if the exponent is clearly positive.

    Args:
        exponent: Largest Lyapunov exponent [1/s].
        standard_error: Standard error of the exponent [1/s].
        lyapunov: `lyapunov` section of the configuration.

    Returns:
        Lyapunov time [s], or None if the exponent does not exceed both the minimum
        exponent and the minimum number of standard errors.
    """
    threshold = max(
        lyapunov["minimum_exponent"],
        lyapunov["minimum_significance"] * standard_error,
    )
    return 1.0 / exponent if exponent > threshold else None


def compute_prediction_horizon(
    lyapunov_time: float, delta_0: float, delta_max: float
) -> float:
    """Compute how long an initial error stays below the tolerable error.

    Args:
        lyapunov_time: Lyapunov time [s].
        delta_0: Initial error [-].
        delta_max: Tolerable error, in the same norm as `delta_0` [-].

    Returns:
        Prediction horizon [s].
    """
    return float(lyapunov_time * np.log(delta_max / delta_0))


def main() -> None:
    """Estimate and print the Lyapunov results for the configured trajectory."""
    config = load_config()
    lyapunov = config["lyapunov"]
    local_exponents = compute_local_exponents(
        get_initial_state(lyapunov), config["physics"], config["integration"], lyapunov
    )
    exponent = float(local_exponents.mean())
    standard_error = compute_block_standard_error(
        local_exponents, lyapunov["block_count"]
    )
    print(f"Largest Lyapunov exponent: {exponent:.3f} +/- {standard_error:.3f} 1/s")

    lyapunov_time = compute_lyapunov_time(exponent, standard_error, lyapunov)
    if lyapunov_time is None:
        print("The exponent is not clearly positive: no Lyapunov time is reported.")
        return
    horizon = compute_prediction_horizon(
        lyapunov_time, lyapunov["delta_0"], lyapunov["delta_max"]
    )
    print(f"Lyapunov time: {lyapunov_time:.3f} s")
    print(
        f"Prediction horizon: {horizon:.1f} s "
        f"(error from {lyapunov['delta_0']:g} to {lyapunov['delta_max']:g})"
    )
