"""Numerical integration of the double pendulum."""

from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from double_pendulum.physics import (
    euler_lagrange_derivatives,
    hamilton_derivatives,
    momenta_to_velocities,
    velocities_to_momenta,
)


def build_sample_times(duration: float, sampling_interval: float) -> np.ndarray:
    """Build equally spaced sample times that start at zero.

    Args:
        duration: Total time [s].
        sampling_interval: Time between samples [s].

    Returns:
        Sample times [s]. The last one is the multiple of `sampling_interval`
        closest to `duration`.
    """
    return np.arange(round(duration / sampling_interval) + 1) * sampling_interval


def simulate(
    initial_state: np.ndarray,
    sample_times: np.ndarray,
    physics: dict[str, float],
    integration: dict[str, Any],
) -> np.ndarray:
    """Integrate one trajectory with the configured formulation.

    Args:
        initial_state: (theta1, theta2, omega1, omega2) in [rad, rad, rad/s, rad/s].
        sample_times: Increasing times at which the state is returned [s].
        physics: `physics` section of the configuration.
        integration: `integration` section of the configuration.

    Returns:
        (theta1, theta2, omega1, omega2) at each sample time, with shape `(4, n)`,
        whichever formulation is used. Angles are not wrapped.

    Raises:
        ValueError: If the formulation is unknown.
        RuntimeError: If the integration fails.
    """
    formulation = integration["formulation"]
    if formulation not in ("euler_lagrange", "hamilton"):
        raise ValueError(f"Unknown formulation: {formulation!r}")
    use_hamilton = formulation == "hamilton"

    solution = solve_ivp(
        hamilton_derivatives if use_hamilton else euler_lagrange_derivatives,
        (sample_times[0], sample_times[-1]),
        velocities_to_momenta(initial_state, physics)
        if use_hamilton
        else initial_state,
        method=integration["method"],
        t_eval=sample_times,
        args=(physics,),
        rtol=integration["rtol"],
        atol=integration["atol"],
    )
    if not solution.success:
        raise RuntimeError(f"Integration failed: {solution.message}")
    return momenta_to_velocities(solution.y, physics) if use_hamilton else solution.y
