"""Equations of motion, canonical momenta and energy of the double pendulum.

Angles are measured from the downward vertical. Every function accepts states of
shape `(4,)` or `(4, n)`, where `n` is a number of samples or trajectories. The
derivation of all the expressions is in `docs/physics.md`.
"""

import numpy as np


def euler_lagrange_derivatives(
    time: float, state: np.ndarray, physics: dict[str, float]
) -> np.ndarray:
    """Compute the time derivative of the Euler-Lagrange state.

    Args:
        time: Time [s]. Unused, the system is autonomous, but `solve_ivp` passes it.
        state: (theta1, theta2, omega1, omega2) in [rad, rad, rad/s, rad/s].
        physics: Parameters g [m/s^2], m1, m2 [kg], l1 and l2 [m].

    Returns:
        (omega1, omega2, alpha1, alpha2) in [rad/s, rad/s, rad/s^2, rad/s^2].
    """
    g, m1, m2 = physics["g"], physics["m1"], physics["m2"]
    l1, l2 = physics["l1"], physics["l2"]
    theta1, theta2, omega1, omega2 = state
    total_mass = m1 + m2
    sin_delta, cos_delta = np.sin(theta1 - theta2), np.cos(theta1 - theta2)
    effective_mass = m1 + m2 * sin_delta**2

    alpha1 = (
        -m2 * sin_delta * (l1 * omega1**2 * cos_delta + l2 * omega2**2)
        - total_mass * g * np.sin(theta1)
        + m2 * g * np.sin(theta2) * cos_delta
    ) / (l1 * effective_mass)
    alpha2 = (
        total_mass * l1 * omega1**2 * sin_delta
        + m2 * l2 * omega2**2 * sin_delta * cos_delta
        + total_mass * g * (np.sin(theta1) * cos_delta - np.sin(theta2))
    ) / (l2 * effective_mass)
    return np.array([omega1, omega2, alpha1, alpha2])


def hamilton_derivatives(
    time: float, state: np.ndarray, physics: dict[str, float]
) -> np.ndarray:
    """Compute the time derivative of the Hamilton state.

    Args:
        time: Time [s]. Unused, the system is autonomous, but `solve_ivp` passes it.
        state: (theta1, theta2, p1, p2) in [rad, rad, kg m^2/s, kg m^2/s].
        physics: Parameters g [m/s^2], m1, m2 [kg], l1 and l2 [m].

    Returns:
        (omega1, omega2, dp1/dt, dp2/dt) in [rad/s, rad/s, kg m^2/s^2, kg m^2/s^2].
    """
    g, m1, m2 = physics["g"], physics["m1"], physics["m2"]
    l1, l2 = physics["l1"], physics["l2"]
    theta1, theta2, omega1, omega2 = momenta_to_velocities(state, physics)
    coupling_torque = m2 * l1 * l2 * omega1 * omega2 * np.sin(theta1 - theta2)

    p1_derivative = -coupling_torque - (m1 + m2) * g * l1 * np.sin(theta1)
    p2_derivative = coupling_torque - m2 * g * l2 * np.sin(theta2)
    return np.array([omega1, omega2, p1_derivative, p2_derivative])


def velocities_to_momenta(state: np.ndarray, physics: dict[str, float]) -> np.ndarray:
    """Convert angular velocities to canonical momenta.

    Args:
        state: (theta1, theta2, omega1, omega2) in [rad, rad, rad/s, rad/s].
        physics: Parameters g [m/s^2], m1, m2 [kg], l1 and l2 [m].

    Returns:
        (theta1, theta2, p1, p2) in [rad, rad, kg m^2/s, kg m^2/s].
    """
    m1, m2, l1, l2 = (physics[name] for name in ("m1", "m2", "l1", "l2"))
    theta1, theta2, omega1, omega2 = state
    coupling = m2 * l1 * l2 * np.cos(theta1 - theta2)

    p1 = (m1 + m2) * l1**2 * omega1 + coupling * omega2
    p2 = m2 * l2**2 * omega2 + coupling * omega1
    return np.array([theta1, theta2, p1, p2])


def momenta_to_velocities(state: np.ndarray, physics: dict[str, float]) -> np.ndarray:
    """Convert canonical momenta to angular velocities.

    Args:
        state: (theta1, theta2, p1, p2) in [rad, rad, kg m^2/s, kg m^2/s].
        physics: Parameters g [m/s^2], m1, m2 [kg], l1 and l2 [m].

    Returns:
        (theta1, theta2, omega1, omega2) in [rad, rad, rad/s, rad/s].
    """
    m1, m2, l1, l2 = (physics[name] for name in ("m1", "m2", "l1", "l2"))
    theta1, theta2, p1, p2 = state
    cos_delta = np.cos(theta1 - theta2)
    effective_mass = m1 + m2 * np.sin(theta1 - theta2) ** 2

    omega1 = (l2 * p1 - l1 * p2 * cos_delta) / (l1**2 * l2 * effective_mass)
    omega2 = ((m1 + m2) * l1 * p2 - m2 * l2 * p1 * cos_delta) / (
        m2 * l1 * l2**2 * effective_mass
    )
    return np.array([theta1, theta2, omega1, omega2])


def compute_kinetic_energy(
    state: np.ndarray, physics: dict[str, float]
) -> np.ndarray | np.float64:
    """Compute the kinetic energy.

    Args:
        state: (theta1, theta2, omega1, omega2) in [rad, rad, rad/s, rad/s].
        physics: Parameters g [m/s^2], m1, m2 [kg], l1 and l2 [m].

    Returns:
        Kinetic energy [J], one value per sample.
    """
    m1, m2, l1, l2 = (physics[name] for name in ("m1", "m2", "l1", "l2"))
    theta1, theta2, omega1, omega2 = state
    return (
        0.5 * (m1 + m2) * l1**2 * omega1**2
        + 0.5 * m2 * l2**2 * omega2**2
        + m2 * l1 * l2 * omega1 * omega2 * np.cos(theta1 - theta2)
    )


def compute_potential_energy(
    state: np.ndarray, physics: dict[str, float]
) -> np.ndarray | np.float64:
    """Compute the potential energy, which is zero at the height of the pivot.

    Args:
        state: (theta1, theta2, omega1, omega2) in [rad, rad, rad/s, rad/s].
        physics: Parameters g [m/s^2], m1, m2 [kg], l1 and l2 [m].

    Returns:
        Potential energy [J], one value per sample.
    """
    g, m1, m2 = physics["g"], physics["m1"], physics["m2"]
    l1, l2 = physics["l1"], physics["l2"]
    theta1, theta2 = state[:2]
    return -(m1 + m2) * g * l1 * np.cos(theta1) - m2 * g * l2 * np.cos(theta2)


def compute_energy(
    state: np.ndarray, physics: dict[str, float]
) -> np.ndarray | np.float64:
    """Compute the total mechanical energy, with zero potential at the pivot.

    Args:
        state: (theta1, theta2, omega1, omega2) in [rad, rad, rad/s, rad/s].
        physics: Parameters g [m/s^2], m1, m2 [kg], l1 and l2 [m].

    Returns:
        Energy [J], one value per sample.
    """
    return compute_kinetic_energy(state, physics) + compute_potential_energy(
        state, physics
    )
