"""Figures of the physics documentation."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Arc

from double_pendulum.config import PROJECT_ROOT, get_initial_state, load_config
from double_pendulum.lyapunov import (
    compute_local_exponents,
    compute_phase_space_norm,
    compute_prediction_horizon,
)
from double_pendulum.physics import (
    compute_energy,
    compute_kinetic_energy,
    compute_potential_energy,
)
from double_pendulum.simulation import build_sample_times, simulate

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# Light to dark: from the loosest to the strictest tolerance.
BLUE_SHADES = ("#84b9f3", "#257de0", "#0e3d7e")
INK, SECONDARY_INK, GRID = "#191919", "#666666", "#e4e4e4"
STYLE = {
    "axes.edgecolor": GRID,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.labelcolor": SECONDARY_INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": "medium",
    "grid.color": GRID,
    "legend.frameon": False,
    "lines.linewidth": 1.5,
    "text.color": INK,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
}


def draw_pendulum(axes: Axes, theta1: float, theta2: float) -> np.ndarray:
    """Draw a double pendulum with unit rods and hide the axes.

    Args:
        axes: Axes to draw on.
        theta1: Angle of the upper rod [rad].
        theta2: Angle of the lower rod [rad].

    Returns:
        Positions of the pivot and both bobs, with shape `(3, 2)`, in rod lengths.
    """
    rods = np.array(
        [[0, 0], [np.sin(theta1), -np.cos(theta1)], [np.sin(theta2), -np.cos(theta2)]]
    )
    joints = np.cumsum(rods, axis=0)
    axes.plot(*joints.T, color=INK, linewidth=2, zorder=2)
    axes.plot(0, 0, "s", color=INK, markersize=7, zorder=3)
    axes.plot(*joints[1], "o", color=BLUE, markersize=17, zorder=3)
    axes.plot(*joints[2], "o", color=ORANGE, markersize=17, zorder=3)
    axes.set_aspect("equal")
    axes.axis("off")
    return joints


def draw_angle(axes: Axes, vertex: np.ndarray, theta: float, label: str) -> None:
    """Mark an angle measured from the downward vertical.

    Args:
        axes: Axes to draw on.
        vertex: Position of the vertex, in rod lengths.
        theta: Angle, positive [rad].
        label: Text placed next to the arc.
    """
    x, y = vertex
    axes.plot([x, x], [y, y - 0.75], "--", color=SECONDARY_INK, linewidth=1, zorder=1)
    # Matplotlib measures arcs from the horizontal axis, in degrees.
    axes.add_patch(
        Arc(vertex, 0.8, 0.8, theta1=270, theta2=270 + np.degrees(theta), color=INK)
    )
    axes.text(
        x + 0.53 * np.sin(theta / 2),
        y - 0.53 * np.cos(theta / 2),
        label,
        ha="center",
        va="center",
        fontsize="x-large",
    )


def create_coordinates_figure(config: dict[str, Any]) -> Figure:
    """Draw the coordinates, masses, lengths and angles.

    Args:
        config: Full project configuration.

    Returns:
        Schematic figure, not to scale with the configured lengths.
    """
    theta1 = config["figures"]["schematic_theta1"]
    theta2 = config["figures"]["schematic_theta2"]
    figure, axes = plt.subplots(figsize=(5.6, 4.6), layout="constrained")
    joints = draw_pendulum(axes, theta1, theta2)
    draw_angle(axes, joints[0], theta1, r"$\theta_1$")
    draw_angle(axes, joints[1], theta2, r"$\theta_2$")

    arrow_style = {"arrowstyle": "->", "color": SECONDARY_INK, "linewidth": 1.3}
    for tip, label in (((0.6, 0), "$x$"), ((0, 0.45), "$y$")):
        axes.annotate("", xy=tip, xytext=(0, 0), arrowprops=arrow_style)
        axes.text(tip[0] + 0.07, tip[1], label, va="center", fontsize="large")
    axes.annotate("", xy=(1.75, -0.45), xytext=(1.75, 0), arrowprops=arrow_style)
    axes.text(1.82, -0.22, r"$\vec{g}$", va="center", fontsize="x-large")
    axes.text(-0.09, 0.05, "pivot (0, 0)", ha="right", va="center")

    for index, theta in ((1, theta1), (2, theta2)):
        middle = (joints[index - 1] + joints[index]) / 2
        offset = 0.12 * np.array([np.cos(theta), np.sin(theta)])
        axes.text(*(middle + offset), f"$l_{index}$", ha="center", fontsize="x-large")
        axes.text(
            joints[index, 0] + 0.13,
            joints[index, 1] + 0.02,
            f"$m_{index}$  $(x_{index}, y_{index})$",
            va="center",
            fontsize="large",
        )
    axes.set(xlim=(-0.7, 2.05), ylim=(-1.75, 0.55))
    return figure


def create_normal_modes_figure() -> Figure:
    """Draw both normal modes for equal masses and equal lengths.

    Returns:
        Figure with one panel per mode, with exaggerated amplitudes.
    """
    figure, axes_by_mode = plt.subplots(1, 2, figsize=(6.4, 3.6), layout="constrained")
    amplitude = 0.3
    modes = (
        ("Slow mode: in phase", np.sqrt(2), r"2 - \sqrt{2}"),
        ("Fast mode: in antiphase", -np.sqrt(2), r"2 + \sqrt{2}"),
    )
    for axes, (title, ratio, factor) in zip(axes_by_mode, modes, strict=True):
        joints = draw_pendulum(axes, amplitude, amplitude * ratio)
        axes.plot(*(joints * [-1, 1]).T, "o-", color=SECONDARY_INK, alpha=0.3)
        axes.axvline(0, color=GRID, linewidth=1, zorder=0)
        axes.set(xlim=(-1, 1), ylim=(-2.25, 0.15))
        axes.set_title(f"{title}\n" + rf"$\Omega^2 = ({factor})\, g / l$")
    return figure


def create_energy_exchange_figure(config: dict[str, Any]) -> Figure:
    """Plot kinetic, potential and total energy of the chaotic trajectory.

    Args:
        config: Full project configuration.

    Returns:
        Figure with energies in J against time in s.
    """
    physics, integration = config["physics"], config["integration"]
    sample_times = build_sample_times(
        config["figures"]["energy_duration"], integration["sampling_interval"]
    )
    initial_state = get_initial_state(config["lyapunov"])
    states = simulate(initial_state, sample_times, physics, integration)

    figure, axes = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for compute, label, color in (
        (compute_kinetic_energy, "Kinetic $T$", BLUE),
        (compute_potential_energy, "Potential $V$", ORANGE),
        (compute_energy, "Total $T + V$", INK),
    ):
        axes.plot(sample_times, compute(states, physics), label=label, color=color)
    axes.set(xlabel="Time [s]", ylabel="Energy [J]", xlim=(0, sample_times[-1]))
    figure.legend(loc="outside upper center", ncols=3)
    return figure


def plot_state_space(axes: Axes, angle: np.ndarray, velocity: np.ndarray) -> None:
    """Plot one angle against its velocity, wrapping the angle to [-pi, pi).

    Args:
        axes: Axes to draw on.
        angle: Unwrapped angle [rad].
        velocity: Angular velocity [rad/s].
    """
    wrapped_angle = (angle + np.pi) % (2 * np.pi) - np.pi
    # A gap avoids a false horizontal line when the angle jumps from pi to -pi.
    wrapped_angle[1:][np.abs(np.diff(wrapped_angle)) > np.pi] = np.nan
    axes.plot(wrapped_angle, velocity, color=BLUE, linewidth=0.8)
    axes.plot(angle[0], velocity[0], "o", color=ORANGE, markersize=8, label="Start")


def create_state_space_figure(config: dict[str, Any]) -> Figure:
    """Compare a regular and a chaotic trajectory in state space.

    Args:
        config: Full project configuration.

    Returns:
        Figure with one row per trajectory and one column per pendulum.
    """
    figures, integration = config["figures"], config["integration"]
    sample_times = build_sample_times(
        figures["state_space_duration"], integration["sampling_interval"]
    )
    regular_state = np.array(
        [figures["regular_theta1"], figures["regular_theta2"], 0.0, 0.0]
    )
    chaotic_state = get_initial_state(config["lyapunov"])

    figure, axes_grid = plt.subplots(2, 2, figsize=(7.4, 6.4), layout="constrained")
    for row, (name, initial_state) in enumerate(
        (("Regular", regular_state), ("Chaotic", chaotic_state))
    ):
        states = simulate(initial_state, sample_times, config["physics"], integration)
        for column, pendulum in enumerate(("upper", "lower")):
            axes = axes_grid[row, column]
            plot_state_space(axes, states[column], states[column + 2])
            axes.set(
                title=f"{name}: {pendulum} pendulum",
                xlabel=rf"$\theta_{column + 1}$ [rad]",
                ylabel=rf"$\omega_{column + 1}$ [rad/s]",
            )
    for axes in axes_grid[1]:
        axes.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
    handles, labels = axes_grid[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper right")
    return figure


def create_energy_drift_figure(config: dict[str, Any]) -> Figure:
    """Plot the numerical energy drift of the chaotic trajectory.

    Args:
        config: Full project configuration.

    Returns:
        Figure with the drift of each formulation, and the largest drift so far for
        several tolerances, in J against time in s.
    """
    physics, integration = config["physics"], config["integration"]
    initial_state = get_initial_state(config["lyapunov"])
    sample_times = build_sample_times(
        config["figures"]["drift_duration"], integration["sampling_interval"]
    )

    def compute_drift(**overrides: Any) -> np.ndarray:
        states = simulate(initial_state, sample_times, physics, integration | overrides)
        energies = compute_energy(states, physics)
        return energies - energies[0]

    figure, (formulation_axes, tolerance_axes) = plt.subplots(
        1, 2, figsize=(9, 3.6), layout="constrained"
    )
    for formulation, label, color in (
        ("euler_lagrange", "Euler-Lagrange", BLUE),
        ("hamilton", "Hamilton", ORANGE),
    ):
        drift = compute_drift(formulation=formulation)
        formulation_axes.plot(sample_times, drift, label=label, color=color)
    formulation_axes.set(
        title=f"Both formulations, tolerance {integration['rtol']:g}",
        ylabel="$E(t) - E(0)$ [J]",
    )
    formulation_axes.legend()
    for tolerance, color in zip(
        config["figures"]["drift_tolerances"], BLUE_SHADES, strict=True
    ):
        largest_drift = np.maximum.accumulate(
            np.abs(compute_drift(rtol=tolerance, atol=tolerance))
        )
        # The drift starts at zero, which a logarithmic axis cannot show.
        tolerance_axes.semilogy(
            sample_times[1:], largest_drift[1:], label=f"{tolerance:g}", color=color
        )
    tolerance_axes.set(
        title="Effect of the tolerance",
        ylabel="Largest $|E(t) - E(0)|$ so far [J]",
    )
    tolerance_axes.legend(title="rtol = atol")
    for axes in (formulation_axes, tolerance_axes):
        axes.set(xlabel="Time [s]", xlim=(0, sample_times[-1]))
    return figure


def create_separation_figure(config: dict[str, Any]) -> Figure:
    """Plot how a small separation grows until it saturates.

    Args:
        config: Full project configuration.

    Returns:
        Figure with the dimensionless separation against time in s.
    """
    physics, integration = config["physics"], config["integration"]
    lyapunov = config["lyapunov"]
    delta_0, delta_max = lyapunov["delta_0"], lyapunov["delta_max"]
    initial_state = get_initial_state(lyapunov)
    exponent = compute_local_exponents(
        initial_state, physics, integration, lyapunov
    ).mean()
    horizon = compute_prediction_horizon(1 / exponent, delta_0, delta_max)

    sample_times = build_sample_times(
        config["figures"]["separation_duration"], integration["sampling_interval"]
    )
    displacement = np.ones(4)
    displacement *= delta_0 / compute_phase_space_norm(displacement, physics)
    reference_states, perturbed_states = (
        simulate(state, sample_times, physics, integration)
        for state in (initial_state, initial_state + displacement)
    )
    separations = [
        compute_phase_space_norm(difference, physics)
        for difference in (perturbed_states - reference_states).T
    ]

    figure, axes = plt.subplots(figsize=(7, 3.8), layout="constrained")
    axes.semilogy(sample_times, separations, color=BLUE, label=r"Simulated $\delta(t)$")
    axes.semilogy(
        sample_times,
        delta_0 * np.exp(exponent * sample_times),
        color=ORANGE,
        label=rf"$\delta_0 e^{{\lambda t}}$, $\lambda$ = {exponent:.2f} 1/s",
    )
    axes.axhline(delta_max, color=SECONDARY_INK, linestyle="--")
    axes.text(0.2, 1.5 * delta_max, rf"$\delta_{{\max}}$ = {delta_max:g}")
    axes.axvline(horizon, color=SECONDARY_INK, linestyle="--")
    axes.text(horizon + 0.2, 2 * delta_0, f"Estimated horizon: {horizon:.1f} s")
    axes.set(
        xlabel="Time [s]",
        ylabel=r"Separation $\delta$ [-]",
        xlim=(0, sample_times[-1]),
        ylim=(delta_0 / 3, 1e3),
    )
    figure.legend(loc="outside upper center", ncols=2)
    return figure


def main() -> None:
    """Create every figure and save it as a PNG file."""
    config = load_config()
    output_directory = PROJECT_ROOT / config["figures"]["output_directory"]
    output_directory.mkdir(parents=True, exist_ok=True)
    # The Agg backend renders without a display.
    plt.switch_backend("agg")
    plt.rcParams.update(STYLE)
    figures = {
        "coordinates": create_coordinates_figure(config),
        "normal_modes": create_normal_modes_figure(),
        "energy_exchange": create_energy_exchange_figure(config),
        "state_space": create_state_space_figure(config),
        "energy_drift": create_energy_drift_figure(config),
        "separation": create_separation_figure(config),
    }
    for name, figure in figures.items():
        figure.savefig(output_directory / f"{name}.png", dpi=config["figures"]["dpi"])
    print(f"Saved {len(figures)} figures to {output_directory}")
