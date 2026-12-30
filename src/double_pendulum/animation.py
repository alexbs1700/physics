"""Animation of two double pendulums that start almost identically."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from double_pendulum.config import PROJECT_ROOT, load_config
from double_pendulum.simulation import build_sample_times, simulate

PENDULUM_COLORS = ("tab:blue", "tab:orange")


def compute_bob_positions(
    states: np.ndarray, physics: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Cartesian positions of the pivot and both bobs.

    Args:
        states: (theta1, theta2, omega1, omega2) with shape `(4, n)`, in
            [rad, rad, rad/s, rad/s].
        physics: `physics` section of the configuration.

    Returns:
        Horizontal and vertical positions [m], each with shape `(3, n)`. Rows are the
        pivot, the upper bob and the lower bob.
    """
    theta1, theta2 = states[:2]
    x1, y1 = physics["l1"] * np.sin(theta1), -physics["l1"] * np.cos(theta1)
    x2 = x1 + physics["l2"] * np.sin(theta2)
    y2 = y1 - physics["l2"] * np.cos(theta2)
    pivot = np.zeros_like(x1)
    return np.array([pivot, x1, x2]), np.array([pivot, y1, y2])


def simulate_pendulum_pair(
    config: dict[str, Any],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Simulate the two pendulums of the animation.

    Args:
        config: Full project configuration.

    Returns:
        Sample times [s] and the states of each pendulum, with shape `(4, n)`, in
        [rad, rad, rad/s, rad/s].
    """
    animation = config["animation"]
    sample_times = build_sample_times(
        animation["duration"], 1 / (animation["fps"] * animation["samples_per_frame"])
    )
    first_state = np.array(
        [animation[name] for name in ("theta1", "theta2", "omega1", "omega2")]
    )
    second_state = first_state + [animation["theta1_offset"], 0.0, 0.0, 0.0]
    states_by_pendulum = [
        simulate(state, sample_times, config["physics"], config["integration"])
        for state in (first_state, second_state)
    ]
    return sample_times, states_by_pendulum


def create_animation(config: dict[str, Any]) -> FuncAnimation:
    """Build the animation of both pendulums with their trails.

    Args:
        config: Full project configuration.

    Returns:
        Animation ready to be saved.
    """
    physics, animation = config["physics"], config["animation"]
    sample_times, states_by_pendulum = simulate_pendulum_pair(config)
    positions = [
        compute_bob_positions(states, physics) for states in states_by_pendulum
    ]
    samples_per_frame = animation["samples_per_frame"]
    trail_samples = round(
        animation["trail_duration"] * animation["fps"] * samples_per_frame
    )

    figure, axes = plt.subplots(
        figsize=(animation["figure_size"], animation["figure_size"]),
        dpi=animation["dpi"],
        layout="constrained",
    )
    axis_limit = 1.1 * (physics["l1"] + physics["l2"])
    axes.set(xlim=(-axis_limit, axis_limit), ylim=(-axis_limit, axis_limit))
    axes.set_aspect("equal")
    axes.axis("off")
    axes.set_title(
        f"Same start, except for {animation['theta1_offset']:g} rad in one angle",
        fontsize="medium",
    )
    time_label = axes.text(0.03, 0.95, "", transform=axes.transAxes)
    trails = [
        axes.plot([], [], color=color, alpha=0.4, linewidth=1.5)[0]
        for color in PENDULUM_COLORS
    ]
    rods = [
        axes.plot([], [], "o-", color=color, linewidth=2, markersize=8)[0]
        for color in PENDULUM_COLORS
    ]

    def draw_frame(sample_index: int) -> list:
        trail = slice(max(0, sample_index - trail_samples), sample_index + 1)
        for (x, y), rod, trail_line in zip(positions, rods, trails, strict=True):
            rod.set_data(x[:, sample_index], y[:, sample_index])
            trail_line.set_data(x[2, trail], y[2, trail])
        time_label.set_text(f"t = {sample_times[sample_index]:.1f} s")
        return [*rods, *trails, time_label]

    return FuncAnimation(
        figure, draw_frame, frames=range(0, len(sample_times), samples_per_frame)
    )


def main() -> None:
    """Create the configured animation and save it as a GIF."""
    config = load_config()
    animation = config["animation"]
    output_path = PROJECT_ROOT / animation["output_path"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # The Agg backend renders without a display.
    plt.switch_backend("agg")
    create_animation(config).save(output_path, writer=PillowWriter(animation["fps"]))
    print(f"Saved animation to {output_path}")
