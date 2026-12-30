"""Generation of the simulated trajectory dataset."""

from typing import Any

import numpy as np
import pandas as pd

from double_pendulum.config import PROJECT_ROOT, load_config
from double_pendulum.physics import compute_energy, velocities_to_momenta
from double_pendulum.simulation import build_sample_times, simulate


def sample_initial_states(dataset: dict[str, Any]) -> np.ndarray:
    """Draw initial states uniformly from the configured ranges.

    Args:
        dataset: `dataset` section of the configuration.

    Returns:
        Array of shape `(trajectory_count, 4)` with (theta1, theta2, omega1, omega2)
        in [rad, rad, rad/s, rad/s].
    """
    random_generator = np.random.default_rng(dataset["seed"])
    size = (dataset["trajectory_count"], 2)
    initial_angles = random_generator.uniform(*dataset["theta_range"], size)
    initial_velocities = random_generator.uniform(*dataset["omega_range"], size)
    return np.hstack([initial_angles, initial_velocities])


def build_trajectory_table(
    trajectory_id: int,
    sample_times: np.ndarray,
    states: np.ndarray,
    physics: dict[str, float],
) -> pd.DataFrame:
    """Arrange one trajectory as a table.

    Args:
        trajectory_id: Identifier of the trajectory.
        sample_times: Sample times [s].
        states: (theta1, theta2, omega1, omega2) with shape `(4, n)`, in
            [rad, rad, rad/s, rad/s].
        physics: `physics` section of the configuration.

    Returns:
        One row per sample, with time [s], angles [rad], angular velocities [rad/s],
        momenta [kg m^2/s] and energy [J].
    """
    theta1, theta2, omega1, omega2 = states
    p1, p2 = velocities_to_momenta(states, physics)[2:]
    return pd.DataFrame(
        {
            "trajectory_id": trajectory_id,
            "time": sample_times,
            "theta1": theta1,
            "theta2": theta2,
            "omega1": omega1,
            "omega2": omega2,
            "p1": p1,
            "p2": p2,
            "energy": compute_energy(states, physics),
        }
    )


def generate_trajectories(config: dict[str, Any]) -> pd.DataFrame:
    """Simulate every trajectory of the dataset.

    Args:
        config: Full project configuration.

    Returns:
        Trajectories stacked by rows, with the columns of `build_trajectory_table`.
    """
    physics, integration = config["physics"], config["integration"]
    sample_times = build_sample_times(
        integration["duration"], integration["sampling_interval"]
    )
    trajectory_tables = [
        build_trajectory_table(
            trajectory_id,
            sample_times,
            simulate(initial_state, sample_times, physics, integration),
            physics,
        )
        for trajectory_id, initial_state in enumerate(
            sample_initial_states(config["dataset"])
        )
    ]
    return pd.concat(trajectory_tables, ignore_index=True)


def main() -> None:
    """Generate the configured dataset and save it as a Parquet file."""
    config = load_config()
    df_trajectories = generate_trajectories(config)
    output_path = PROJECT_ROOT / config["dataset"]["output_path"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_trajectories.to_parquet(output_path, index=False)

    energy_by_trajectory = df_trajectories.groupby("trajectory_id")["energy"]
    energy_drift = df_trajectories["energy"] - energy_by_trajectory.transform("first")
    print(f"Saved {len(df_trajectories)} rows to {output_path}")
    print(f"Largest energy drift: {energy_drift.abs().max():.1e} J")
