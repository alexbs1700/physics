"""Data split, model inputs and targets shared by every model.

Batches of canonical states z = (theta1, theta2, p1, p2) have shape `(n, 4)`, in
[rad, rad, kg m^2/s, kg m^2/s].
"""

from typing import Any

import numpy as np
import pandas as pd

from double_pendulum.config import PROJECT_ROOT
from double_pendulum.physics import hamilton_derivatives

STATE_COLUMNS = ["theta1", "theta2", "p1", "p2"]


def assign_splits(df_trajectories: pd.DataFrame, ml: dict[str, Any]) -> pd.DataFrame:
    """Assign each whole trajectory to an energy group and a split.

    Args:
        df_trajectories: Dataset created by `generate_trajectories`.
        ml: `ml` section of the configuration.

    Returns:
        One row per trajectory, indexed by `trajectory_id`, with its initial `energy`
        [J], its `energy_group` (low, high or extrapolation) and its `split` (train,
        validation, test or unused). The extrapolation group is only used for testing.
    """
    df_splits = df_trajectories.groupby("trajectory_id")[["energy"]].first()
    df_splits["energy_group"] = np.select(
        [
            df_splits["energy"] < ml["low_energy_limit"],
            df_splits["energy"] <= ml["high_energy_limit"],
        ],
        ["low", "high"],
        default="extrapolation",
    )
    df_splits["split"] = np.where(
        df_splits["energy_group"] == "extrapolation", "unused", "train"
    )

    random_generator = np.random.default_rng(ml["split_seed"])
    test_count = ml["test_count_per_group"]
    validation_end = test_count + ml["validation_count_per_group"]
    for energy_group in ("low", "high", "extrapolation"):
        group_ids = df_splits.index[df_splits["energy_group"] == energy_group]
        shuffled_ids = random_generator.permutation(group_ids)
        df_splits.loc[shuffled_ids[:test_count], "split"] = "test"
        if energy_group != "extrapolation":
            validation_ids = shuffled_ids[test_count:validation_end]
            df_splits.loc[validation_ids, "split"] = "validation"
    return df_splits


def select_states(
    df_trajectories: pd.DataFrame, trajectory_ids: np.ndarray
) -> np.ndarray:
    """Extract the canonical states of some trajectories.

    Args:
        df_trajectories: Dataset created by `generate_trajectories`.
        trajectory_ids: Identifiers of the trajectories, which set the output order.

    Returns:
        States with shape `(trajectory, time, 4)`.
    """
    df_indexed = df_trajectories.set_index("trajectory_id")[STATE_COLUMNS]
    return np.stack([df_indexed.loc[id_].to_numpy() for id_ in trajectory_ids])


def compute_exact_derivatives(
    states: np.ndarray, physics: dict[str, float]
) -> np.ndarray:
    """Compute dz/dt with the Hamilton equations of the simulator.

    This is the training target. It is an idealized case: with measured data the
    derivatives would have to be estimated.

    Args:
        states: Canonical states with shape `(n, 4)`.
        physics: `physics` section of the configuration.

    Returns:
        Derivatives with shape `(n, 4)`, in [rad/s, rad/s, kg m^2/s^2, kg m^2/s^2].
    """
    return hamilton_derivatives(0.0, states.T, physics).T


def encode_states(states: np.ndarray, momentum_scales: np.ndarray) -> np.ndarray:
    """Build the model inputs, which are periodic in the angles.

    Args:
        states: Canonical states with shape `(n, 4)`.
        momentum_scales: Typical size of p1 and p2 in the training data [kg m^2/s].

    Returns:
        (sin theta1, sin theta2, cos theta1, cos theta2, p1 / scale1, p2 / scale2),
        dimensionless, with shape `(n, 6)`.
    """
    angles, momenta = states[:, :2], states[:, 2:]
    return np.hstack([np.sin(angles), np.cos(angles), momenta / momentum_scales])


def load_split_states(config: dict[str, Any], split: str) -> np.ndarray:
    """Load the canonical states of every trajectory of one split.

    Args:
        config: Full project configuration.
        split: train, validation or test.

    Returns:
        States with shape `(trajectory, time, 4)`, ordered by `trajectory_id`.
    """
    df_trajectories = pd.read_parquet(PROJECT_ROOT / config["dataset"]["output_path"])
    df_splits = assign_splits(df_trajectories, config["ml"])
    return select_states(df_trajectories, df_splits.index[df_splits["split"] == split])


def compute_scales(
    train_states: np.ndarray, physics: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the scales of the momenta and the derivatives.

    Args:
        train_states: Training states with shape `(n, 4)`.
        physics: `physics` section of the configuration.

    Returns:
        Standard deviations of (p1, p2) [kg m^2/s] and of dz/dt, in its units.
    """
    derivatives = compute_exact_derivatives(train_states, physics)
    return train_states[:, 2:].std(axis=0), derivatives.std(axis=0)
