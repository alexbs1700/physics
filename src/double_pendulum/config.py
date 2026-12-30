"""Loading of the project configuration."""

import tomllib
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.toml"


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Read the configuration file.

    Args:
        config_path: Path to a TOML file with the layout of `config.toml`.

    Returns:
        One dictionary per TOML section. Units are documented in `config.toml`.
    """
    with config_path.open("rb") as config_file:
        return tomllib.load(config_file)


def get_initial_state(section: dict[str, Any]) -> np.ndarray:
    """Read an initial state from a configuration section.

    Args:
        section: Configuration section with theta1, theta2 [rad], omega1 and
            omega2 [rad/s].

    Returns:
        (theta1, theta2, omega1, omega2) in [rad, rad, rad/s, rad/s].
    """
    return np.array(
        [section[name] for name in ("theta1", "theta2", "omega1", "omega2")]
    )
