"""Loading of the project configuration."""

import tomllib
from pathlib import Path
from typing import Any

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
