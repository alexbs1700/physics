import numpy as np
import pandas as pd
import pytest

from double_pendulum.config import load_config
from double_pendulum.ml.evaluate import compute_separation, find_prediction_horizon
from double_pendulum.ml.features import assign_splits

CONFIG = load_config()


def test_splits_share_no_trajectories():
    energies = np.random.default_rng(0).uniform(-29, 29, 400)
    df_trajectories = pd.DataFrame(
        {
            "trajectory_id": np.repeat(np.arange(400), 3),
            "energy": np.repeat(energies, 3),
        }
    )
    df_splits = assign_splits(df_trajectories, CONFIG["ml"])
    ids_by_split = {
        split: set(df_split.index) for split, df_split in df_splits.groupby("split")
    }

    assert sum(len(ids) for ids in ids_by_split.values()) == 400
    assert set.union(*ids_by_split.values()) == set(range(400))
    assert len(ids_by_split["test"]) == 3 * CONFIG["ml"]["test_count_per_group"]
    fitted_ids = list(ids_by_split["train"] | ids_by_split["validation"])
    assert (
        df_splits.loc[fitted_ids, "energy"].max() <= CONFIG["ml"]["high_energy_limit"]
    )


def test_prediction_horizon_of_a_known_error():
    # The error in theta1 grows as 0.02 t, so it exceeds 0.1 just after t = 5 s. The
    # second trajectory is a full turn away, which is the same position.
    sample_times = np.arange(1001) * 0.01
    reference_states = np.zeros((2, 1001, 4))
    predicted_states = np.zeros((2, 1001, 4))
    predicted_states[0, :, 0] = 0.02 * sample_times
    predicted_states[1, :, 0] = 2 * np.pi

    separations = compute_separation(
        predicted_states, reference_states, CONFIG["physics"]
    )
    horizons = find_prediction_horizon(separations, sample_times, delta_max=0.1)

    assert horizons[0] == pytest.approx(5.0, abs=0.011)
    assert horizons[1] == np.inf
