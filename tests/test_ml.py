import json

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch

from double_pendulum.config import load_config
from double_pendulum.ml.evaluate import compute_separation, find_prediction_horizon
from double_pendulum.ml.features import assign_splits, compute_exact_derivatives
from double_pendulum.ml.losses import (
    build_xgboost_objective,
    compute_data_loss,
    compute_energy_loss,
    compute_power_scale,
)
from double_pendulum.ml.models import apply_hamilton_equations
from double_pendulum.ml.tracking import log_evaluation, log_training_runs

CONFIG = load_config()
STATES = np.random.default_rng(0).uniform(-4, 4, (100, 4))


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


def compute_exact_hamiltonian(states):
    g, m1, m2, l1, l2 = (
        CONFIG["physics"][name] for name in ("g", "m1", "m2", "l1", "l2")
    )
    theta1, theta2, p1, p2 = states.T
    delta = theta1 - theta2
    kinetic_energy = (
        m2 * l2**2 * p1**2
        + (m1 + m2) * l1**2 * p2**2
        - 2 * m2 * l1 * l2 * p1 * p2 * torch.cos(delta)
    ) / (2 * m2 * l1**2 * l2**2 * (m1 + m2 * torch.sin(delta) ** 2))
    potential_energy = -(m1 + m2) * g * l1 * torch.cos(theta1) - (
        m2 * g * l2 * torch.cos(theta2)
    )
    return kinetic_energy + potential_energy


def test_hnn_structure_reproduces_the_simulator():
    derivatives = apply_hamilton_equations(
        compute_exact_hamiltonian, torch.from_numpy(STATES), create_graph=False
    )
    np.testing.assert_allclose(
        derivatives.numpy(), compute_exact_derivatives(STATES, CONFIG["physics"])
    )


def test_energy_loss_is_zero_for_exact_derivatives():
    derivatives = compute_exact_derivatives(STATES, CONFIG["physics"])
    power_scale = compute_power_scale(derivatives)
    assert compute_energy_loss(derivatives, derivatives, power_scale) < 1e-25
    assert compute_energy_loss(1.1 * derivatives + 1, derivatives, power_scale) > 1e-3


def test_xgboost_objective_matches_finite_differences():
    lambda_energy, step = 0.7, 1e-4
    targets = compute_exact_derivatives(STATES, CONFIG["physics"])
    scales = targets.std(axis=0)
    predictions = np.random.default_rng(1).normal(size=targets.shape)

    def compute_total_loss(scaled_predictions):
        predicted = scaled_predictions * scales
        energy_loss = compute_energy_loss(
            predicted, targets, compute_power_scale(targets)
        )
        data_loss = compute_data_loss(predicted, targets, scales)
        return 2 * len(targets) * (data_loss + lambda_energy * energy_loss)

    gradient, hessian_diagonal = build_xgboost_objective(
        targets, scales, lambda_energy
    )(targets / scales, predictions)
    for row, column in [(0, 0), (3, 1), (7, 2), (9, 3)]:
        shift = np.zeros_like(predictions)
        shift[row, column] = step
        losses = [compute_total_loss(predictions + k * shift) for k in (-1, 0, 1)]
        numerical_gradient = (losses[2] - losses[0]) / (2 * step)
        numerical_hessian = (losses[2] - 2 * losses[1] + losses[0]) / step**2
        assert gradient[row, column] == pytest.approx(numerical_gradient, rel=1e-5)
        assert hessian_diagonal[row, column] == pytest.approx(
            numerical_hessian, rel=1e-2
        )


def test_evaluation_is_added_to_the_run_of_the_selected_model(tmp_path):
    tracking = CONFIG["ml"]["tracking"] | {"directory": str(tmp_path)}
    config = CONFIG | {"ml": CONFIG["ml"] | {"tracking": tracking}}
    run = {
        "model": "mlp",
        "seed": 0,
        "settings": json.dumps({"width": 64}),
        "training_time": 1.0,
        "loss_history": [1.0, 0.5],
        "mean_horizon": 3.0,
        "derivative_error": 0.1,
        "energy_drift": 0.2,
    }
    df_runs = pd.DataFrame(
        [
            run | {"file_stem": "chosen", "selected": True},
            run | {"file_stem": "discarded", "selected": False},
        ]
    )
    df_summary = pd.DataFrame(
        {"horizon_median": [2.0, np.inf], "unreached": [0, 50]},
        index=pd.MultiIndex.from_tuples(
            [("high", "mlp", 0), ("high", "Exact equations", 0)],
            names=["energy_group", "model", "seed"],
        ),
    )

    log_training_runs(df_runs, config)
    log_evaluation(df_summary, "test", config)
    log_evaluation(df_summary, "test", config)

    df_logged = mlflow.search_runs().set_index("tags.mlflow.runName")
    horizons = df_logged["metrics.test_high/horizon_median"]
    assert set(df_logged.index) == {"chosen", "discarded", "Exact equations"}
    assert horizons["chosen"] == 2.0
    assert horizons[["discarded", "Exact equations"]].isna().all()
    assert df_logged.loc["Exact equations", "metrics.test_high/unreached"] == 50
    history = mlflow.MlflowClient().get_metric_history(
        df_logged.loc["chosen", "run_id"], "loss/training"
    )
    interval = CONFIG["ml"]["training"]["history_interval"]
    assert [(point.step, point.value) for point in history] == [
        (0, 1.0),
        (interval, 0.5),
    ]
