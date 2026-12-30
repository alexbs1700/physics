import numpy as np
import pytest

from double_pendulum.config import load_config
from double_pendulum.physics import (
    compute_energy,
    momenta_to_velocities,
    velocities_to_momenta,
)
from double_pendulum.simulation import build_sample_times, simulate

INTEGRATION = load_config()["integration"]
# Unequal masses and lengths, so that swapped parameters cannot go unnoticed.
PHYSICS = {"g": 9.81, "m1": 1.0, "m2": 0.6, "l1": 1.2, "l2": 0.7}
CHAOTIC_STATE = np.array([2.0, 2.5, 0.3, -0.5])


@pytest.mark.parametrize("formulation", ["euler_lagrange", "hamilton"])
def test_energy_is_conserved(formulation):
    sample_times = build_sample_times(duration=20.0, sampling_interval=0.01)
    states = simulate(
        CHAOTIC_STATE,
        sample_times,
        PHYSICS,
        INTEGRATION | {"formulation": formulation},
    )
    energies = compute_energy(states, PHYSICS)
    energy_scale = PHYSICS["g"] * (
        (PHYSICS["m1"] + PHYSICS["m2"]) * PHYSICS["l1"] + PHYSICS["m2"] * PHYSICS["l2"]
    )
    assert np.max(np.abs(energies - energies[0])) / energy_scale < 1e-8


def test_formulations_give_the_same_trajectory():
    sample_times = build_sample_times(duration=3.0, sampling_interval=0.01)
    lagrange_states, hamilton_states = (
        simulate(
            CHAOTIC_STATE,
            sample_times,
            PHYSICS,
            INTEGRATION | {"formulation": formulation},
        )
        for formulation in ("euler_lagrange", "hamilton")
    )
    np.testing.assert_allclose(lagrange_states, hamilton_states, atol=1e-7)


@pytest.mark.parametrize("sign", [-1, 1])
def test_small_oscillations_match_normal_mode_frequencies(sign):
    physics = {"g": 9.81, "m1": 1.0, "m2": 1.0, "l1": 0.8, "l2": 0.8}
    expected_frequency = np.sqrt((2 + sign * np.sqrt(2)) * physics["g"] / 0.8)
    # The slow mode (sign = -1) swings in phase, the fast one in antiphase.
    initial_state = 1e-3 * np.array([1.0, -sign * np.sqrt(2), 0.0, 0.0])
    sample_times = build_sample_times(duration=20.0, sampling_interval=0.001)

    theta1 = simulate(initial_state, sample_times, physics, INTEGRATION)[0]
    crossings = np.flatnonzero(theta1[:-1] * theta1[1:] < 0)
    fractions = theta1[crossings] / (theta1[crossings] - theta1[crossings + 1])
    crossing_times = sample_times[crossings] + fractions * 0.001
    measured_frequency = np.pi / np.mean(np.diff(crossing_times))

    assert measured_frequency == pytest.approx(expected_frequency, rel=1e-5)


def test_momenta_conversion_round_trip():
    recovered_state = momenta_to_velocities(
        velocities_to_momenta(CHAOTIC_STATE, PHYSICS), PHYSICS
    )
    np.testing.assert_allclose(recovered_state, CHAOTIC_STATE, rtol=1e-12)
