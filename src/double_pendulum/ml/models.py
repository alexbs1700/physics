"""Models that predict dz/dt from a batch of canonical states."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from xgboost import XGBRegressor

from double_pendulum.ml.features import encode_states

DerivativeFunction = Callable[[np.ndarray], np.ndarray]


def build_tanh_network(width: int, depth: int, output_count: int) -> nn.Sequential:
    """Build a fully connected network with six inputs and tanh activations.

    Args:
        width: Units per hidden layer.
        depth: Number of hidden layers.
        output_count: Number of outputs.

    Returns:
        Network with a linear output layer.
    """
    layers: list[nn.Module] = []
    input_count = 6
    for _ in range(depth):
        layers += [nn.Linear(input_count, width), nn.Tanh()]
        input_count = width
    return nn.Sequential(*layers, nn.Linear(input_count, output_count))


class DerivativeMLP(nn.Module):
    """Network that predicts dz/dt directly."""

    def __init__(
        self,
        width: int,
        depth: int,
        momentum_scales: np.ndarray,
        derivative_scales: np.ndarray,
    ) -> None:
        """Create the network.

        Args:
            width: Units per hidden layer.
            depth: Number of hidden layers.
            momentum_scales: Scales of p1 and p2 [kg m^2/s].
            derivative_scales: Scales of dz/dt, in its units.
        """
        super().__init__()
        self.network = build_tanh_network(width, depth, output_count=4)
        self.register_buffer("momentum_scales", torch.tensor(momentum_scales).float())
        self.register_buffer(
            "derivative_scales", torch.tensor(derivative_scales).float()
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Predict dz/dt.

        Args:
            states: Canonical states with shape `(n, 4)`.

        Returns:
            Derivatives in physical units, with shape `(n, 4)`.
        """
        inputs = encode_state_tensor(states, self.momentum_scales)
        return self.network(inputs) * self.derivative_scales


def apply_hamilton_equations(
    compute_hamiltonian: Callable[[torch.Tensor], torch.Tensor],
    states: torch.Tensor,
    create_graph: bool,
) -> torch.Tensor:
    """Obtain dz/dt from a scalar Hamiltonian with automatic differentiation.

    The gradient is taken with respect to the physical coordinates. Any scaling of the
    inputs happens inside `compute_hamiltonian`, so the chain rule includes it.

    Args:
        compute_hamiltonian: Function that maps states `(n, 4)` to energies `(n, 1)`.
        states: Canonical states with shape `(n, 4)`.
        create_graph: Whether the result must be differentiable, as in training.

    Returns:
        (dH/dp1, dH/dp2, -dH/dtheta1, -dH/dtheta2) with shape `(n, 4)`.
    """
    with torch.enable_grad():
        states = states.detach().requires_grad_()
        # Each energy depends only on its own state, so the sum separates by rows.
        total = compute_hamiltonian(states).sum()
        (gradient,) = torch.autograd.grad(total, states, create_graph=create_graph)
    return torch.cat([gradient[:, 2:], -gradient[:, :2]], dim=1)


class HamiltonianNetwork(nn.Module):
    """Network that predicts a scalar H(z), whose gradient gives dz/dt."""

    def __init__(
        self,
        width: int,
        depth: int,
        momentum_scales: np.ndarray,
        derivative_scales: np.ndarray,
    ) -> None:
        """Create the network.

        Args:
            width: Units per hidden layer.
            depth: Number of hidden layers.
            momentum_scales: Scales of p1 and p2 [kg m^2/s].
            derivative_scales: Scales of dz/dt, in its units.
        """
        super().__init__()
        self.network = build_tanh_network(width, depth, output_count=1)
        self.register_buffer("momentum_scales", torch.tensor(momentum_scales).float())
        self.register_buffer(
            "derivative_scales", torch.tensor(derivative_scales).float()
        )
        # Momentum times angular velocity is an energy, the natural scale of H.
        self.energy_scale = float(np.mean(momentum_scales * derivative_scales[:2]))

    def compute_hamiltonian(self, states: torch.Tensor) -> torch.Tensor:
        """Predict the energy, up to an arbitrary constant.

        Args:
            states: Canonical states with shape `(n, 4)`.

        Returns:
            Energies [J] with shape `(n, 1)`.
        """
        inputs = encode_state_tensor(states, self.momentum_scales)
        return self.network(inputs) * self.energy_scale

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Predict dz/dt with the Hamilton equations of the learned energy.

        Args:
            states: Canonical states with shape `(n, 4)`.

        Returns:
            Derivatives in physical units, with shape `(n, 4)`.
        """
        return apply_hamilton_equations(
            self.compute_hamiltonian, states, create_graph=self.training
        )


NETWORK_CLASSES: dict[str, type[nn.Module]] = {
    "mlp": DerivativeMLP,
    "hnn": HamiltonianNetwork,
}


def encode_state_tensor(
    states: torch.Tensor, momentum_scales: torch.Tensor
) -> torch.Tensor:
    """Build the inputs of `encode_states` with differentiable operations.

    Args:
        states: Canonical states with shape `(n, 4)`.
        momentum_scales: Scales of p1 and p2 [kg m^2/s].

    Returns:
        Dimensionless inputs with shape `(n, 6)`.
    """
    angles, momenta = states[:, :2], states[:, 2:]
    return torch.cat(
        [torch.sin(angles), torch.cos(angles), momenta / momentum_scales], dim=1
    )


def wrap_network(network: nn.Module) -> DerivativeFunction:
    """Adapt a network to NumPy arrays, for the shared rollout.

    Args:
        network: Network that maps states `(n, 4)` to dz/dt `(n, 4)`.

    Returns:
        Function with the same mapping on NumPy arrays.
    """
    network.eval()

    def compute_derivatives(states: np.ndarray) -> np.ndarray:
        derivatives = network(torch.from_numpy(states).float())
        return derivatives.detach().numpy().astype(np.float64)

    return compute_derivatives


def wrap_xgboost(
    regressor: XGBRegressor, momentum_scales: np.ndarray, derivative_scales: np.ndarray
) -> DerivativeFunction:
    """Adapt a fitted XGBoost model to the shared rollout.

    Args:
        regressor: Model that predicts the scaled derivatives.
        momentum_scales: Scales of p1 and p2 [kg m^2/s].
        derivative_scales: Scales of dz/dt, in its units.

    Returns:
        Function that maps states `(n, 4)` to dz/dt `(n, 4)`.
    """

    def compute_derivatives(states: np.ndarray) -> np.ndarray:
        inputs = encode_states(states, momentum_scales)
        return regressor.predict(inputs).astype(np.float64) * derivative_scales

    return compute_derivatives


def save_network(path: Path, network: nn.Module, settings: dict[str, Any]) -> None:
    """Save the weights of a network with the settings needed to rebuild it.

    Args:
        path: Output file.
        network: Trained network.
        settings: Selected hyperparameters, with `width` and `depth`.
    """
    torch.save({"settings": settings, "weights": network.state_dict()}, path)


def load_network(path: Path, network_class: type[nn.Module]) -> nn.Module:
    """Load a network saved with `save_network`.

    Args:
        path: File to read.
        network_class: Class of the saved network.

    Returns:
        Network with its trained weights.
    """
    saved = torch.load(path)
    weights, settings = saved["weights"], saved["settings"]
    network = network_class(
        settings["width"],
        settings["depth"],
        weights["momentum_scales"].numpy(),
        weights["derivative_scales"].numpy(),
    )
    network.load_state_dict(weights)
    return network
