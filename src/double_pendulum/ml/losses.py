"""Training losses.

They only use operators shared by NumPy arrays and PyTorch tensors, so the networks and
XGBoost use the same expressions.
"""

from collections.abc import Callable

import numpy as np
import torch

Array = np.ndarray | torch.Tensor


def compute_data_loss(
    predicted_derivatives: Array, target_derivatives: Array, derivative_scales: Array
) -> Array:
    """Compute the mean squared error of the scaled derivatives.

    Args:
        predicted_derivatives: Predicted dz/dt with shape `(n, 4)`.
        target_derivatives: Exact dz/dt with shape `(n, 4)`.
        derivative_scales: Standard deviation of each derivative in the training data.

    Returns:
        Dimensionless scalar. Always predicting the mean derivative gives about 1.
    """
    scaled_errors = (predicted_derivatives - target_derivatives) / derivative_scales
    return (scaled_errors**2).mean()


def compute_energy_gradient(exact_derivatives: Array) -> Array:
    """Compute the gradient of the true Hamiltonian from the exact derivatives.

    The Hamilton equations give it without evaluating H: dH/dtheta = -dp/dt and
    dH/dp = dtheta/dt.

    Args:
        exact_derivatives: Exact dz/dt with shape `(n, 4)`.

    Returns:
        (dH/dtheta1, dH/dtheta2, dH/dp1, dH/dp2) with shape `(n, 4)`.
    """
    # Reordering the columns and flipping signs works for both array types.
    gradient = exact_derivatives[:, [2, 3, 0, 1]]
    gradient[:, :2] *= -1
    return gradient


def compute_power_scale(exact_derivatives: Array) -> Array:
    """Compute the typical size of the terms that cancel in dH/dt.

    Args:
        exact_derivatives: Exact dz/dt of the training data, with shape `(n, 4)`.

    Returns:
        Mean over the states of the sum of (dH/dz_i * dz_i/dt)^2 [J^2/s^2].
    """
    terms = compute_energy_gradient(exact_derivatives) * exact_derivatives
    return (terms**2).sum(1).mean()


def compute_energy_loss(
    predicted_derivatives: Array, target_derivatives: Array, power_scale: float
) -> Array:
    """Compute the mean squared rate of change of the true energy.

    Args:
        predicted_derivatives: Predicted dz/dt with shape `(n, 4)`.
        target_derivatives: Exact dz/dt with shape `(n, 4)`, which gives grad H.
        power_scale: Result of `compute_power_scale` [J^2/s^2].

    Returns:
        Dimensionless scalar, zero for the exact derivatives.
    """
    gradient = compute_energy_gradient(target_derivatives)
    energy_rates = (gradient * predicted_derivatives).sum(1)
    return (energy_rates**2).mean() / power_scale


def build_xgboost_objective(
    target_derivatives: np.ndarray, derivative_scales: np.ndarray, lambda_energy: float
) -> Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Build the custom XGBoost objective with the energy penalty.

    For each state the objective is twice the data loss plus `lambda_energy` times the
    energy loss. The factor makes it the standard squared error without the penalty.

    Args:
        target_derivatives: Exact dz/dt with shape `(n, 4)`, in the order of the
            training rows.
        derivative_scales: Standard deviation of each derivative in the training data.
        lambda_energy: Weight of the energy loss [-].

    Returns:
        Function of the scaled targets and predictions that returns the gradient and
        the diagonal of the Hessian, both with shape `(n, 4)`.
    """
    # The energy rate is linear in the scaled prediction, with these coefficients.
    coefficients = (
        compute_energy_gradient(target_derivatives)
        * derivative_scales
        / np.sqrt(compute_power_scale(target_derivatives))
    )

    def compute_objective(
        scaled_targets: np.ndarray, scaled_predictions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        energy_rates = (coefficients * scaled_predictions).sum(axis=1, keepdims=True)
        gradient = (
            scaled_predictions
            - scaled_targets
            + 4 * lambda_energy * energy_rates * coefficients
        )
        hessian_diagonal = 1 + 4 * lambda_energy * coefficients**2
        return gradient, hessian_diagonal

    return compute_objective
