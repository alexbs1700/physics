"""Training losses."""

import torch


def compute_data_loss(
    predicted_derivatives: torch.Tensor,
    target_derivatives: torch.Tensor,
    derivative_scales: torch.Tensor,
) -> torch.Tensor:
    """Compute the mean squared error of the scaled derivatives.

    Args:
        predicted_derivatives: Predicted dz/dt with shape `(n, 4)`.
        target_derivatives: Exact dz/dt with shape `(n, 4)`.
        derivative_scales: Standard deviation of each derivative in the training data.

    Returns:
        Dimensionless scalar. Always predicting the mean derivative gives about 1.
    """
    scaled_errors = (predicted_derivatives - target_derivatives) / derivative_scales
    return scaled_errors.square().mean()
