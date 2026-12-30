import numpy as np

from double_pendulum.config import load_config
from double_pendulum.lyapunov import (
    compute_block_standard_error,
    compute_local_exponents,
    compute_lyapunov_time,
)


def test_regular_motion_has_no_lyapunov_time():
    config = load_config()
    lyapunov = config["lyapunov"] | {"total_time": 250.0}
    local_exponents = compute_local_exponents(
        np.array([0.05, 0.05, 0.0, 0.0]),
        config["physics"],
        config["integration"],
        lyapunov,
    )
    standard_error = compute_block_standard_error(
        local_exponents, lyapunov["block_count"]
    )
    assert (
        compute_lyapunov_time(local_exponents.mean(), standard_error, lyapunov) is None
    )
