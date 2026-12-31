# Double pendulum: how far ahead can chaos be predicted?

![Two double pendulums that start 0.001 rad apart and soon follow different paths](assets/double_pendulum.gif)

The double pendulum follows simple, deterministic equations, yet two almost identical
starts soon lead to completely different motions. This project asks: **for how long can
a machine learning model predict a chaotic system, compared with the limit that chaos
itself imposes?**

**Short answer:** a neural network with the structure of Hamiltonian mechanics predicts
new chaotic trajectories for 4.4 s, a standard network for 2.8 s and XGBoost for 0.4 s.
With more energy than in the training data, their median horizon is below 0.3 s.

## Results

![Reference simulation and the predictions of XGBoost, the MLP and the HNN](assets/model_comparison.gif)

The models learn $dz/dt$ from simulated data, and the same integrator turns their
predictions into trajectories. The horizon is the time until the error exceeds a fixed
threshold. The table shows its median in seconds over 50 test trajectories per group, with
the standard deviation over three seeds for the networks.

| Model | Low energy | High energy (chaotic) | Higher energy than in training |
| --- | --- | --- | --- |
| Persistence (nothing moves) | 0.04 | 0.04 | 0.04 |
| XGBoost | 0.35 | 0.43 | 0.12 |
| Standard network (MLP) | 8.9 ± 0.5 | 2.8 ± 0.3 | 0.11 ± 0.02 |
| Hamiltonian network (HNN) | > 12 | 4.4 ± 0.3 | 0.22 ± 0.08 |
| Exact equations, same integrator | > 12 | > 12 | 9.1 |

- **Physics in the structure helps.** The HNN learns an energy and derives the motion from
  it. On the same high energy trajectories it lasts 1.9 s longer than the MLP (95 %
  interval: 1.4 to 2.4 s), with four times fewer parameters.
- **Physics in the loss did not help.** Penalizing changes in the true energy gave no
  measurable improvement in any model, and a large penalty made them worse.
- **No model extrapolates.** The HNN conserves an energy, but not the right one where it
  has no data.
- **Conserving energy is not the same as being right.** Persistence conserves it perfectly.

These results use exact derivatives without noise, an idealized case. The method, all the
metrics and the limitations are in [docs/ml.md](docs/ml.md).

## Physics in brief

- Two point masses hang from massless rigid rods, without friction. The equations of
  motion are implemented in two equivalent forms, Euler-Lagrange and Hamilton.
- Energy is conserved, which gives a check of the numerical integration.
- Small errors grow on average as $e^{\lambda t}$, where $\lambda$ is the largest
  Lyapunov exponent. The prediction horizon is
  $t \approx (1/\lambda) \ln(\delta_{\max} / \delta_0)$.

![Regular and chaotic trajectories in state space](docs/figures/state_space.png)

The full derivation, with diagrams, is in [docs/physics.md](docs/physics.md).

With the default configuration:

| Quantity | Value |
| --- | --- |
| Largest Lyapunov exponent | 1.43 ± 0.02 1/s |
| Lyapunov time | 0.70 s |
| Prediction horizon, error from 1e-8 to 0.1 | 11.3 s |
| Largest energy drift in the dataset (12 s) | 2.9e-10 J |

The exponent belongs to one reference trajectory. Other initial conditions give other
values, and some are not chaotic.

## Installation

It requires [uv](https://docs.astral.sh/uv/), which also installs Python 3.12 if needed.
From the project folder:

```bash
uv sync              # simulation, dataset, figures and Lyapunov exponent
uv sync --group ml   # also the machine learning models
```

## Usage

All parameters, with their units, are in [config.toml](config.toml).

```bash
uv run generate-dataset    # writes data/trajectories.parquet
uv run create-figures      # writes docs/figures/*.png
uv run create-animation    # writes assets/double_pendulum.gif
uv run estimate-lyapunov   # prints the exponent, Lyapunov time and horizon
```

To repeat the comparison of the models, after generating the dataset:

```bash
uv run --group ml python -m double_pendulum.ml.train                   # about 50 min
uv run --group ml python -m double_pendulum.ml.evaluate --split test   # about 10 min
uv run --group ml python -m double_pendulum.ml.report                  # figures and GIF
uv run --group ml jupyter nbconvert --to notebook --execute --inplace \
  notebooks/01_model_comparison.ipynb
```

The times are for an Apple M4, using only the CPU. Models and metrics are saved in
`data/ml/`, outside git.

Training and evaluation are tracked with MLflow in a local database, `data/mlflow/`. Each
training is a run with its hyperparameters, loss curve, validation scores and git commit.
The evaluation adds its metrics to the runs of the selected models. To compare them at
<http://127.0.0.1:5001>:

```bash
MLFLOW_DISABLE_TELEMETRY=true uv run --group ml mlflow ui --port 5001 \
  --backend-store-uri sqlite:///data/mlflow/mlflow.db
```

A horizon that is never reached is infinite, so its metric is missing and `unreached`
counts those trajectories. The model files are not copied to MLflow because of their size.

The dataset has one row per sample:

| Column | Meaning | Unit |
| --- | --- | --- |
| `trajectory_id` | Trajectory identifier | - |
| `time` | Time since the start | s |
| `theta1`, `theta2` | Angles from the downward vertical, not wrapped | rad |
| `omega1`, `omega2` | Angular velocities | rad/s |
| `p1`, `p2` | Canonical momenta | kg m²/s |
| `energy` | Total energy, zero potential at the pivot | J |

The data are not in the repository. The same seed, configuration and locked dependencies
reproduce them, although chaos can amplify rounding differences between platforms. The
trajectories last 12 s because longer ones would stop being accurate solutions for their
initial condition ([details](docs/physics.md#consequence-for-the-simulated-data)).

## Development

```bash
uv run pre-commit install
uv run ruff check .
uv run ruff format --check .
uv run pytest               # physics tests
uv run --group ml pytest    # also the tests of the models
```

## Structure

```text
config.toml               all parameters
docs/physics.md           full derivation, with its figures in docs/figures/
docs/ml.md                method, results and limitations of the comparison
notebooks/                comparison of the models, step by step
assets/                   animations
src/double_pendulum/
  config.py               configuration loading
  physics.py              equations of motion, momenta and energy
  simulation.py           numerical integration
  lyapunov.py             Lyapunov exponent and prediction horizon
  dataset.py              dataset generation
  animation.py            GIF creation
  figures.py              figures of the documentation
  ml/
    features.py           split, inputs and targets
    models.py             MLP, HNN and XGBoost
    losses.py             data and energy losses
    train.py              training and hyperparameter search
    evaluate.py           rollouts and metrics
    tracking.py           experiment tracking with MLflow
    report.py             figures, paired comparison and GIF
tests/                    checks of the physics and the models
```

## Next steps

- [ ] Train with noisy states and estimated derivatives, as with real measurements.
- [ ] Study how the horizon changes with the amount and the energy of the training data.

## References

Physics and methods:

- T. Shinbrot, C. Grebogi, J. Wisdom and J. A. Yorke, "Chaos in a double pendulum",
  *American Journal of Physics* 60(6), 491-499 (1992).
  [doi:10.1119/1.16860](https://doi.org/10.1119/1.16860)
- G. Benettin, L. Galgani and J.-M. Strelcyn, "Kolmogorov entropy and numerical
  experiments", *Physical Review A* 14(6), 2338-2345 (1976).
  [doi:10.1103/PhysRevA.14.2338](https://doi.org/10.1103/PhysRevA.14.2338)
- G. Benettin, L. Galgani, A. Giorgilli and J.-M. Strelcyn, "Lyapunov characteristic
  exponents for smooth dynamical systems and for Hamiltonian systems; a method for
  computing all of them", *Meccanica* 15(1), 9-20 and 21-30 (1980).
  [Part 1](https://doi.org/10.1007/BF02128236),
  [Part 2](https://doi.org/10.1007/BF02128237)
- DOP853 integrator: E. Hairer, S. P. Nørsett and G. Wanner, *Solving Ordinary
  Differential Equations I: Nonstiff Problems*, Springer (1993).
  [doi:10.1007/978-3-540-78862-1](https://doi.org/10.1007/978-3-540-78862-1)

Machine learning:

- XGBoost: T. Chen and C. Guestrin, *Proceedings of the 22nd ACM SIGKDD International
  Conference on Knowledge Discovery and Data Mining*, 785-794 (2016).
  [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
- Hamiltonian neural networks: S. Greydanus, M. Dzamba and J. Yosinski, *Advances in Neural
  Information Processing Systems* 32 (2019).
  [arXiv:1906.01563](https://doi.org/10.48550/arXiv.1906.01563)
- The rest are in [docs/ml.md](docs/ml.md#references).

Software:

- SciPy: P. Virtanen et al., *Nature Methods* 17, 261-272 (2020).
  [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2)
- NumPy: C. R. Harris et al., *Nature* 585, 357-362 (2020).
  [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)
- pandas: W. McKinney, *Proceedings of the 9th Python in Science Conference*, 56-61
  (2010). [doi:10.25080/Majora-92bf1922-00a](https://doi.org/10.25080/Majora-92bf1922-00a)
- PyTorch: A. Paszke et al., *Advances in Neural Information Processing Systems* 32 (2019).
  [arXiv:1912.01703](https://doi.org/10.48550/arXiv.1912.01703)
- Matplotlib: J. D. Hunter, *Computing in Science & Engineering* 9(3), 90-95 (2007).
  [doi:10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55)
